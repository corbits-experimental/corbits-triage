//! Lets an agent that speaks the Agent Client Protocol (Claude Code, Codex) take a model seat.
//!
//! A seat (a lens, the verifier, the brief) asks its [`LlmClient`] for one answer at a time, and
//! runs the commands that the model asks for. An ACP agent runs its own commands. So a seat that
//! an agent serves gives the agent the whole conversation as one prompt, in the folder under
//! review, lets it work, and takes its last message as the answer, with no command to run.
//!
//! The agent runs its commands itself: the isolation that Triage gives its own shell tool does
//! not hold it. Put Triage as a whole in a sandbox when an agent serves a seat.

use std::path::{Path, PathBuf};
use std::pin::pin;
use std::str::FromStr as _;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::util::MatchDispatch;
use agent_client_protocol::v1::schema::{
    InitializeRequest, PermissionOptionKind, RequestPermissionOutcome, RequestPermissionRequest,
    RequestPermissionResponse, SelectedPermissionOutcome,
};
use agent_client_protocol::v1::{SessionMessage, SessionSetup};
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Client, Dispatch, Responder};
use async_io::Timer;
use futures::executor::block_on;
use futures::future::{Either, select};
use serde_json::Value;
use triage_llm::LlmError;
use triage_llm::client::{ChatRequest, ChatResponse, ChatRole, LlmClient, TokenUsage};

/// The longest that one seat waits for its agent.
const TIME_LIMIT: Duration = Duration::from_mins(45);

/// An [`LlmClient`] in which an ACP agent serves each model name given to
/// [`with_agent`](Self::with_agent), and `fallback` serves every other model.
#[derive(Debug)]
pub struct AgentSeats {
    fallback: Arc<dyn LlmClient>,
    folder: PathBuf,
    agents: Vec<(String, AcpAgentConfig)>,
}

impl AgentSeats {
    /// `folder` is where each agent works: the repository under review.
    #[must_use]
    pub const fn new(fallback: Arc<dyn LlmClient>, folder: PathBuf) -> Self {
        Self {
            fallback,
            folder,
            agents: Vec::new(),
        }
    }

    /// Lets the agent that `command` starts serve each seat whose model is `model`.
    ///
    /// # Errors
    ///
    /// Returns why `command` is not a command line.
    pub fn with_agent(mut self, model: &str, command: &str) -> Result<Self, String> {
        let agent = AcpAgent::from_str(command).map_err(|why| why.to_string())?;
        self.agents.push((model.to_owned(), agent.into_config()));
        Ok(self)
    }
}

impl LlmClient for AgentSeats {
    fn complete(&self, request: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let Some((model, agent)) = self
            .agents
            .iter()
            .find(|(model, _)| *model == request.model)
        else {
            return self.fallback.complete(request);
        };
        let failed = |detail: String| LlmError::Transport {
            context: format!("agent '{model}'"),
            detail,
        };
        let prompt = prompt(request);
        let work = pin!(ask(agent, &self.folder, &prompt));
        let content = match block_on(select(work, Timer::after(TIME_LIMIT))) {
            Either::Left((answer, _)) => answer.map_err(|why| failed(why.to_string()))?,
            Either::Right(_) => {
                return Err(failed(format!(
                    "no answer in {} minutes",
                    TIME_LIMIT.as_secs() / 60
                )));
            }
        };
        Ok(ChatResponse {
            content,
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
        })
    }
}

/// The conversation as one text: an agent takes one prompt, not a list of messages.
fn prompt(request: &ChatRequest) -> String {
    let mut text = String::new();
    for message in &request.messages {
        if message.content.is_empty() {
            continue;
        }
        if message.role == ChatRole::Assistant {
            text.push_str("Your earlier answer:\n\n");
        }
        text.push_str(&message.content);
        text.push_str("\n\n");
    }
    text
}

/// Starts the agent in `folder`, gives it `prompt`, and returns its last message.
async fn ask(
    agent: &AcpAgentConfig,
    folder: &Path,
    prompt: &str,
) -> Result<String, agent_client_protocol::Error> {
    // The answer is kept here as soon as the agent ends its turn. An agent that writes one more
    // line while the connection closes exits with an error, and that error must not take the
    // place of the answer it already gave.
    let given = Mutex::new(None);
    let ended =
        Client
            .v1()
            .name("triage")
            .connect_with(AcpAgent::new(agent.clone()), async |connection| {
                connection
                    .send_request(InitializeRequest::new(ProtocolVersion::V1))
                    .block_task()
                    .await?;
                connection
                    .build_session(folder)
                    .block_task()
                    .run_until(async |SessionSetup { mut session, .. }| {
                        session.send_prompt(prompt)?;
                        let mut answer = String::new();
                        loop {
                            match session.read_update().await? {
                                SessionMessage::Message(message) => match message.into_raw() {
                                    Dispatch::Notification(note) => {
                                        keep_last_message(&mut answer, &note.params);
                                    }
                                    other => MatchDispatch::new(other)
                                        .if_request(
                                            async |request: RequestPermissionRequest,
                                                   responder: Responder<
                                                RequestPermissionResponse,
                                            >| {
                                                responder.respond(allow(&request))
                                            },
                                        )
                                        .await
                                        .otherwise_ignore()?,
                                },
                                SessionMessage::PromptResponse(response) => {
                                    response?;
                                    *given.lock().unwrap_or_else(PoisonError::into_inner) =
                                        Some(answer);
                                    return Ok(());
                                }
                                _ => {}
                            }
                        }
                    })
                    .await
            })
            .await;
    let given = given.into_inner().unwrap_or_else(PoisonError::into_inner);
    match (given, ended) {
        (Some(answer), _) => Ok(answer),
        (None, Err(why)) => Err(why),
        (None, Ok(())) => Err(agent_client_protocol::Error::internal_error()),
    }
}

/// What the agent says before a command is a note on its work. Its answer is what it says after
/// its last command.
///
/// This reads the update as plain JSON, not as the SDK's type: an agent newer than the SDK sends
/// updates that the type does not know, and one such update must not end the seat.
fn keep_last_message(answer: &mut String, update: &Value) {
    match update
        .pointer("/update/sessionUpdate")
        .and_then(Value::as_str)
    {
        Some("agent_message_chunk") => {
            if let Some(text) = update
                .pointer("/update/content/text")
                .and_then(Value::as_str)
            {
                answer.push_str(text);
            }
        }
        Some("tool_call") => answer.clear(),
        _ => {}
    }
}

/// Approves what the agent asks for, because a review has no person to ask. The agent works in
/// the repository itself, so it can change files there.
fn allow(request: &RequestPermissionRequest) -> RequestPermissionResponse {
    let option = [
        PermissionOptionKind::AllowOnce,
        PermissionOptionKind::AllowAlways,
    ]
    .iter()
    .find_map(|kind| request.options.iter().find(|option| option.kind == *kind));
    RequestPermissionResponse::new(
        option.map_or(RequestPermissionOutcome::Cancelled, |option| {
            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                option.option_id.clone(),
            ))
        }),
    )
}

#[cfg(test)]
mod tests {
    use triage_llm::client::{ChatMessage, MockLlmClient};

    use super::*;

    fn request(model: &str) -> ChatRequest {
        ChatRequest {
            model: model.to_owned(),
            messages: vec![
                ChatMessage::system("You review a change.".to_owned()),
                ChatMessage::user("Find the regression.".to_owned()),
                ChatMessage::assistant("{}".to_owned()),
                ChatMessage::user("Give the findings.".to_owned()),
            ],
            temperature_milli: 0,
            max_output_tokens: None,
            json_mode: true,
            enable_shell_tool: true,
            reasoning_effort: None,
        }
    }

    #[test]
    fn a_seat_with_another_model_goes_to_the_fallback() -> Result<(), Box<dyn std::error::Error>> {
        let answer = ChatResponse {
            content: "from the fallback".to_owned(),
            tool_calls: Vec::new(),
            usage: TokenUsage::default(),
        };
        let seats = AgentSeats::new(
            Arc::new(MockLlmClient::new(vec![answer])),
            PathBuf::from("."),
        )
        .with_agent("claude", "no-such-agent-program")?;

        assert_eq!(
            seats.complete(&request("muse"))?.content,
            "from the fallback"
        );
        // The seat named for the agent does not reach the fallback: the agent cannot start.
        assert!(seats.complete(&request("claude")).is_err());
        Ok(())
    }

    #[test]
    fn the_answer_is_what_the_agent_says_after_its_last_command() {
        let says = |text: &str| {
            serde_json::json!({"update": {"sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": text}}})
        };
        let mut answer = String::new();
        for update in [
            says("I will read the diff."),
            serde_json::json!({"update": {"sessionUpdate": "tool_call", "toolCallId": "1"}}),
            serde_json::json!({"update": {"sessionUpdate": "an_update_of_a_newer_agent"}}),
            says("{\"findings\""),
            says(":[]}"),
        ] {
            keep_last_message(&mut answer, &update);
        }
        assert_eq!(answer, "{\"findings\":[]}");
    }

    #[test]
    fn the_agent_gets_the_conversation_as_one_text() {
        assert_eq!(
            prompt(&request("claude")),
            "You review a change.\n\nFind the regression.\n\nYour earlier answer:\n\n{}\n\n\
             Give the findings.\n\n"
        );
    }
}
