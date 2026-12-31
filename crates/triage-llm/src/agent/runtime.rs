//! Core owns the conversation. Triage maps provider messages and enforces shell policy.
use super::*;
use crate::agent_cli::{Channel, Handler};
use corbits_core::event::shapes::{ContentBlock, ResultBlock, Role, Turn};
use corbits_core::ports::driven::{
    Inference, InferenceInput, InferenceOutput, PortContext, StopReason, TokenUsage as Usage,
};
use corbits_core::{Agent, Failure, LocalRuntime, async_trait, tool};
use corbits_core::{Id, Stores, node::drive::random_id};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError, Weak};
use std::time::SystemTime;

#[derive(Default)]
struct Trace {
    commands: Vec<ExecutedCommand>,
    messages: Vec<ChatMessage>,
    turns: usize,
    usage: TokenUsage,
    failure: Option<LlmError>,
    progress: TurnProgress,
    complete: bool,
    recovering: bool,
    gathered: Option<String>,
    // A reply without a tool can consume a model turn without adding a shell batch.
    batch_turns: Vec<usize>,
}

struct Seat {
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    config: AgentLoopConfig,
    trace: Mutex<Trace>,
    cli: Option<Channel>,
}

impl Seat {
    fn trace(&self) -> MutexGuard<'_, Trace> {
        self.trace.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn recall(&self, key: &str) -> Result<String, String> {
        let trace = self.trace();
        if key == "map" {
            let start = self.config.gathered_from.ok_or("No map for this stage.")?;
            let map = trace
                .gathered
                .as_deref()
                .or_else(|| trace.messages.first()?.content.get(start..))
                .ok_or("No gathered context for this stage.")?;
            if self.config.map_details.is_empty() {
                return Ok(map.to_owned());
            }
            return Ok(format!("{map}\n{}", self.config.map_details));
        }
        let turn = key
            .parse::<usize>()
            .ok()
            .and_then(|batch| batch.checked_sub(1))
            .and_then(|index| trace.batch_turns.get(index))
            .copied()
            .ok_or("Use triage context map or the output number from a completed command.")?;
        let mut result = String::new();
        for command in trace.commands.iter().filter(|c| c.turn == turn) {
            result.push_str(&format_shell_tool_result(&command.output));
        }
        drop(trace);
        if result.is_empty() {
            return Err("No saved output for this turn.".into());
        }
        Ok(result)
    }

    fn fail(&self, error: LlmError) -> Failure {
        self.trace().failure.get_or_insert(error);
        Failure::new("review", "Review seat failed")
    }
}

fn history(turns: &[Turn], config: &AgentLoopConfig) -> Result<Vec<ChatMessage>, Failure> {
    let mut messages = Vec::new();
    let mut completed = 0usize;
    for (idx, turn) in turns.iter().enumerate() {
        match turn.role {
            Role::System => messages.push(ChatMessage::system(turn.text())),
            Role::Assistant => {
                completed = completed.saturating_add(1);
                let mut calls = Vec::new();
                for call in turn.tool_calls() {
                    let batch: Vec<ToolCall> = serde_json::from_value(
                        call.arguments.get("calls").cloned().unwrap_or_default(),
                    )
                    .map_err(|_| Failure::new("history", "Invalid shell batch"))?;
                    calls.extend(batch);
                }
                messages.push(ChatMessage::assistant_tool_calls(Some(turn.text()), calls));
            }
            Role::User => {
                let mut tools = false;
                for block in &turn.content {
                    if let ContentBlock::ToolResult {
                        call_id, content, ..
                    } = block
                    {
                        tools = true;
                        let output: String = content
                            .iter()
                            .filter_map(|b| match b {
                                ResultBlock::Text { text, .. } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect();
                        let results: Vec<(String, String)> = serde_json::from_str(&output)
                            .map_err(|_| {
                                Failure::new("history", format!("Missing results for {call_id}"))
                            })?;
                        messages.extend(
                            results
                                .into_iter()
                                .map(|(id, text)| ChatMessage::tool_result(id, text)),
                        );
                    }
                }
                if tools && idx.saturating_add(1) < turns.len() {
                    append_next_turn_nudge(config, completed, &mut messages);
                }
                // Core may combine the correction and the preceding tool results.
                let text = turn.text();
                if !text.is_empty() {
                    messages.push(ChatMessage::user(text));
                }
            }
        }
    }
    Ok(messages)
}

/// The CLI owns one host. Core records the stage jobs, model calls, tool
/// results and failures in the same store. Live credentials stay in the ports.
pub struct ReviewHost {
    pub runtime: LocalRuntime,
    pub review: Id,
    pub(super) stores: Stores,
    files: Mutex<HashMap<triage_proto::keys::ContentHash, String>>,
    executor: tokio::runtime::Runtime,
    provider: Provider,
    sockets: Sockets,
}

impl std::fmt::Debug for ReviewHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReviewHost")
            .field("review", &self.review)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct Sockets(PathBuf);

impl Drop for Sockets {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl ReviewHost {
    /// # Errors
    /// Returns an error when the host cannot start Core.
    pub fn new(stores: Stores, review: Id) -> Result<Self, LlmError> {
        use std::os::unix::fs::DirBuilderExt as _;
        let dir = PathBuf::from("/tmp")
            .canonicalize()
            .map_err(|err| cli_error(&err))?
            .join(format!("triage-{}", random_id()));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(|err| cli_error(&err))?;
        let sockets = Sockets(dir);
        let executor = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|err| LlmError::invalid_request(err.to_string()))?;
        let provider = Provider::default();
        let runtime = LocalRuntime::builder()
            .name("triage")
            .stores(stores.clone())
            .inference(provider.clone())
            .build()
            .map_err(|err| LlmError::invalid_request(err.to_string()))?;
        Ok(Self {
            runtime,
            review,
            stores,
            files: Mutex::default(),
            executor,
            provider,
            sockets,
        })
    }

    /// Store bytes once in this review and return a Core byte descriptor.
    ///
    /// # Errors
    /// Returns the store error before the filing is accepted.
    pub fn store_bytes(&self, bytes: &[u8]) -> Result<serde_json::Value, String> {
        let blobs = self
            .stores
            .blobs
            .as_ref()
            .ok_or("The active store cannot save attachments.")?;
        let key = triage_proto::keys::ContentHash::from_bytes(bytes);
        let mut files = self.files.lock().unwrap_or_else(PoisonError::into_inner);
        let blob = match files.entry(key) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let put = self
                    .block_on(blobs.put(&self.review, None, bytes))
                    .map_err(|e| format!("Cannot save attachment: {e}"))?;
                entry.insert(put.blob)
            }
        }
        .clone();
        drop(files);
        Ok(
            serde_json::json!({"blob":blob,"mediaType":"application/octet-stream","size":bytes.len()}),
        )
    }

    pub fn block_on<F: Future>(&self, f: F) -> F::Output {
        self.executor.block_on(f)
    }
}

#[derive(Clone, Default)]
struct Provider(Arc<Mutex<HashMap<Id, Weak<Seat>>>>);
impl Provider {
    fn seats(&self) -> MutexGuard<'_, HashMap<Id, Weak<Seat>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl Inference for Provider {
    async fn complete(
        &self,
        input: InferenceInput,
        context: PortContext,
    ) -> Result<InferenceOutput, Failure> {
        let seat = self
            .seats()
            .get(&context.run_id)
            .and_then(Weak::upgrade)
            .ok_or_else(|| Failure::new("review", "No live provider for this agent"))?;
        let mut messages = history(&input.turns, &seat.config)?;
        let (turn, progress) = {
            let mut trace = seat.trace();
            if trace.failure.is_some() {
                return Err(Failure::new("review", "Review seat failed"));
            }
            if trace.complete || seat.config.turns_exhausted(trace.turns) {
                // Core asks for a reply after the last allowed turn's shell batch. Answer
                // locally so the run closes without provider inference past the user limit.
                // It is not a model turn: turn count and usage stay untouched.
                trace.messages = messages;
                drop(trace);
                let mut local = inference_output(&ChatResponse {
                    content: String::new(),
                    tool_calls: Vec::new(),
                    usage: TokenUsage::default(),
                });
                local.served = Some(corbits_core::event::shapes::InferenceSourceRef::new(
                    usage::LOCAL.into(),
                ));
                return Ok(local);
            }
            // Only the filing handler can attest to accepted work. A line
            // printed by a shell command is never proof of submission.
            if trace.recovering
                && let Some(progress) = seat.cli.as_ref().and_then(|cli| cli.handler.progress())
            {
                messages.push(ChatMessage::user(progress));
            }
            (trace.turns.saturating_add(1), trace.progress)
        };
        let request = progress.request(&seat.config, turn, &mut messages);
        request.validate().map_err(|error| seat.fail(error))?;
        let client = Arc::clone(&seat.client);
        let response = tokio::task::spawn_blocking(move || client.complete(&request))
            .await
            .map_err(|_| Failure::new("inference", "Provider task stopped"))?
            .or_else(|err| {
                if seat.cli.is_some() && recovery::overflow(&err) {
                    let mut trace = seat.trace();
                    trace.recovering = true;
                    if trace.gathered.is_none()
                        && let Some(start) = seat.config.gathered_from
                        && let Some(system) = messages.first()
                    {
                        trace.gathered = system.content.get(start..).map(str::to_owned);
                    }
                    drop(trace);
                    Err(Failure::new(
                        recovery::OVERFLOW,
                        LlmError::ContextOverflow.to_string(),
                    ))
                } else if is_empty_sse_stream_error(&err) {
                    Ok(ChatResponse {
                        content: String::new(),
                        tool_calls: Vec::new(),
                        usage: TokenUsage::default(),
                    })
                } else {
                    Err(seat.fail(err))
                }
            })?;
        let mut trace = seat.trace();
        trace.turns = turn;
        add_usage(&mut trace.usage, response.usage);
        trace.messages = messages;
        drop(trace);
        let mut output = inference_output(&response);
        output.served = Some(corbits_core::event::shapes::InferenceSourceRef::new(
            usage::PROVIDER.into(),
        ));
        Ok(output)
    }
}

fn inference_output(response: &ChatResponse) -> InferenceOutput {
    let mut reply = Turn::assistant(
        &response.content,
        corbits_core::time::iso(SystemTime::now()),
    );
    let stop = if response.tool_calls.is_empty() {
        StopReason::End
    } else {
        StopReason::ToolUse
    };
    if let Some(first) = response.tool_calls.first() {
        reply.content.push(ContentBlock::ToolCall {
            id: first.id.clone(),
            name: SHELL_TOOL_NAME.into(),
            arguments: std::iter::once(("calls".into(), serde_json::json!(response.tool_calls)))
                .collect(),
            signature: None,
        });
    }
    let tokens = |n| u32::try_from(n).unwrap_or(u32::MAX).into();
    let mut usage = Usage::default();
    usage.input = tokens(
        response
            .usage
            .input_tokens
            .saturating_sub(response.usage.cached_input_tokens),
    );
    usage.cache_read = tokens(response.usage.cached_input_tokens);
    usage.output = tokens(response.usage.output_tokens);
    InferenceOutput::new(reply, usage, stop)
}

/// Run a model turn as one ordered batch. A later command may read a file
/// written by an earlier command. The cap and access policy apply before execution.
#[tool]
async fn shell(
    calls: Vec<ToolCall>,
    #[with] seat: Weak<Seat>,
) -> Result<corbits_core::ToolAnswer, Failure> {
    let seat = seat
        .upgrade()
        .ok_or_else(|| Failure::new("review", "Agent finished"))?;
    let worker = Arc::clone(&seat);
    tokio::task::spawn_blocking(move || worker.execute(&calls))
        .await
        .map_err(|_| Failure::new("shell", "Isolation task stopped"))?
        .map_err(|err| seat.fail(err))
}

impl Seat {
    fn execute(&self, calls: &[ToolCall]) -> Result<corbits_core::ToolAnswer, LlmError> {
        let seen = self
            .trace()
            .commands
            .iter()
            .filter(|c| c.output.exit_code == 0 && !c.output.timed_out)
            .map(|c| c.command.trim().to_owned())
            .collect();
        let plan = plan_turn_tool_calls(&self.config, &seen, calls)?;
        let mut commands = plan.run_calls.into_iter();
        let mut results = Vec::with_capacity(calls.len());
        let mut elevated = plan.had_error;
        let mut executed = 0_u64;
        for slot in plan.slots {
            match slot {
                PendingToolSlot::Immediate(msg) => results.push((msg.tool_call_id, msg.content)),
                PendingToolSlot::Pending { id, command } => {
                    let cmd = commands
                        .next()
                        .filter(|c| c.id == id)
                        .ok_or_else(|| LlmError::invalid_request("Missing planned command"))?;
                    let run = || self.isolation.exec(&cmd.command);
                    let output = match if let Some(cli) = &self.cli {
                        cli.execute(run)
                    } else {
                        run()
                    } {
                        Ok(output) => output,
                        Err(IsolationError::InvalidCommand(reason)) => {
                            elevated = true;
                            results.push((Some(id),format!("Error: invalid shell command ({reason}). Provide a non-empty valid command.")));
                            continue;
                        }
                        Err(err) => return Err(err.into()),
                    };
                    executed = executed.saturating_add(1);
                    elevated |= output.exit_code != 0 || output.timed_out;
                    results.push((Some(id.clone()), format_shell_tool_result(&output)));
                    let mut trace = self.trace();
                    let turn = trace.turns;
                    trace.commands.push(ExecutedCommand {
                        turn,
                        tool_call_id: id,
                        command,
                        output,
                    });
                }
            }
        }
        let mut trace = self.trace();
        let turn = trace.turns;
        trace.batch_turns.push(turn);
        trace.progress.had_error = elevated;
        if let Some(cli) = &self.cli {
            trace.complete = cli.handler.finish(!elevated);
            drop(trace);
            if elevated && let Some((_, feedback)) = results.last_mut() {
                feedback.push_str("\nThis batch had errors. The stage is still open. Check the failed commands. Continue any unfinished work before requesting completion.");
            }
        }
        let text = serde_json::to_string(&results)
            .map_err(|e| LlmError::invalid_request(e.to_string()))?;
        Ok(corbits_core::ToolAnswer::from(text)
            .with_detail(serde_json::json!({"executed":executed})))
    }
}

/// Run a single review seat with Core and a host-supplied isolation backend.
///
/// # Errors
/// Returns provider, command policy, isolation, or runtime errors.
pub fn run(
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    system: &str,
    user: &str,
    config: &AgentLoopConfig,
) -> Result<AgentRunResult, LlmError> {
    run_with_cli(client, isolation, system, user, config, None)
}

fn cli_error(err: &std::io::Error) -> LlmError {
    LlmError::SandboxUnavailable {
        reason: format!("Cannot open agent CLI socket: {err}"),
    }
}

pub(crate) fn run_with_cli(
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    system: &str,
    user: &str,
    config: &AgentLoopConfig,
    handler: Option<Arc<dyn Handler>>,
) -> Result<AgentRunResult, LlmError> {
    config.validate()?;
    let host = match &config.host {
        Some(host) => host
            .upgrade()
            .ok_or_else(|| LlmError::invalid_request("Review host stopped"))?,
        None => Arc::new(ReviewHost::new(Stores::in_memory(), random_id())?),
    };
    let id = random_id();
    let cli = handler.map(|handler| Channel {
        path: host.sockets.0.join(id.to_string()),
        handler,
    });
    let attempts = if cli.is_some() { 2 } else { 1 };
    let seat = Arc::new(Seat {
        client,
        isolation,
        config: config.clone(),
        trace: Mutex::default(),
        cli,
    });
    // Allow Core to record the local closing reply after the last shell batch.
    let core_turns = config
        .max_turns
        .map_or(u64::MAX, |limit| (limit as u64).saturating_add(1));
    let agent = Agent::new(format!("review/{id}"))
        .model(config.model.clone())
        .tool(shell::tool(Arc::downgrade(&seat)))
        .retry(attempts, std::time::Duration::ZERO)
        .max_turns(core_turns);
    let agent = recovery::Recovering::new(agent, config, seat.cli.is_some());
    host.provider
        .seats()
        .insert(id.clone(), Arc::downgrade(&seat));
    let review = async {
        let run = host
            .runtime
            .start(&agent, serde_json::json!({
                "conversation": [Turn::new(Role::System, vec![ContentBlock::text(system)], corbits_core::time::iso(SystemTime::now()))],
                "content":user,
            }))
            .run_id(id.to_string())
            .label("review", host.review.to_string())
            .label("role", &config.role)
            .await.map_err(|err| LlmError::invalid_request(err.to_string()))?;
        run.ended()
            .await
            .map_err(|err| LlmError::invalid_request(err.to_string()))
    };
    let report = host.block_on(async {
        let Some(cli) = &seat.cli else {
            return review.await;
        };
        let listener = tokio::net::UnixListener::bind(&cli.path).map_err(|err| cli_error(&err))?;
        let weak = Arc::downgrade(&seat);
        let recall = move |key: &str| weak.upgrade().ok_or("Agent finished.")?.recall(key);
        tokio::select! {
            outcome = review => outcome,
            err = cli.serve(listener,recall) => Err(cli_error(&err)),
        }
    });
    host.provider.seats().remove(&id);
    if config.host.is_none() {
        host.block_on(host.runtime.shutdown());
    }
    let report = report?;
    let trace = std::mem::take(&mut *seat.trace());
    if let Some(error) = trace.failure {
        return Err(error);
    }
    if let Some(error) = report.error {
        if error.code() == Some(recovery::OVERFLOW) {
            return Err(LlmError::ContextOverflow);
        }
        return Err(LlmError::invalid_request(error.to_string()));
    }
    Ok(AgentRunResult {
        content: report.reply.unwrap_or_default(),
        turns: trace.turns,
        commands: trace.commands,
        total_usage: trace.usage,
        messages: trace.messages,
    })
}
