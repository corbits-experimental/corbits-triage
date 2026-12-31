//! Agent-facing executable. Each module owns its commands and typed output.
//! Each shell can reach only its agent's command socket. Shell output is never a filing.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use crate::{AgentLoopConfig, Isolation, LlmClient, LlmError};

/// A file read by the agent executable. The host never opens a supplied path.
#[derive(Debug)]
pub struct Upload {
    filename: String,
    bytes: Vec<u8>,
}

impl Upload {
    /// # Errors
    /// Reject missing or malformed uploads before saving any evidence.
    pub fn parse(value: &str) -> Result<Self, String> {
        use base64::Engine as _;
        #[derive(serde::Deserialize)]
        struct Wire {
            filename: String,
            base64: String,
        }
        let wire: Wire = serde_json::from_str(value)
            .map_err(|_| "Supply a readable regular file in this shell.")?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(wire.base64)
            .map_err(|_| "Invalid file contents. Resubmit the file.")?;
        Ok(Self {
            filename: wire.filename,
            bytes,
        })
    }

    /// # Errors
    /// A file requires an active review with a blob store.
    pub fn save(
        self,
        host: Option<&std::sync::Weak<crate::agent::ReviewHost>>,
    ) -> Result<serde_json::Value, String> {
        let host = host
            .and_then(std::sync::Weak::upgrade)
            .ok_or("No active review store. Supply text instead.")?;
        let file = host.store_bytes(&self.bytes)?;
        Ok(serde_json::json!({"filename":self.filename,"file":file}))
    }
}

/// Implement this for a stage's result type. Validate before mutating it.
pub trait Commands: Debug + Send + 'static {
    fn help(&self) -> &str;
    /// # Errors
    /// Reject invalid arguments with the correction the agent should make.
    fn submit(&mut self, args: &[&str]) -> Result<(), String>;
    /// Module-specific identifier, if the accepted item can be extended later.
    fn receipt(&self, _args: &[&str]) -> Option<String> {
        None
    }
    /// Whether a matching correction identifies one item without a retry ID.
    fn identifiable(&self, _original: &[&str]) -> bool {
        false
    }
    /// Prefix for a correction receipt. Return None for an unknown verb.
    fn retry_target(&self, args: &[&str]) -> Option<String> {
        args.first().map(|cmd| (*cmd).to_owned())
    }
    /// Match the original rejected command against a proposed correction.
    fn corrects(&self, original: &[&str], args: &[&str]) -> bool {
        self.retry_target(original) == self.retry_target(args)
    }
    fn pending(&self) -> Option<String> {
        None
    }
}

struct Rejection {
    target: String,
    original: String,
}

impl Rejection {
    fn matches(&self, items: &impl Commands, args: &[&str]) -> bool {
        let original: Vec<_> = self.original.split('\0').collect();
        items.corrects(&original, args)
    }
}

struct Filings<C> {
    items: C,
    saved: BTreeMap<triage_proto::keys::ContentHash, String>,
    rejected: BTreeMap<usize, Rejection>,
    next: usize,
    done: bool,
    failed: bool,
}

impl<C: Commands> Filings<C> {
    fn apply(&mut self, args: &[&str]) -> Result<String, String> {
        let (args, finish) = match args {
            ["done"] => (&[][..], true),
            ["--done"] | ["done", "--done"] => {
                return Err(
                    "Run triage done with no flags. Use --done only on a submission.".into(),
                );
            }
            [command @ .., "--done"] if !command.is_empty() => (command, true),
            _ => (args, false),
        };
        let saved = if args.is_empty() {
            String::new()
        } else {
            format!("Saved {}. ", self.file(args)?)
        };
        let pending = self.rejects().or_else(|| self.items.pending());
        if finish {
            if let Some(todo) = pending {
                return Err(format!(
                    "{saved}Not done. {todo} Then run triage done again."
                ));
            }
            self.done = true;
            return Ok(format!("{saved}Completion requested."));
        }
        let next = pending.unwrap_or_else(|| "File another item or run triage done.".into());
        Ok(format!("{saved}{next}"))
    }

    fn file(&mut self, args: &[&str]) -> Result<String, String> {
        let (id, args) = if let ["retry", token, rest @ ..] = args {
            let id = token
                .parse()
                .map_err(|_| "Use triage retry ID COMMAND ...")?;
            let Some(expected) = self.rejected.get(&id) else {
                let todo = self
                    .rejects()
                    .unwrap_or_else(|| "File new items without retry.".into());
                return Err(format!("#{id} is not a rejected item. {todo}"));
            };
            if !expected.matches(&self.items, rest) {
                let expected = &expected.target;
                return Err(format!(
                    "Rejected #{id} is a different item. Correct it with triage retry {id} {expected} ... File any other item without retry."
                ));
            }
            (id, rest)
        } else {
            let mut matches = self
                .rejected
                .iter()
                .filter(|(_, item)| item.matches(&self.items, args));
            if let Some((&id, item)) = matches.next() {
                let original: Vec<_> = item.original.split('\0').collect();
                if matches.next().is_some() || !self.items.identifiable(&original) {
                    return Err(format!(
                        "This may match rejected #{id}. Correct it with triage retry {id} {} ...",
                        item.target
                    ));
                }
                (id, args)
            } else {
                self.next = self.next.saturating_add(1);
                (self.next, args)
            }
        };
        let identity = triage_proto::keys::ContentHash::from_bytes(args.join("\0").as_bytes());
        let saved = if let Some(existing) = self.saved.get(&identity) {
            if let Some(item) = self.rejected.get(&id) {
                let target = &item.target;
                return Err(format!(
                    "Already saved as {existing}. Rejected #{id} is still open. Correct it with triage retry {id} {target} ..."
                ));
            }
            existing.clone()
        } else {
            if let Err(reason) = self.items.submit(args) {
                let Some(target) = self.items.retry_target(args) else {
                    return Err(format!("{reason} Run triage --help."));
                };
                self.rejected.entry(id).or_insert_with(|| Rejection {
                    target: target.clone(),
                    original: args.join("\0"),
                });
                return Err(format!(
                    "Rejected #{id}. {reason} Correct with triage retry {id} {target} ..."
                ));
            }
            let saved = self.items.receipt(args).unwrap_or_else(|| format!("#{id}"));
            self.saved.insert(identity, saved.clone());
            saved
        };
        self.rejected.remove(&id);
        Ok(saved)
    }

    /// Every open rejection with the retry that corrects it.
    fn rejects(&self) -> Option<String> {
        let todo: Vec<_> = self
            .rejected
            .iter()
            .map(|(id, item)| format!("triage retry {id} {} ...", item.target))
            .collect();
        (!todo.is_empty()).then(|| format!("Correct each rejected item: {}", todo.join("; ")))
    }
}

tokio::task_local! {
    static SOCKET: PathBuf;
}

/// The host supplies this callback to the isolation plugin. Only a shell running
/// for this agent can receive the endpoint. No path enters the model transcript.
#[must_use]
pub fn socket() -> Option<PathBuf> {
    SOCKET.try_with(Clone::clone).ok()
}

pub(crate) trait Handler: Send + Sync {
    fn progress(&self) -> Option<String>;
    fn start(&self);
    fn submit(&self, args: &[String]) -> Result<String, String>;
    fn finish(&self, success: bool) -> bool;
}

impl<C: Commands> Handler for Mutex<Filings<C>> {
    fn progress(&self) -> Option<String> {
        let state = self.lock().unwrap_or_else(PoisonError::into_inner);
        let saved = state.saved.values().cloned().collect::<Vec<_>>().join(", ");
        let pending = state.rejects().or_else(|| state.items.pending());
        drop(state);
        if saved.is_empty() {
            return pending;
        }
        Some(format!(
            "Already saved: {saved}. {}",
            pending.unwrap_or_default()
        ))
    }

    fn start(&self) {
        self.lock().unwrap_or_else(PoisonError::into_inner).done = false;
    }
    fn submit(&self, args: &[String]) -> Result<String, String> {
        let mut state = self.lock().unwrap_or_else(PoisonError::into_inner);
        let args: Vec<_> = args.iter().map(String::as_str).collect();
        state.done = false;
        if args.iter().any(|arg| arg.contains('\0')) {
            state.failed = true;
            return Err("Remove NUL characters from the command.".into());
        }
        if matches!(
            args.as_slice(),
            [] | ["help" | "-h" | "--help", ..] | [_, "--help", ..]
        ) {
            return Ok(help(&state.items));
        }
        let result = state.apply(&args);
        state.failed |= result.is_err();
        result
    }
    fn finish(&self, success: bool) -> bool {
        let mut state = self.lock().unwrap_or_else(PoisonError::into_inner);
        let failed = std::mem::take(&mut state.failed);
        state.done &= success && !failed;
        state.done
    }
}

pub(crate) struct Channel {
    pub path: PathBuf,
    pub handler: Arc<dyn Handler>,
}

impl Channel {
    pub(crate) fn execute<T>(&self, f: impl FnOnce() -> T) -> T {
        self.handler.start();
        SOCKET.sync_scope(self.path.clone(), f)
    }

    pub(crate) async fn serve(
        &self,
        listener: tokio::net::UnixListener,
        recall: impl Fn(&str) -> Result<String, String> + Send + Clone + 'static,
    ) -> std::io::Error {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        // A pipeline may open several clients before any of them finishes.
        let mut clients = tokio::task::JoinSet::new();
        loop {
            let accepted = tokio::select! {
                result = listener.accept() => result,
                Some(_) = clients.join_next() => continue,
            };
            let (mut stream, _) = match accepted {
                Ok(pair) => pair,
                Err(err) => return err,
            };
            let handler = Arc::downgrade(&self.handler);
            let recall = recall.clone();
            clients.spawn(async move {
                let mut buf = Vec::new();
                if stream.read_to_end(&mut buf).await.is_err() {
                    return;
                }
                let reply = match serde_json::from_slice::<Vec<String>>(&buf) {
                    Ok(args) => match handler.upgrade() {
                        Some(handler) => {
                            tokio::task::spawn_blocking(move || match args.as_slice() {
                                [cmd, key] if cmd == "context" => recall(key),
                                _ => handler.submit(&args),
                            })
                            .await
                            .unwrap_or_else(|_| {
                                Err("The filing handler stopped. Retry the command.".into())
                            })
                        }
                        None => return,
                    },
                    Err(_) => Err("Invalid request. Use triage --help.".into()),
                };
                if let Ok(bytes) = serde_json::to_vec(&reply) {
                    let _ = stream.write_all(&bytes).await;
                }
            });
        }
    }
}

fn help(commands: &impl Commands) -> String {
    format!(
        "Use triage COMMAND with quoted arguments. Use - for a final value from stdin.\n{}\nFinish once. Append --done to a submission to save it and finish. If nothing remains to submit, run exactly `triage done` with no flags.",
        commands.help()
    )
}

/// Run a stage in its configured shell. Only accepted submissions reach the caller.
/// A stopped agent returns its accepted items alongside the interruption.
///
/// # Errors
/// Returns an error when the runtime cannot run the CLI or recover its state.
pub fn run<C: Commands>(
    client: Arc<dyn LlmClient>,
    isolation: Arc<dyn Isolation>,
    system: &str,
    prompt: &str,
    config: &AgentLoopConfig,
    commands: C,
) -> Result<(C, Option<LlmError>), LlmError> {
    let help = help(&commands);
    let filings = Arc::new(Mutex::new(Filings {
        items: commands,
        saved: BTreeMap::new(),
        rejected: BTreeMap::new(),
        next: 0,
        done: false,
        failed: false,
    }));
    let prompt = format!(
        "{prompt}\n\nSubmit via shell. triage is ready on PATH. The full syntax is below. Skip CLI discovery and help. Combine submissions with && in one shell call. Each command reports success or a correction immediately. On failure, fix the rejected item and submit any remaining items. Text replies cannot file results.\n{help}"
    );
    let result = crate::agent::runtime::run_with_cli(
        client,
        isolation,
        system,
        &prompt,
        config,
        Some(Arc::clone(&filings) as Arc<dyn Handler>),
    );
    let state = Arc::try_unwrap(filings)
        .map_err(|_| LlmError::invalid_request("Agent CLI did not stop"))?
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner);
    let stopped = result
        .err()
        .or_else(|| (!state.done).then_some(LlmError::IncompleteStage));
    Ok((state.items, stopped))
}
