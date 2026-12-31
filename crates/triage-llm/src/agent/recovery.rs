//! Compact only on provider rejection. Never restart the agent or replay a tool.
use corbits_core::event::shapes::{ContentBlock, ResultBlock, Role, Turn};
use corbits_core::event::{Call, Decision, Issued, decision::TurnCompacted};
use corbits_core::{Agent, Cause, Command, Director, DirectorError, Draft, On, RunState, Tool};

use crate::LlmError;

pub(super) const OVERFLOW: &str = "context-overflow";

pub(super) fn overflow(error: &LlmError) -> bool {
    match error {
        LlmError::ContextOverflow => true,
        LlmError::ApiError {
            status_code: Some(400 | 413 | 422),
            body,
        } => serde_json::from_str(body).is_ok_and(|value| LlmError::context_rejected(&value)),
        _ => false,
    }
}

#[derive(Clone)]
pub(super) struct Recovering {
    agent: Agent,
    hash: String,
    gathered_from: Option<usize>,
    filing_turns: u64,
}

impl Recovering {
    pub(super) fn new(agent: Agent, config: &super::AgentLoopConfig, filing: bool) -> Self {
        let gathered_from = config.gathered_from;
        let filing_turns = if filing {
            config.max_turns.map_or(u64::MAX, |n| n as u64)
        } else {
            0
        };
        let hash = format!(
            "triage-context-2/{gathered_from:?}/{filing_turns}/{}",
            agent.hash()
        );
        Self {
            agent,
            hash,
            gathered_from,
            filing_turns,
        }
    }
}

impl Director for Recovering {
    fn director_ref(&self) -> &str {
        self.agent.director_ref()
    }
    fn hash(&self) -> &str {
        &self.hash
    }
    fn tools(&self) -> &[Tool] {
        self.agent.tools()
    }
    fn modules(&self) -> &[std::sync::Arc<dyn corbits_core::modules::Module>] {
        self.agent.modules()
    }
    fn asks_model(&self) -> bool {
        self.agent.asks_model()
    }

    fn decide(&self, state: &RunState, cause: &Cause) -> Result<Vec<Command>, DirectorError> {
        let mut run = Draft::new(state, cause);
        let Some((intent, _)) = cause.outcome() else {
            return self.agent.decide(state, cause);
        };
        let Call::Kernel(Issued::InferenceComplete(ask)) = &intent.call else {
            return self.agent.decide(state, cause);
        };
        match run.on() {
            // A text-only provider reply still incurred usage. Let Core record it
            // and attach the correction to the next request only.
            On::ModelReply(Ok(output))
                if state.usage.inferences < self.filing_turns
                    && output
                        .served
                        .as_ref()
                        .is_some_and(|s| s.source_id == super::usage::PROVIDER)
                    && output.stop_reason == corbits_core::ports::driven::StopReason::End
                    && ask.turns.is_none() =>
            {
                let mut next = ask.clone();
                next.turns = Some(vec![Turn::user(
                    "Text cannot submit work. Use the shell to file missing items and run triage done. Check existing receipts first.",
                    run.now().clone(),
                )]);
                run.infer(next);
                return run.finish();
            }
            On::ModelReply(Err(error)) if error.code() == Some(OVERFLOW) => {}
            _ => return self.agent.decide(state, cause),
        }
        // Preserve the diff and the cached prefix if moving command output is enough.
        for role in [Role::User, Role::System] {
            let mut batch = 0usize;
            for entry in state.conversation.iter().filter(|e| e.turn.role == role) {
                if matches!(
                    entry.turn.content.as_slice(),
                    [ContentBlock::ToolResult { .. }]
                ) {
                    batch = batch.saturating_add(1);
                }
                if let Some(turn) = compact(&entry.turn, self.gathered_from, batch) {
                    run.append(Decision::TurnCompacted(TurnCompacted {
                        from_seq: entry.seq.try_into()?,
                        to_seq: entry.seq.try_into()?,
                        summary: vec![turn],
                        compactor: "triage".into(),
                        reason: OVERFLOW.into(),
                    }));
                }
            }
            if !run.commands().is_empty() {
                run.infer(ask.clone());
                return run.finish();
            }
        }
        self.agent.decide(state, cause)
    }
}

// Retain the trusted prefix, original task, command IDs, receipts and corrections.
// Every replacement must shrink the input and be stable on the next overflow.
fn compact(turn: &Turn, start: Option<usize>, batch: usize) -> Option<Turn> {
    match turn.content.as_slice() {
        [ContentBlock::Text { text, .. }] if turn.role == Role::System => {
            let (base, body) = text.split_at_checked(start?)?;
            let compact = map(body)?;
            (compact.len() < body.len()).then(|| {
                Turn::new(
                    Role::System,
                    vec![ContentBlock::text(format!("{base}{compact}"))],
                    turn.at.clone(),
                )
            })
        }
        [ContentBlock::ToolResult { .. }] => {
            let mut result = turn.clone();
            let [ContentBlock::ToolResult { content, .. }] = result.content.as_mut_slice() else {
                return None;
            };
            let [ResultBlock::Text { text, .. }] = content.as_mut_slice() else {
                return None;
            };
            let mut outputs: Vec<(Option<String>, String)> = serde_json::from_str(text).ok()?;
            let mut changed = false;
            for (_, output) in &mut outputs {
                if output.starts_with("exit_code: 0\nstdout:\n") {
                    let notice = format!(
                        "Command completed. Inspect saved output with `triage context {batch} | grep ...`. Do not repeat it."
                    );
                    if notice.len() < output.len() {
                        *output = notice;
                        changed = true;
                    }
                }
            }
            if !changed {
                return None;
            }
            *text = serde_json::to_string(&outputs).ok()?;
            Some(result)
        }
        _ => None,
    }
}

// Prefer keeping the diff, instructions and prose. If that still won't
// fit, keep a directory of the original sections. Never shorten the task.
fn map(body: &str) -> Option<String> {
    use std::fmt::Write as _;
    const INDEX: &str = "\n\nGathered sections (use `triage context map | grep -n ...` to inspect original evidence):\n";
    const TABLES: &str = "\n\nTables moved to the shell. For relevant rows use `triage context map | grep -n -F -- \"symbol\"`. Avoid printing the entire map.\n";
    if body.starts_with(INDEX) {
        return None;
    }
    if !body.starts_with(TABLES) {
        let mut lines = body.lines().enumerate().peekable();
        let mut out = TABLES.to_owned();
        while let Some((i, line)) = lines.next() {
            if !line.starts_with('|') {
                let _ = writeln!(out, "{line}");
                continue;
            }
            let first = i.saturating_add(1);
            let mut last = first;
            while lines.next_if(|(_, row)| row.starts_with('|')).is_some() {
                last = last.saturating_add(1);
            }
            let _ = writeln!(out, "{line}\nOriginal table on lines {first}-{last}.");
        }
        if out.len() < body.len() {
            return Some(out);
        }
    }
    let mut out = INDEX.to_owned();
    for line in body.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            let _ = writeln!(out, "- {name}");
        }
    }
    Some(out)
}
