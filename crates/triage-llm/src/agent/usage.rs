//! Aggregate only recorded outcomes. Core's per-run `UsageView` excludes child runs
//! and resets its attempt count after a successful inference.
use super::ReviewHost;
use corbits_core::{
    event::{
        Event, Op, Payload, Recorded,
        shapes::{ResultContent, TokenUsage, ToolResult},
    },
    ports::{ListRunsRequest, ReadRequest},
    time::instant_ms,
};

pub(super) const LOCAL: &str = "triage-local";
pub(super) const PROVIDER: &str = "triage-provider";

/// Aggregated LLM call and token usage counters collected across one review run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InferenceMetrics {
    /// Completed LLM inference requests.
    pub calls: u64,
    /// Requests made after failed inference attempts, including context recovery.
    pub retries: u64,
    /// At least one measurement was unavailable in the saved history.
    pub incomplete: bool,
    /// Total prompt/input tokens processed (including cached tokens).
    pub prompt_tokens: u64,
    /// Prompt tokens served from the provider KV cache.
    pub cached_tokens: u64,
    /// Completion/output tokens generated.
    pub completion_tokens: u64,
}

impl InferenceMetrics {
    /// Returns the KV-cache hit percentage in tenths (`800` = `80.0%`).
    #[must_use]
    pub fn cache_hit_tenths_pct(self) -> u64 {
        u128::from(self.cached_tokens)
            .saturating_mul(1_000)
            .checked_div(u128::from(self.prompt_tokens))
            .map_or(0, |scaled| u64::try_from(scaled).unwrap_or(1_000))
    }
}

/// Measurements from one review and its agents.
#[derive(Debug, Default)]
pub struct ReviewUsage {
    /// Time from the first to the last workflow event, including pauses.
    pub duration: std::time::Duration,
    /// Model responses and retries across all review stages.
    pub metrics: InferenceMetrics,
    /// Shell commands executed by agents, excluding host checks.
    pub executed_commands: u64,
}

impl ReviewHost {
    /// Read the review's history without starting agents or appending events.
    /// Missing measurements yield partial totals so callers can still show findings.
    pub async fn usage(&self) -> ReviewUsage {
        let mut totals = ReviewUsage::default();
        if self.read_usage(&mut totals).await.is_none() {
            totals.metrics.incomplete = true;
        }
        totals
    }

    async fn read_usage(&self, totals: &mut ReviewUsage) -> Option<()> {
        let log = &self.stores.log;
        let events = log.read(ReadRequest::new(self.review.clone())).await.ok()?;
        let first = events.first().and_then(|e| instant_ms(&e.at))?;
        let last = events.last().and_then(|e| instant_ms(&e.at))?;
        totals.duration =
            std::time::Duration::from_millis(u64::try_from(last.saturating_sub(first)).ok()?);

        let mut query = ListRunsRequest::default();
        query.labels =
            Some(serde_json::from_value(serde_json::json!({"review":self.review})).ok()?);
        loop {
            let page = log.list_runs(query.clone()).await.ok()?;
            for id in page.run_ids {
                let events = log.read(ReadRequest::new(id.clone())).await.ok()?;
                // Only old runs with spilled shell output require full bodies.
                if events.iter().any(needs_results) {
                    let run = self.runtime.open(id.as_str()).await.ok()?;
                    add_agent(totals, &run.events().await.ok()?)?;
                } else {
                    add_agent(totals, &events)?;
                }
            }
            query.cursor = page.cursor;
            if query.cursor.is_none() {
                return Some(());
            }
        }
    }
}

fn needs_results(event: &Event) -> bool {
    let Payload::Outcome(outcome) = &event.payload else {
        return false;
    };
    event.blobs.is_some()
        && matches!(outcome.recorded(), Some(Recorded::ToolsRun(t)) if t.result.detail.is_none())
}

fn commands(result: &ToolResult) -> Option<u64> {
    if let Some(count) = result
        .detail
        .as_ref()
        .and_then(|v| v.get("executed"))
        .and_then(serde_json::Value::as_u64)
    {
        return Some(count);
    }
    let ResultContent::Text(text) = &result.content else {
        return None;
    };
    let results: Vec<(Option<String>, String)> = serde_json::from_str(text).ok()?;
    Some(
        results
            .iter()
            .filter(|(_, s)| s.starts_with("exit_code: "))
            .count() as u64,
    )
}

fn add_agent(totals: &mut ReviewUsage, events: &[Event]) -> Option<()> {
    let mut retry = false;
    let metrics = &mut totals.metrics;
    let mut usage = TokenUsage::default();
    for event in events {
        let Payload::Outcome(outcome) = &event.payload else {
            continue;
        };
        match outcome.recorded() {
            Some(Recorded::InferenceComplete(reply)) => {
                // Core records the local closing turn too. Older logs did not
                // name its source, but its reply and usage were both empty.
                if reply.served.as_ref().is_some_and(|s| s.source_id == LOCAL)
                    || (reply.served.is_none()
                        && reply.usage == TokenUsage::default()
                        && reply.turn.text().is_empty()
                        && reply.turn.tool_calls().is_empty())
                {
                    continue;
                }
                std::ops::AddAssign::add_assign(&mut usage, reply.usage);
                metrics.calls = metrics.calls.saturating_add(1);
            }
            Some(Recorded::ToolsRun(output)) => {
                totals.executed_commands = totals
                    .executed_commands
                    .saturating_add(commands(&output.result)?);
                continue;
            }
            None if outcome.op() == Some(Op::ToolsRun) => {
                // A batch can stop after executing only some of its commands.
                metrics.incomplete = true;
                continue;
            }
            None if outcome.op() == Some(Op::InferenceComplete) => {
                // Older agents discarded the usage of a successful text-only reply.
                if outcome
                    .failure()
                    .is_some_and(|f| f.code() == Some("missing_submission"))
                {
                    metrics.calls = metrics.calls.saturating_add(1);
                    metrics.incomplete = true;
                    retry = false;
                    continue;
                }
            }
            _ => continue,
        }
        metrics.retries = metrics.retries.saturating_add(u64::from(retry));
        retry = outcome.failure().is_some();
    }
    let tokens = |n| serde_json::from_value::<u64>(serde_json::json!(n)).ok();
    metrics.prompt_tokens = metrics
        .prompt_tokens
        .saturating_add(tokens(usage.input)?)
        .saturating_add(tokens(usage.cache_read)?);
    metrics.cached_tokens = metrics
        .cached_tokens
        .saturating_add(tokens(usage.cache_read)?);
    metrics.completion_tokens = metrics
        .completion_tokens
        .saturating_add(tokens(usage.output)?);
    Some(())
}
