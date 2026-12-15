//! Stage 1 [`EventRouter`] for GitHub pull-request, comment, Slack, and cron triggers.

use std::path::PathBuf;

use triage_git::CodePrDomain;
use triage_git::domain::{
    PrEvent, PrOutboundAction, PrOutcome, PrReviewContext, PrTrigger, PrWorkflowRequest,
};
use triage_proto::domain::PolicySnapshot;
use triage_proto::hooks::StageError;
use triage_proto::keys::{RevisionKey, RunId, SubjectKey};
use triage_proto::stages::{EventRouter, ReviewPlan, RouteCommand, RouteOutput};

const RERUN_PREFIX: &str = "@triage rerun";

/// Validates `repo` (`owner/name`) and `pr_number >= 1` and formats `github:<owner>/<name>#<pr_number>`.
///
/// # Errors
/// Returns [`StageError`] if `repo` is malformed, `pr_number` is `0`, or key validation fails.
pub fn format_pr_subject(repo: &str, pr_number: u64) -> Result<SubjectKey, StageError> {
    validate_repo_slug(repo)?;
    if pr_number == 0 {
        return Err(StageError::execution(
            "route",
            "pull request number must be >= 1",
        ));
    }
    Ok(SubjectKey::parse(format!("github:{repo}#{pr_number}"))?)
}

/// Parses `(repo, pr_number)` from a `<system>:<owner>/<name>#<pr_number>` [`SubjectKey`].
///
/// # Errors
/// Returns [`StageError`] if `subject` does not encode a valid `owner/name#pr_number`.
pub fn parse_pr_subject(subject: &SubjectKey) -> Result<(String, u64), StageError> {
    let raw = subject.as_str();
    let (_, rem) = raw.split_once(':').ok_or_else(|| {
        StageError::execution(
            "action_gate",
            format!("subject '{raw}' is missing '<system>:' prefix"),
        )
    })?;
    let (repo, pr_raw) = rem.rsplit_once('#').ok_or_else(|| {
        StageError::execution(
            "action_gate",
            format!("subject '{raw}' must use '<system>:<owner>/<name>#<pr_number>' format"),
        )
    })?;
    validate_repo_slug(repo)?;
    let pr_number = pr_raw
        .bytes()
        .all(|b| b.is_ascii_digit())
        .then(|| pr_raw.parse::<u64>().ok())
        .flatten()
        .ok_or_else(|| {
            StageError::execution(
                "action_gate",
                format!("subject '{raw}' has invalid pull request number '{pr_raw}'"),
            )
        })?;
    if pr_number == 0 {
        return Err(StageError::execution(
            "action_gate",
            format!("subject '{raw}' pull request number must be >= 1"),
        ));
    }
    Ok((repo.to_owned(), pr_number))
}

fn validate_repo_slug(repo: &str) -> Result<(), StageError> {
    let ok_seg = |s: &str| {
        !s.is_empty()
            && !matches!(s, "." | "..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    match repo.split_once('/') {
        Some((owner, name)) if ok_seg(owner) && ok_seg(name) => Ok(()),
        _ => Err(StageError::execution(
            "route",
            format!("repository '{repo}' must match '<owner>/<name>'"),
        )),
    }
}

/// Stage 1 router for [`CodePrDomain`] events originating from GitHub, Slack, and cron.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitHubEventRouter {
    repo_root: PathBuf,
    base_ref: String,
    head_ref: String,
}

impl Default for GitHubEventRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl GitHubEventRouter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            repo_root: PathBuf::from("."),
            base_ref: "main".to_owned(),
            head_ref: "HEAD".to_owned(),
        }
    }

    #[must_use]
    pub fn with_rerun_defaults(
        mut self,
        repo_root: impl Into<PathBuf>,
        base_ref: impl Into<String>,
        head_ref: impl Into<String>,
    ) -> Self {
        self.repo_root = repo_root.into();
        self.base_ref = base_ref.into();
        self.head_ref = head_ref.into();
        self
    }
}

fn route_pr_event(
    ev: &PrEvent,
    policy: &PolicySnapshot<CodePrDomain>,
) -> Result<RouteCommand<CodePrDomain>, StageError> {
    let run_id = RunId::parse(ev.run_id.as_str())?;
    let subject = format_pr_subject(&ev.repo, ev.pr_number)?;
    let revision = RevisionKey::parse(ev.head_sha.as_str())?;
    if let Some(max) = policy
        .policy
        .ext
        .max_review_rounds
        .filter(|&max| ev.context.review_round > max)
    {
        return Ok(RouteCommand::EmitOutbound(
            PrOutboundAction::SummaryComment {
                repo: ev.repo.clone(),
                pr_number: ev.pr_number,
                outcome: PrOutcome::RouteToPerson {
                    owner: "pr-reviewer".to_owned(),
                    reason: format!(
                        "Automatic review round limit ({max}) reached on round {}; hand off to a human reviewer.",
                        ev.context.review_round
                    ),
                },
                body: format!(
                    "Stopped automatic AI review after {max} rounds to avoid review churn. Hand off this pull request to a human reviewer."
                ),
                include_flowchart: false,
            },
        ));
    }
    Ok(RouteCommand::RunReview(ReviewPlan {
        run_id,
        subject,
        revision,
        review: ev.context.clone(),
    }))
}

impl EventRouter<CodePrDomain> for GitHubEventRouter {
    fn route(
        &self,
        trigger: &PrTrigger,
        policy: &PolicySnapshot<CodePrDomain>,
    ) -> Result<RouteOutput<CodePrDomain>, StageError> {
        let commands = match trigger {
            PrTrigger::PrOpened(ev) | PrTrigger::PrSynchronized(ev) => {
                vec![route_pr_event(ev, policy)?]
            }
            PrTrigger::ReviewComment(c) => {
                let is_rerun = c
                    .body
                    .trim_start()
                    .strip_prefix(RERUN_PREFIX)
                    .is_some_and(|r| r.is_empty() || r.starts_with(char::is_whitespace));
                if is_rerun {
                    vec![RouteCommand::RunReview(ReviewPlan {
                        run_id: RunId::parse(format!("rerun-comment-{}", c.comment_id))?,
                        subject: format_pr_subject(&c.repo, c.pr_number)?,
                        revision: RevisionKey::parse(format!("comment-{}", c.comment_id))?,
                        review: PrReviewContext {
                            repo_root: self.repo_root.clone(),
                            base_ref: self.base_ref.clone(),
                            head_ref: self.head_ref.clone(),
                            pr_title: format!(
                                "Rerun PR #{} requested by {}",
                                c.pr_number, c.author
                            ),
                            pr_body: c.body.clone(),
                            linked_docs: Vec::new(),
                            changed_paths_override: None,
                            review_round: 1,
                        },
                    })]
                } else {
                    vec![RouteCommand::Ignore {
                        reason: format!(
                            "review comment #{} on {}#{} does not start with '{RERUN_PREFIX}'",
                            c.comment_id, c.repo, c.pr_number
                        ),
                    }]
                }
            }
            PrTrigger::ChatMention(m) => {
                if m.channel_id.trim().is_empty()
                    || m.thread_ts.trim().is_empty()
                    || m.user_id.trim().is_empty()
                {
                    return Err(StageError::execution(
                        "route",
                        "Slack mention requires non-empty channel_id, thread_ts, and user_id",
                    ));
                }
                vec![
                    RouteCommand::EmitOutbound(PrOutboundAction::DirectReply {
                        channel_id: m.channel_id.clone(),
                        thread_ts: m.thread_ts.clone(),
                        text: format!(
                            "Acknowledged <@{}>: selecting pull request to inspect.",
                            m.user_id
                        ),
                    }),
                    RouteCommand::StartWorkflow(PrWorkflowRequest::PickChangeRequest {
                        channel_id: m.channel_id.clone(),
                        thread_ts: m.thread_ts.clone(),
                        requester: m.user_id.clone(),
                        prompt: m.text.trim().to_owned(),
                    }),
                ]
            }
            PrTrigger::CronTick(t) => {
                if t.schedule_id.trim().is_empty() {
                    return Err(StageError::execution(
                        "route",
                        "cron tick requires non-empty schedule_id",
                    ));
                }
                vec![RouteCommand::StartWorkflow(PrWorkflowRequest::RunImprove {
                    trigger_id: t.schedule_id.clone(),
                    tick_unix_secs: t.tick_unix_secs,
                })]
            }
        };
        Ok(RouteOutput { commands })
    }
}
