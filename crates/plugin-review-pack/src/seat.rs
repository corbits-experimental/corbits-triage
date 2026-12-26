//! The seat of a lens: a folder and a command through which the lens does its work.
//!
//! By default a lens gives all its findings in one JSON answer at the end. A host can name a
//! folder and its own program with [`seats_in`]. Then each lens gets a folder there with a
//! command `triage`, and the lens works through that command from its shell: it reads the
//! gathered context, files each finding the moment it has the evidence, and says when it is
//! done. A finding is checked when it is filed, so the lens can correct it at once, and it is
//! kept when the conversation ends early.
//!
//! The verifier gets a seat for each of its conversations in the same way: it reads one
//! candidate, checks it, and records that verdict before it takes the next one. The brief gets
//! a seat too: it writes the brief, each open question and the route through the command.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use triage_llm::json::strip_json_code_fence;
use triage_proto::hooks::StageError;
use triage_proto::keys::PluginId;

use crate::context;
use crate::response::{StructuredAnalyzerResponse, decode_analyzer_response};

const COMMAND: &str = "triage";
const CONTEXT: &str = "context";
const FILED: &str = "filed.jsonl";
const CANDIDATES: &str = "candidates";
const TITLES: &str = "titles";
const VERDICTS: &str = "verdicts.jsonl";
const ASK: &str = "ask";
const BRIEF: &str = "brief.md";
const SAID: &str = "said.jsonl";
const DONE: &str = "done";

static HOST: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();

/// Gives each lens a seat in `folder`, for the rest of the process. `program` is the host's own
/// program: it must run [`run`] for the arguments `seat <seat folder> <command...>`.
///
/// # Errors
/// Returns a message if the folder cannot be made, or if other seats are already in use.
pub fn seats_in(folder: &Path, program: &Path) -> Result<(), String> {
    context::write_to(&folder.join(CONTEXT))?;
    let used = HOST.get_or_init(|| (folder.to_path_buf(), program.to_path_buf()));
    if used.0 == folder {
        Ok(())
    } else {
        Err(format!("seats are already in '{}'", used.0.display()))
    }
}

static EARLIER: OnceLock<PathBuf> = OnceLock::new();

/// Takes the findings of each lens from the seats of an earlier review in `folder`, for the
/// rest of the process. No lens has a conversation, so a host can try the verifier alone on the
/// same candidates.
///
/// # Errors
/// Returns a message if `folder` is not a folder, or if another one is already in use.
pub fn lenses_from(folder: &Path) -> Result<(), String> {
    if !folder.is_dir() {
        return Err(format!("'{}' is not a folder", folder.display()));
    }
    let used = EARLIER.get_or_init(|| folder.to_path_buf());
    if used == folder {
        Ok(())
    } else {
        Err(format!("lenses are already read from '{}'", used.display()))
    }
}

/// What `lens` filed in the earlier review, when the host named one.
///
/// # Errors
/// Fails when that review has no seat of `lens`.
pub(crate) fn earlier(lens: &PluginId) -> Result<Option<StructuredAnalyzerResponse>, StageError> {
    let Some(seats) = EARLIER.get() else {
        return Ok(None);
    };
    let mut all = StructuredAnalyzerResponse::default();
    let mut parts = (1..)
        .map(|part| Seat {
            folder: seat_folder(seats, lens, part),
        })
        .take_while(|seat| seat.folder.join(FILED).is_file())
        .peekable();
    if parts.peek().is_none() {
        return Err(StageError::execution(
            "analyze",
            format!("'{}' has no seat of lens '{lens}'", seats.display()),
        ));
    }
    for seat in parts {
        let filed = seat.read("");
        all.findings.extend(filed.findings);
        all.ruled_out.extend(filed.ruled_out);
        all.notes.extend(filed.notes);
    }
    Ok(Some(all))
}

/// The folder of a lens in `seats`. A lens that reads the change in parts has one for each part.
fn seat_folder(seats: &Path, lens: &PluginId, part: usize) -> PathBuf {
    if part == 1 {
        seats.join(lens.as_str())
    } else {
        seats.join(format!("{lens}.part-{part}"))
    }
}

/// The seat of one conversation of a lens, when the host gives seats.
pub(crate) struct Seat {
    folder: PathBuf,
}

/// Opens the seat of `lens` for `part` of the change, with nothing filed. `None` when the host
/// gives no seats, or when the seat cannot be made; the lens then answers with JSON as usual.
pub(crate) fn open(lens: &PluginId, part: usize) -> Option<Seat> {
    let (seats, program) = HOST.get()?;
    let folder = seat_folder(seats, lens, part);
    make_empty(&folder)?;
    // An earlier review can have had more parts; `earlier` reads up to the first gap.
    let _ = fs::remove_dir_all(seat_folder(seats, lens, part.saturating_add(1)));
    fs::write(folder.join(FILED), "").ok()?;
    place_command(&folder, program)?;
    Some(Seat { folder })
}

/// Makes the folder of a seat, without what an earlier review left in it.
fn make_empty(folder: &Path) -> Option<()> {
    let _ = fs::remove_dir_all(folder);
    fs::create_dir_all(folder).ok()
}

/// Puts the command of the seat in its folder.
fn place_command(folder: &Path, program: &Path) -> Option<()> {
    let command = folder.join(COMMAND);
    fs::write(
        &command,
        format!(
            "#!/bin/sh\nexec '{}' seat '{}' \"$@\"\n",
            program.display(),
            folder.display()
        ),
    )
    .ok()?;
    make_runnable(&command)
}

static CHECKS: AtomicUsize = AtomicUsize::new(0);

/// What a verifier conversation decides about the items of its seat.
#[derive(Clone, Copy)]
pub(crate) enum Ask {
    /// Whether each candidate is real: `pass`, `filter` or `elevate`.
    Check,
    /// Which candidates are copies of another one: `copy`.
    Merge,
    /// Which checked findings a maintainer must see before the merge: `send` or `note`.
    Cut,
}

impl Ask {
    const fn name(self) -> &'static str {
        match self {
            Self::Check => "verifier",
            Self::Merge => "merge",
            Self::Cut => "cut",
        }
    }

    fn of(folder: &Path) -> Self {
        match fs::read_to_string(folder.join(ASK)).as_deref() {
            Ok("merge") => Self::Merge,
            Ok("cut") => Self::Cut,
            _ => Self::Check,
        }
    }

    fn words(self) -> &'static str {
        match self {
            Self::Check => prompt!("seat/verifier.md"),
            Self::Merge => prompt!("seat/merge.md"),
            Self::Cut => prompt!("seat/cut.md"),
        }
    }

    /// Whether `word` is a command of this ask that records a decision.
    fn decides(self, word: &str) -> bool {
        matches!(
            (self, word),
            (Self::Check, "pass" | "filter" | "elevate")
                | (Self::Merge, "copy")
                | (Self::Cut, "send" | "note")
        )
    }

    fn help(self) -> &'static str {
        match self {
            Self::Check => prompt!("seat/verifier-help.md"),
            Self::Merge => prompt!("seat/merge-help.md"),
            Self::Cut => prompt!("seat/cut-help.md"),
        }
    }
}

/// The seat of one verifier conversation: its candidates, and the verdicts it records.
pub(crate) struct CheckSeat {
    folder: PathBuf,
    ask: Ask,
}

/// Opens a verifier seat for `candidates`: the id, the title and the full text of each one.
/// `None` when the host gives no seats, or when the seat cannot be made; the verifier then
/// answers with JSON as usual.
pub(crate) fn open_check(ask: Ask, candidates: &[(usize, &str, String)]) -> Option<CheckSeat> {
    let (seats, program) = HOST.get()?;
    let number = CHECKS.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    let folder = seats.join(format!("{}-{number}", ask.name()));
    let texts = folder.join(CANDIDATES);
    make_empty(&folder)?;
    fs::create_dir_all(&texts).ok()?;
    let mut titles = String::new();
    for (id, title, text) in candidates {
        fs::write(texts.join(format!("{id}.md")), text).ok()?;
        let _ = writeln!(titles, "{id}\t{title}");
    }
    fs::write(folder.join(TITLES), titles).ok()?;
    fs::write(folder.join(VERDICTS), "").ok()?;
    fs::write(folder.join(ASK), ask.name()).ok()?;
    place_command(&folder, program)?;
    Some(CheckSeat { folder, ask })
}

impl CheckSeat {
    /// The words that tell the verifier how to work.
    pub(crate) fn words(&self) -> String {
        with_command(self.ask.words(), &self.folder)
    }

    /// How many candidates have a verdict.
    pub(crate) fn recorded(&self) -> usize {
        verdicts_of(&self.folder).len()
    }

    /// The verdicts as the verifier's usual JSON answer. A candidate with no verdict is kept:
    /// a check says that it was not checked, a merge keeps it, a cut sends it.
    pub(crate) fn read(&self) -> String {
        let mut verdicts = verdicts_of(&self.folder);
        let all: Vec<Value> = titles_of(&self.folder)
            .into_iter()
            .map(|(id, _)| {
                verdicts.remove(&id).unwrap_or_else(|| match self.ask {
                    Ask::Check => {
                        json!({"id": id, "decision": "pass", "why": "not checked: the verifier recorded no verdict"})
                    }
                    Ask::Merge => json!({"id": id, "decision": "keep"}),
                    Ask::Cut => json!({"id": id, "decision": "send"}),
                })
            })
            .collect();
        match self.ask {
            Ask::Cut => json!({ "cuts": all }),
            Ask::Check | Ask::Merge => json!({ "verdicts": all }),
        }
        .to_string()
    }
}

/// The candidates of a verifier seat: id and title, in order.
fn titles_of(folder: &Path) -> Vec<(u64, String)> {
    fs::read_to_string(folder.join(TITLES))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let (id, title) = line.split_once('\t')?;
            Some((id.parse().ok()?, title.to_owned()))
        })
        .collect()
}

/// The last verdict recorded for each candidate.
fn verdicts_of(folder: &Path) -> BTreeMap<u64, Value> {
    fs::read_to_string(folder.join(VERDICTS))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let verdict: Value = serde_json::from_str(line).ok()?;
            Some((verdict.get("id")?.as_u64()?, verdict))
        })
        .collect()
}

/// The verdict that the decision command `word` of `ask` records for candidate `id`.
/// `of` is the candidate that `--of` names.
fn verdict_of(
    ask: Ask,
    word: &str,
    id: u64,
    of: Option<u64>,
    flags: &BTreeMap<String, String>,
) -> Result<Value, String> {
    let flag = |name: &str| flags.get(name).filter(|text| !text.is_empty());
    match (ask, word) {
        (Ask::Merge, _) => {
            let (Some(of), Some(why)) = (of, flag("why")) else {
                return Err(
                    "name the candidate that stays and the shared root cause: --of N --why \"...\""
                        .to_owned(),
                );
            };
            Ok(
                json!({"id": id, "decision": "dismiss", "reason": format!("Duplicate of #{of}: {why}")}),
            )
        }
        (Ask::Cut, _) => {
            let Some(why) = flag("why") else {
                return Err("say why in one short sentence: --why \"...\"".to_owned());
            };
            Ok(json!({"id": id, "decision": word, "why": why}))
        }
        (Ask::Check, _) => {
            let why = match word {
                "filter" => flag("reason").or_else(|| flag("why")),
                _ => flag("why"),
            };
            let Some(why) = why else {
                return Err(match word {
                    "pass" => "say what you checked: --why \"...\"",
                    "filter" => "say why no person needs to see it: --reason \"...\"",
                    _ => "say what the person must decide: --why \"...\"",
                }
                .to_owned());
            };
            if word == "elevate" && flag("to").is_none() {
                return Err("say who must decide: --to \"...\"".to_owned());
            }
            Ok(json!({
                "id": id,
                "decision": word,
                "severity": flag("severity"),
                "why": why,
                "to": flag("to"),
            }))
        }
    }
}

/// Runs one command of a verifier seat.
fn run_check(folder: &Path, command: &[String]) -> Result<String, String> {
    let ask = Ask::of(folder);
    let titles = titles_of(folder);
    let open = || {
        let verdicts = verdicts_of(folder);
        titles
            .iter()
            .filter(|(id, _)| !verdicts.contains_key(id))
            .map(|(id, _)| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let number = |word: Option<&String>| {
        word.and_then(|word| word.trim_start_matches('#').parse::<u64>().ok())
            .filter(|id| titles.iter().any(|(known, _)| known == id))
            .ok_or_else(|| {
                "give the number of a candidate; run `candidates` for the list".to_owned()
            })
    };
    let flags = flags_of(command.get(2..).unwrap_or_default());
    let verdict = match (ask, command.first().map(String::as_str)) {
        (_, Some("context")) => {
            return read_context(folder, command.get(1).map(String::as_str));
        }
        (_, Some("candidates")) => {
            let verdicts = verdicts_of(folder);
            return Ok(titles.iter().fold(String::new(), |mut list, (id, title)| {
                let state = verdicts
                    .get(id)
                    .and_then(|verdict| verdict.get("decision")?.as_str())
                    .unwrap_or("open");
                let _ = writeln!(list, "{id} [{state}] {title}");
                list
            }));
        }
        (_, Some("candidate")) => {
            let id = number(command.get(1))?;
            return fs::read_to_string(folder.join(CANDIDATES).join(format!("{id}.md")))
                .map_err(|why| why.to_string());
        }
        (_, Some(word)) if ask.decides(word) => {
            let id = number(command.get(1))?;
            let of = number(flags.get("of")).ok().filter(|of| *of != id);
            verdict_of(ask, word, id, of, &flags)?
        }
        (Ask::Merge, Some("done")) => {
            return Ok(format!(
                "{} copy(ies) recorded. End your turn now with the one word `done`.",
                verdicts_of(folder).len()
            ));
        }
        (_, Some("done")) => {
            let left = open();
            return if left.is_empty() {
                Ok(format!(
                    "{} verdict(s) recorded. End your turn now with the one word `done`.",
                    titles.len()
                ))
            } else {
                Err(format!("no verdict yet for: {left}"))
            };
        }
        _ => return Ok(with_command(ask.help(), folder)),
    };
    add(&folder.join(VERDICTS), &verdict.to_string())?;
    let id = verdict
        .get("id")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let decision = command.first().map_or("", String::as_str);
    let left = open();
    Ok(match ask {
        Ask::Merge => format!("recorded {id}: {decision}."),
        _ if left.is_empty() => {
            format!("recorded {id}: {decision}. Every candidate has a verdict.")
        }
        _ => format!("recorded {id}: {decision}. Still open: {left}"),
    })
}

/// The seat of the brief: the brief, each open question and the route come through its command.
pub(crate) struct BriefSeat {
    folder: PathBuf,
}

/// Opens the seat of the brief. `None` when the host gives no seats, or when the seat cannot be
/// made; the brief then comes as JSON as usual.
pub(crate) fn open_brief() -> Option<BriefSeat> {
    let (seats, program) = HOST.get()?;
    let folder = seats.join("brief");
    make_empty(&folder)?;
    fs::write(folder.join(BRIEF), "").ok()?;
    place_command(&folder, program)?;
    Some(BriefSeat { folder })
}

impl BriefSeat {
    /// The words that tell the writer of the brief how to report.
    pub(crate) fn words(&self) -> String {
        with_command(prompt!("seat/brief.md"), &self.folder)
    }

    /// The brief as the usual JSON answer. `None` when no brief was written.
    pub(crate) fn read(&self) -> Option<String> {
        let summary = fs::read_to_string(self.folder.join(BRIEF)).ok()?;
        if summary.trim().is_empty() {
            return None;
        }
        let said: Vec<Value> = fs::read_to_string(self.folder.join(SAID))
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect();
        let questions: Vec<&Value> = said.iter().filter_map(|one| one.get("question")).collect();
        // A second `route` replaces the first.
        let route = said.iter().rev().find_map(|one| one.get("route"));
        Some(
            json!({"summary": summary, "open_questions": questions, "route_to_person": route})
                .to_string(),
        )
    }
}

/// Runs one command of the seat of the brief.
fn run_brief(
    folder: &Path,
    command: &[String],
    input: impl FnOnce() -> String,
) -> Result<String, String> {
    let rest = command.get(1..).unwrap_or_default();
    let brief = folder.join(BRIEF);
    match command.first().map(String::as_str) {
        Some("context") => read_context(folder, rest.first().map(String::as_str)),
        Some("brief") => {
            let text = input();
            if text.trim().is_empty() {
                return Err("give the brief as markdown on standard input".to_owned());
            }
            fs::write(&brief, text.trim()).map_err(|why| why.to_string())?;
            Ok("brief written; `brief` again replaces it".to_owned())
        }
        Some("question") if !rest.is_empty() => {
            add(
                &folder.join(SAID),
                &json!({ "question": rest.join(" ") }).to_string(),
            )?;
            Ok("noted".to_owned())
        }
        Some("route") => {
            let flags = flags_of(rest);
            let flag = |name: &str| flags.get(name).filter(|text| !text.is_empty());
            let (Some(to), Some(why)) = (flag("to"), flag("why")) else {
                return Err(
                    "name the person and the decision that they must make: --to \"...\" --why \"...\""
                        .to_owned(),
                );
            };
            add(
                &folder.join(SAID),
                &json!({"route": {"owner": to, "reason": why}}).to_string(),
            )?;
            Ok(format!("routed to {to}; `route` again replaces it"))
        }
        Some("done") => {
            if fs::read_to_string(&brief).is_ok_and(|text| !text.is_empty()) {
                Ok("End your turn now with the one word `done`.".to_owned())
            } else {
                Err(
                    "write the brief first: `brief`, with the markdown on standard input"
                        .to_owned(),
                )
            }
        }
        _ => Ok(with_command(prompt!("seat/brief-help.md"), folder)),
    }
}

/// The flags of a command: each `--name` with the words that follow it.
fn flags_of(words: &[String]) -> BTreeMap<String, String> {
    let mut flags: BTreeMap<String, String> = BTreeMap::new();
    let mut name = None;
    for word in words {
        if let Some(flag) = word.strip_prefix("--") {
            // `--name=text` and `--name text` say the same.
            let (flag, text) = flag.split_once('=').unwrap_or((flag, ""));
            flags.insert(flag.to_owned(), text.to_owned());
            name = Some(flag.to_owned());
        } else if let Some(text) = name.as_ref().and_then(|name| flags.get_mut(name)) {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(word);
        }
    }
    flags
}

#[cfg(unix)]
fn make_runnable(command: &Path) -> Option<()> {
    use std::os::unix::fs::PermissionsExt as _;
    fs::set_permissions(command, fs::Permissions::from_mode(0o755)).ok()
}

#[cfg(not(unix))]
const fn make_runnable(_command: &Path) -> Option<()> {
    None
}

impl Seat {
    /// The words that tell the lens how to report.
    pub(crate) fn words(&self) -> String {
        with_command(prompt!("seat/lens.md"), &self.folder)
    }

    /// Whether the lens said that it is done.
    pub(crate) fn is_done(&self) -> bool {
        self.folder.join(DONE).is_file()
    }

    /// What the lens filed. An `answer` that is the usual JSON adds what it holds.
    pub(crate) fn read(&self, answer: &str) -> StructuredAnalyzerResponse {
        let mut all = StructuredAnalyzerResponse::default();
        let filed = fs::read_to_string(self.folder.join(FILED)).unwrap_or_default();
        for entry in filed.lines() {
            if let Ok(one) = decode_entry(entry) {
                all.findings.extend(one.findings);
                all.ruled_out.extend(one.ruled_out);
                all.notes.extend(one.notes);
            }
        }
        if let Ok(said) = decode_analyzer_response(strip_json_code_fence(answer)) {
            let new = said
                .findings
                .into_iter()
                .filter(|finding| {
                    all.findings
                        .iter()
                        .all(|filed| filed.title != finding.title)
                })
                .collect::<Vec<_>>();
            all.findings.extend(new);
            all.ruled_out.extend(said.ruled_out);
            all.notes.extend(said.notes);
        }
        all
    }
}

fn with_command(words: &str, seat: &Path) -> String {
    words.replace("{triage}", &seat.join(COMMAND).display().to_string())
}

/// One filed entry as a response: a finding, `{"ruled_out": ...}` or `{"note": ...}`.
fn decode_entry(entry: &str) -> Result<StructuredAnalyzerResponse, String> {
    let value: Value =
        serde_json::from_str(entry).map_err(|why| format!("not a JSON object: {why}"))?;
    let whole = match value.get("ruled_out") {
        Some(ruled_out) if value.get("title").is_none() => {
            format!("{{\"findings\":[],\"ruled_out\":{ruled_out}}}")
        }
        _ => match value.get("note") {
            Some(note) if value.get("title").is_none() => {
                format!("{{\"findings\":[],\"notes\":[{note}]}}")
            }
            _ => format!("{{\"findings\":[{value}]}}"),
        },
    };
    decode_analyzer_response(&whole).map_err(|why| why.to_string())
}

/// Runs one command of the seat in `folder` and returns what to print.
///
/// `input` gives the standard input; it is read only by the command that needs it.
///
/// # Errors
/// Returns what to tell the caller when the command or its input is not valid.
pub fn run(
    folder: &Path,
    command: &[String],
    input: impl FnOnce() -> String,
) -> Result<String, String> {
    // `<command> --help` asks for the help; it records nothing.
    let help: &[String] = &[];
    let command = if command.iter().any(|word| word == "--help") {
        help
    } else {
        command
    };
    if folder.join(CANDIDATES).is_dir() {
        return run_check(folder, command);
    }
    if folder.join(BRIEF).is_file() {
        return run_brief(folder, command, input);
    }
    let filed = folder.join(FILED);
    let entries = || fs::read_to_string(&filed).unwrap_or_default();
    let count = |text: &str| {
        text.lines()
            .filter(|line| line.contains("\"title\""))
            .count()
    };
    let rest = command.get(1..).unwrap_or_default();
    match command.first().map(String::as_str) {
        Some("context") => read_context(folder, rest.first().map(String::as_str)),
        Some("finding") => {
            let text = input();
            let entry = strip_json_code_fence(text.trim());
            let checked = decode_entry(entry)?;
            let title = checked.findings.first().map_or("", |f| f.title.as_str());
            add(&filed, entry)?;
            Ok(format!("filed {}: {title}", count(&entries())))
        }
        Some("ruled-out") if !rest.is_empty() => {
            add(
                &filed,
                &serde_json::json!({ "ruled_out": rest.join(" ") }).to_string(),
            )?;
            Ok("noted".to_owned())
        }
        Some("note") if !rest.is_empty() => {
            add(
                &filed,
                &serde_json::json!({ "note": rest.join(" ") }).to_string(),
            )?;
            Ok("noted".to_owned())
        }
        Some("findings") => Ok(entries()
            .lines()
            .filter_map(|entry| decode_entry(entry).ok())
            .flat_map(|one| one.findings)
            .fold(String::new(), |mut list, finding| {
                let _ = writeln!(list, "- [{}] {}", finding.severity.as_str(), finding.title);
                list
            })),
        Some("done") => {
            fs::write(folder.join(DONE), "").map_err(|why| why.to_string())?;
            Ok(format!(
                "{} finding(s) filed. End your turn now.",
                count(&entries())
            ))
        }
        _ => Ok(with_command(prompt!("seat/help.md"), folder)),
    }
}

/// Adds `entry` to the file as one line.
fn add(filed: &Path, entry: &str) -> Result<(), String> {
    let value: Value = serde_json::from_str(entry).map_err(|why| why.to_string())?;
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(filed)
        .and_then(|mut file| writeln!(file, "{value}"))
        .map_err(|why| format!("'{}': {why}", filed.display()))
}

/// The list of the context files, or the text of the one whose name starts with `name`.
fn read_context(seat: &Path, name: Option<&str>) -> Result<String, String> {
    let folder = seat.parent().unwrap_or(seat).join(CONTEXT);
    let mut files: Vec<PathBuf> = fs::read_dir(&folder)
        .map_err(|why| format!("'{}': {why}", folder.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect();
    files.sort();
    let stem = |file: &Path| {
        file.file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    };
    if let Some(name) = name {
        let file = files
            .iter()
            .find(|file| stem(file).starts_with(name.trim_end_matches(".md")))
            .ok_or_else(|| format!("no context file '{name}'; run `context` for the list"))?;
        return fs::read_to_string(file).map_err(|why| why.to_string());
    }
    Ok(files.iter().fold(String::new(), |mut list, file| {
        let size = fs::metadata(file).map_or(0, |data| data.len().div_ceil(1024));
        let _ = writeln!(list, "{} ({size} KB): {}", stem(file), file.display());
        list
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seat_keeps_each_checked_finding_and_refuses_one_it_cannot_read()
    -> Result<(), Box<dyn std::error::Error>> {
        let folder = std::env::temp_dir().join(format!("triage-seat-{}", std::process::id()));
        fs::create_dir_all(&folder)?;
        let say = |command: &[&str], input: &str| {
            let command: Vec<String> = command.iter().map(|&word| word.to_owned()).collect();
            run(&folder, &command, || input.to_owned())
        };
        let finding = r#"{"rule":"lost-setting","title":"Covers read again on each focus",
            "summary":"The stale time is gone.","severity":"medium"}"#;

        let refused = say(
            &["finding"],
            r#"{"title":"No severity","rule":"r","summary":"s"}"#,
        );
        let filed = say(&["finding"], finding);
        let noted = say(
            &["ruled-out", "The", "import", "path", "still", "resolves."],
            "",
        );
        let done = say(&["done"], "");
        let seat = Seat {
            folder: folder.clone(),
        };
        let read = seat.read("done");
        let is_done = seat.is_done();
        fs::remove_dir_all(&folder)?;

        assert!(refused.is_err_and(|why| why.contains("severity")));
        assert_eq!(filed?, "filed 1: Covers read again on each focus");
        assert_eq!(noted?, "noted");
        assert!(done?.starts_with("1 finding(s) filed."));
        assert!(is_done);
        assert_eq!(read.findings.len(), 1);
        assert_eq!(
            read.ruled_out.first().map(|ruled| ruled.reason.as_str()),
            Some("The import path still resolves.")
        );
        Ok(())
    }

    #[test]
    fn the_merge_the_cut_and_the_brief_come_through_commands()
    -> Result<(), Box<dyn std::error::Error>> {
        let root = std::env::temp_dir().join(format!("triage-seats-{}", std::process::id()));
        let say = |folder: &Path, command: &[&str], input: &str| {
            let command: Vec<String> = command.iter().map(|&word| word.to_owned()).collect();
            run(folder, &command, || input.to_owned())
        };
        let list = |ask: Ask| -> Result<CheckSeat, Box<dyn std::error::Error>> {
            let folder = root.join(ask.name());
            fs::create_dir_all(folder.join(CANDIDATES))?;
            fs::write(folder.join(TITLES), "1\tFirst\n2\tSecond\n")?;
            fs::write(folder.join(ASK), ask.name())?;
            Ok(CheckSeat { folder, ask })
        };

        let merge = list(Ask::Merge)?;
        let own_copy = say(
            &merge.folder,
            &["copy", "2", "--of", "2", "--why", "same"],
            "",
        );
        say(
            &merge.folder,
            &["copy", "2", "--of", "1", "--why", "one", "cause"],
            "",
        )?;
        let cut = list(Ask::Cut)?;
        let early = say(&cut.folder, &["done"], "");
        say(
            &cut.folder,
            &["note", "2", "--why", "a choice that the author states"],
            "",
        )?;
        let brief = BriefSeat {
            folder: root.join("brief"),
        };
        fs::create_dir_all(&brief.folder)?;
        fs::write(brief.folder.join(BRIEF), "")?;
        let no_brief = say(&brief.folder, &["done"], "");
        say(&brief.folder, &["question", "--help"], "")?;
        say(&brief.folder, &["brief"], "Can ship: no finding remains.\n")?;
        say(
            &brief.folder,
            &["question", "Is", "the", "removal", "meant?"],
            "",
        )?;
        say(
            &brief.folder,
            &["route", "--to", "Ada", "--why", "Decide on the format."],
            "",
        )?;
        let (merged, cuts, written) = (merge.read(), cut.read(), brief.read());
        fs::remove_dir_all(&root)?;

        assert!(own_copy.is_err() && early.is_err() && no_brief.is_err());
        // Compared as values: the order of keys depends on the features of `serde_json`.
        let value = |text: &str| serde_json::from_str::<Value>(text);
        assert_eq!(
            value(&merged)?,
            json!({"verdicts": [
                {"id": 1, "decision": "keep"},
                {"id": 2, "decision": "dismiss", "reason": "Duplicate of #1: one cause"},
            ]})
        );
        assert_eq!(
            value(&cuts)?,
            json!({"cuts": [
                {"id": 1, "decision": "send"},
                {"id": 2, "decision": "note", "why": "a choice that the author states"},
            ]})
        );
        assert_eq!(
            value(&written.unwrap_or_default())?,
            json!({
                "summary": "Can ship: no finding remains.",
                "open_questions": ["Is the removal meant?"],
                "route_to_person": {"owner": "Ada", "reason": "Decide on the format."},
            })
        );
        Ok(())
    }
}
