//! The words that a model reads.
//!
//! Each prompt is a file in `prompts/`, built into the binary. A host can name a folder with
//! [`read_from`]; a file there with the path of a built-in prompt (`system.md`,
//! `lenses/logic.md`, `verifier/skeptic.md`) is read in its place, so words can be tried
//! without a build.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

static FOLDER: OnceLock<PathBuf> = OnceLock::new();
static READ: Mutex<BTreeMap<&'static str, &'static str>> = Mutex::new(BTreeMap::new());

/// Reads prompts from `folder` where it holds them, for the rest of the process.
///
/// # Errors
/// Returns a message if `folder` is not a folder, or if another folder is already in use.
pub fn read_from(folder: &Path) -> Result<(), String> {
    if !folder.is_dir() {
        return Err(format!("'{}' is not a folder", folder.display()));
    }
    let used = FOLDER.get_or_init(|| folder.to_path_buf());
    if used == folder {
        Ok(())
    } else {
        Err(format!(
            "prompts are already read from '{}'",
            used.display()
        ))
    }
}

/// The text of the prompt at `path`: the host's file if it has one, else the built-in text.
pub(crate) fn text(path: &'static str, built_in: &'static str) -> &'static str {
    let Some(folder) = FOLDER.get() else {
        return built_in.trim_ascii_end();
    };
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    read.entry(path).or_insert_with(|| {
        // A prompt lives as long as the process, like the built-in ones.
        std::fs::read_to_string(folder.join(path))
            .map_or(built_in, |text| text.leak())
            .trim_ascii_end()
    })
}

/// Puts each `{name}` value into the text of a prompt file.
pub(crate) fn fill(template: &str, values: &[(&str, &str)]) -> String {
    values
        .iter()
        .fold(template.to_owned(), |text, (name, value)| {
            text.replace(&format!("{{{name}}}"), value)
        })
}
