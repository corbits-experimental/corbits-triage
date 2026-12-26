//! Where a model finds the gathered context: in its prompt, or in files that its prompt maps.
//!
//! By default each gathered section is pasted into the prompt in full. A host can name a folder
//! with [`write_to`]. Then each section goes to a file there, and the prompt holds the change
//! itself (the pull request text, the changed files, the diff) and a map: one line for each
//! file, with its path, its size and its parts. The model reads the files that it needs with its
//! shell. The prompt stays short, and a gathered section needs no size limit.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Ends the first line of each file, so that the next review in the same folder knows which
/// files are left from an earlier one.
const GATHERED: &str = " (gathered by Triage)";

/// Writes the gathered context to files in `folder`, for the rest of the process. The files that
/// an earlier review wrote there are removed.
///
/// # Errors
/// Returns a message if `folder` cannot be made or cleared, or if another folder is already in
/// use.
pub fn write_to(folder: &Path) -> Result<(), String> {
    fs::create_dir_all(folder)
        .and_then(|()| remove_gathered(folder))
        .map_err(|why| format!("'{}': {why}", folder.display()))?;
    let used = FOLDER.get_or_init(|| folder.to_path_buf());
    if used == folder {
        Ok(())
    } else {
        Err(format!(
            "context is already written to '{}'",
            used.display()
        ))
    }
}

fn remove_gathered(folder: &Path) -> io::Result<()> {
    for entry in fs::read_dir(folder)? {
        let path = entry?.path();
        let gathered = path.extension().is_some_and(|ext| ext == "md")
            && fs::read_to_string(&path).is_ok_and(|text| {
                text.lines()
                    .next()
                    .is_some_and(|line| line.ends_with(GATHERED))
            });
        if gathered {
            fs::remove_file(path)?;
        }
    }
    Ok(())
}

static BASE: OnceLock<PathBuf> = OnceLock::new();

/// Names the folder that holds the code before the change, ready to run.
///
/// The host made it and installed its packages. Each lens and the verifier is told where it is,
/// so a check that compares the base with the head starts at once, and no model spends its turns
/// on a second checkout.
pub fn base_checkout_at(folder: &Path) {
    BASE.get_or_init(|| folder.to_path_buf());
}

/// The line of the workspace map that names the base checkout, when the host made one.
pub(crate) fn base_checkout_line() -> String {
    BASE.get().map_or_else(String::new, |folder| {
        format!(
            "- Base checkout: the code before this change, with its packages installed, at `{}`. To compare, run the same command there and in the repository checkout.\n",
            folder.display()
        )
    })
}

/// The sections as they go into the prompt.
///
/// With a host folder, each section that is not the change itself becomes a file, and the
/// section `map_heading` lists those files. A file that cannot be written stays in the prompt.
pub(crate) fn place(sections: Vec<(String, String)>, map_heading: &str) -> Vec<(String, String)> {
    match FOLDER.get() {
        Some(folder) => place_in(folder, sections, map_heading),
        None => sections,
    }
}

fn place_in(
    folder: &Path,
    sections: Vec<(String, String)>,
    map_heading: &str,
) -> Vec<(String, String)> {
    let mut map = String::from(
        "The gather step wrote these files for this review. Each one holds facts about the \
         change that the diff does not show. Read each file that your work can use, in full or \
         with a search (`cat`, `rg`):\n",
    );
    let mut placed = Vec::with_capacity(sections.len());
    let mut files = 0_usize;
    for (heading, body) in sections {
        if body.trim().is_empty() {
            continue;
        }
        if heading == "Workspace Resource Map" {
            // The line that names the sections "below" is not true when they are in files.
            let lines: Vec<&str> = body
                .lines()
                .filter(|line| !line.starts_with("- Deterministic sections below:"))
                .collect();
            placed.push((heading, lines.join("\n")));
            continue;
        }
        let path = folder.join(format!("{}.md", file_name(&heading)));
        if is_the_change(&heading)
            || fs::write(&path, format!("# {heading}{GATHERED}\n\n{body}\n")).is_err()
        {
            placed.push((heading, body));
            continue;
        }
        files = files.saturating_add(1);
        let _ = write!(
            map,
            "- {heading}: `{}` ({} KB)",
            path.display(),
            body.len().div_ceil(1024)
        );
        let parts: Vec<&str> = body
            .lines()
            .filter_map(|line| line.strip_prefix("### "))
            .collect();
        if !parts.is_empty() {
            let _ = write!(map, ". Parts: {}", parts.join("; "));
        }
        map.push('\n');
    }
    if files > 0 {
        placed.push((map_heading.to_owned(), map));
    }
    placed
}

/// The sections that stay in the prompt: what the pull request says and changes.
fn is_the_change(heading: &str) -> bool {
    heading == "Changed Files"
        || heading.starts_with("Unified Diff")
        || heading.starts_with("Pull Request Text")
}

/// A file name from a heading: its letters and digits in lower case, with "-" between words.
fn file_name(heading: &str) -> String {
    let mut name = String::new();
    for letter in heading.chars() {
        if letter.is_ascii_alphanumeric() {
            name.push(letter.to_ascii_lowercase());
        } else if !name.ends_with('-') && !name.is_empty() {
            name.push('-');
        }
    }
    name.trim_end_matches('-').to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_a_host_folder_the_prompt_maps_the_context_and_keeps_the_change()
    -> Result<(), Box<dyn std::error::Error>> {
        let section = |heading: &str, body: &str| (heading.to_owned(), body.to_owned());
        let sections = vec![
            section("Changed Files", "- [modified] src/a.rs (+1/-1)\n"),
            section(
                "Unified Diff (main -> feat)",
                "diff --git a/src/a.rs b/src/a.rs\n",
            ),
            section(
                "Code Graph",
                "### Changed Symbols\n- a\n### 1-Hop Callers\n- b\n",
            ),
        ];
        let folder = std::env::temp_dir().join(format!("triage-context-{}", std::process::id()));
        fs::create_dir_all(&folder)?;
        let placed = place_in(&folder, sections, "Context Files");
        let file = fs::read_to_string(folder.join("code-graph.md"));
        fs::write(folder.join("mine.md"), "# Mine\n")?;
        remove_gathered(&folder)?;
        let left = [
            folder.join("mine.md").exists(),
            folder.join("code-graph.md").exists(),
        ];
        fs::remove_dir_all(&folder)?;

        let headings: Vec<&str> = placed.iter().map(|(heading, _)| heading.as_str()).collect();
        assert_eq!(
            headings,
            [
                "Changed Files",
                "Unified Diff (main -> feat)",
                "Context Files"
            ]
        );
        let map = placed.last().map_or("", |(_, body)| body.as_str());
        assert!(
            map.ends_with(&format!(
                "- Code Graph: `{}` (1 KB). Parts: Changed Symbols; 1-Hop Callers\n",
                folder.join("code-graph.md").display()
            )),
            "{map}"
        );
        assert_eq!(
            file?,
            "# Code Graph (gathered by Triage)\n\n### Changed Symbols\n- a\n### 1-Hop Callers\n- b\n\n"
        );
        assert_eq!(left, [true, false]);
        Ok(())
    }
}
