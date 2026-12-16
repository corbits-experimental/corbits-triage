//! L1 library for code pull-request review plugins.
//!
//! Provides [`domain::CodePrDomain`], panic-free unified diff parsing in [`diff`],
//! bounded `git` subprocess and path-safe excerpt helpers (with the `native` feature),
//! and typed [`artifacts`].

pub mod artifacts;
pub mod diff;
pub mod domain;
#[cfg(feature = "native")]
pub mod git;

pub use domain::{CodePrDomain, PrSignalKind};
#[cfg(feature = "native")]
pub use git::{extract_line_window, git_resolve_diff_base};
