//! L1 library for code pull-request review plugins.
//!
//! Provides [`domain::CodePrDomain`], panic-free unified diff parsing in [`diff`],
//! bounded `git` subprocess and path-safe excerpt helpers in [`git`], and typed [`artifacts`].

pub mod artifacts;
pub mod diff;
pub mod domain;
pub mod git;

pub use domain::CodePrDomain;
