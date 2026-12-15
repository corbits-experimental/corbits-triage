//! Binary entrypoint for `triage-cli`.

use std::process::ExitCode;

fn main() -> ExitCode {
    triage_cli::run_from_env()
}
