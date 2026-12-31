//! Agent CLI. The active module supplies the syntax and validates each command.
use std::io::{self, Write as _};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;

fn main() -> ExitCode {
    match submit() {
        Ok(Ok(receipt)) => {
            let _ = writeln!(io::stdout(), "{receipt}");
            ExitCode::SUCCESS
        }
        Ok(Err(reason)) => {
            let _ = writeln!(io::stderr(), "{reason}");
            ExitCode::FAILURE
        }
        Err(error) => {
            let _ = writeln!(
                io::stderr(),
                "Cannot contact Triage. Run inside the active agent shell. {error}"
            );
            ExitCode::FAILURE
        }
    }
}

fn submit() -> io::Result<Result<String, String>> {
    let Ok(mut args) = std::env::args_os()
        .skip(1)
        .map(std::ffi::OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
    else {
        return Ok(Err("Use UTF-8 text for triage arguments.".into()));
    };
    let Some(path) = std::env::var_os("TRIAGE_SOCKET") else {
        if args.is_empty()
            || matches!(
                args.first().map(String::as_str),
                Some("--help" | "-h" | "help")
            )
        {
            return Ok(Ok("triage COMMAND [ARGS] - Run triage --help inside a review for the active module's commands.".into()));
        }
        return Ok(Err(
            "No active review. Run triage inside the agent shell.".into()
        ));
    };
    if let Some(last) = args.last_mut()
        && last == "-"
    {
        *last = io::read_to_string(io::stdin())?;
    }
    let mut socket = UnixStream::connect(path)?;
    socket.write_all(&serde_json::to_vec(&args)?)?;
    socket.shutdown(std::net::Shutdown::Write)?;
    Ok(serde_json::from_reader(socket)?)
}
