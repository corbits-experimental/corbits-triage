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
    expand_files(&mut args);
    if let Some(last) = args.iter_mut().rev().find(|arg| arg.as_str() != "--done")
        && last == "-"
    {
        *last = io::read_to_string(io::stdin())?;
    }
    let mut socket = UnixStream::connect(path)?;
    socket.write_all(&serde_json::to_vec(&args)?)?;
    socket.shutdown(std::net::Shutdown::Write)?;
    Ok(serde_json::from_reader(socket)?)
}

// Read in the calling shell's filesystem. The host never opens an agent-supplied path.
fn expand_files(mut args: &mut [String]) {
    use base64::Engine as _;
    while let [flag, rest @ ..] = args {
        // Leave an unreadable argument intact so the module records a rejected
        // filing, even if the caller ignores the exit code and runs triage done.
        if flag == "--evidence-file"
            && let Some(path) = rest.get_mut(1)
            && let file = std::path::Path::new(path)
            && file.is_file()
            && let Some(filename) = file.file_name().and_then(std::ffi::OsStr::to_str)
            && let Ok(bytes) = std::fs::read(file)
        {
            *path = serde_json::json!({"filename":filename,"base64":base64::engine::general_purpose::STANDARD.encode(bytes)}).to_string();
        }
        args = rest;
    }
}
