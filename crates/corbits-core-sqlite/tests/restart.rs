use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use corbits_core::{Failure, Flow, LocalRuntime, SignalName, Workflow, tool};

type TestResult = Result<(), Box<dyn std::error::Error>>;
const CHOICE: SignalName<String> = SignalName::new("lens");
const DIR: &str = "TRIAGE_TEST_JOURNAL";

/// Record how often the gather step touches the checkout.
#[tool]
async fn gather(folder: String) -> Result<String, Failure> {
    let path = Path::new(&folder).join("calls");
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(b"gather\n"))
        .map_err(|error| Failure::new("io", error.to_string()))?;
    if Path::new(&folder).join("interrupt").exists() {
        std::future::pending::<()>().await;
    }
    Ok("source".repeat(8192))
}

async fn review(flow: Flow, folder: String) -> Result<String, Failure> {
    let evidence = flow.call(gather { folder }).await?;
    let lens = flow.signal(CHOICE).await?;
    Ok(format!("{lens}:{}", evidence.len()))
}

async fn worker(dir: &Path) -> TestResult {
    let path = dir.join("reviews.sqlite3");
    let stores = corbits_core_sqlite::open(&path, "review")?.spill_over(0);
    let workflow = Workflow::new("review", "1", review).tools([gather::tool()]);
    let runtime = LocalRuntime::builder()
        .name("review")
        .stores(stores)
        .director(workflow.clone())
        .build()?;
    let id = dir.join("id");
    if id.exists() {
        let run = runtime.open(&fs::read_to_string(&id)?).await?;
        if dir.join("verified").exists() {
            assert_eq!(run.output::<String>().await?, "bugs:49152");
            let events = run.events().await?;
            let signal = events
                .iter()
                .find(|event| event.kind() == "input.signal")
                .ok_or("missing signal")?;
            let fork = run.fork(signal.seq.saturating_sub(1)).await?;
            fork.signal(CHOICE, "risk").await?;
            assert_eq!(fork.output::<String>().await?, "risk:49152");
            assert_eq!(run.output::<String>().await?, "bugs:49152");
        } else {
            run.signal(CHOICE, "bugs").await?;
            assert_eq!(run.output::<String>().await?, "bugs:49152");
            fs::write(dir.join("verified"), "ok")?;
        }
    } else {
        let run = runtime
            .start(&workflow, dir.to_string_lossy().to_string())
            .await?;
        let report = run.settled().await?;
        assert!(report.waiting_on.is_some(), "{report:?}");
        fs::write(id, run.id().to_string())?;
    }
    runtime.shutdown().await;
    Ok(())
}

#[test]
fn resume_then_branch_in_separate_processes() -> TestResult {
    if let Some(dir) = std::env::var_os(DIR) {
        return tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(10), worker(Path::new(&dir))).await?
            });
    }
    let dir = std::env::temp_dir().join(format!("triage-resume-{}", std::process::id()));
    fs::create_dir(&dir)?;
    #[cfg(unix)]
    std::os::unix::fs::symlink(".", dir.join("linked"))?;
    for pass in 0..3 {
        #[cfg(unix)]
        let dir = dir.join("linked");
        let status = Command::new(std::env::current_exe()?)
            .args(["--exact", "resume_then_branch_in_separate_processes"])
            .env(DIR, &dir)
            .status()?;
        assert!(status.success(), "pass {pass}");
        assert_eq!(fs::read(dir.join("calls"))?, b"gather\n");
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn interrupted_tool_is_reported_without_reexecution() -> TestResult {
    if let Some(folder) = std::env::var_os(DIR) {
        let dir = Path::new(&folder);
        return tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()?
            .block_on(async {
                let stores = corbits_core_sqlite::open(&dir.join("reviews.sqlite3"), "review")?
                    .spill_over(0);
                let workflow = Workflow::new("review", "1", review).tools([gather::tool()]);
                let runtime = LocalRuntime::builder()
                    .name("review")
                    .stores(stores)
                    .director(workflow.clone())
                    .build()?;
                let id = dir.join("id");
                if id.exists() {
                    let run = runtime.open(&fs::read_to_string(id)?).await?;
                    let report =
                        tokio::time::timeout(Duration::from_secs(8), run.ended()).await??;
                    assert_eq!(
                        report.error.as_ref().and_then(Failure::code),
                        Some("interrupted"),
                        "{report:?}"
                    );
                    runtime.shutdown().await;
                    Ok(())
                } else {
                    let run = runtime
                        .start(&workflow, dir.to_string_lossy().to_string())
                        .await?;
                    fs::write(id, run.id().to_string())?;
                    tokio::time::sleep(Duration::from_secs(15)).await;
                    Err("parent never stopped worker".into())
                }
            });
    }
    let dir = std::env::temp_dir().join(format!("triage-interrupt-{}", std::process::id()));
    fs::create_dir(&dir)?;
    fs::write(dir.join("interrupt"), "")?;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args([
            "--exact",
            "interrupted_tool_is_reported_without_reexecution",
        ])
        .env(DIR, &dir);
    let mut worker = command.spawn()?;
    let start = std::time::Instant::now();
    while !dir.join("id").exists() || !fs::metadata(dir.join("calls")).is_ok_and(|m| m.len() > 0) {
        if start.elapsed() > Duration::from_secs(10) || worker.try_wait()?.is_some() {
            return Err("worker did not start the tool".into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    worker.kill()?;
    worker.wait()?;
    assert!(command.status()?.success());
    assert_eq!(fs::read(dir.join("calls"))?, b"gather\n");
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
async fn core_store_contract_with_shared_local_handles() -> TestResult {
    let path = std::env::temp_dir().join(format!("triage-contract-{}", std::process::id()));
    corbits_core::testing::check_stores(|| async {
        #[expect(
            clippy::expect_used,
            reason = "Core's conformance callback returns Stores directly"
        )]
        corbits_core_sqlite::open(&path, "review").expect("open a separate SQLite connection")
    })
    .await;
    fs::remove_file(format!("{}-open", path.display()))?;
    fs::remove_file(path)?;
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
async fn a_second_handle_cannot_expose_a_live_lease_to_recovery() -> TestResult {
    use corbits_core::{Id, event::Name, ports::AcquireRequest};
    let run = Id::new("active")?;
    if let Some(dir) = std::env::var_os(DIR) {
        let db = corbits_core_sqlite::open(&Path::new(&dir).join("shared.db"), "review")?;
        assert!(db.lease.holder(&run).await?.is_some());
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("core-owner-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let path = dir.join("shared.db");
    let db = corbits_core_sqlite::open(&path, "review")?;
    db.lease
        .acquire(AcquireRequest::new(
            run,
            Name::new("review")?,
            std::num::NonZeroU64::new(60000).ok_or("ttl")?,
        ))
        .await?;
    drop(corbits_core_sqlite::open(&path, "review")?);
    assert!(
        Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "a_second_handle_cannot_expose_a_live_lease_to_recovery"
            ])
            .env(DIR, &dir)
            .status()?
            .success()
    );
    drop(db);
    fs::remove_dir_all(dir)?;
    Ok(())
}
