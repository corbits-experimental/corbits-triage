use corbits_core::{
    blobs::store::BlobPart,
    event::{Id, Name, NewInput},
    ports::{AcquireRequest, AppendRequest, PullRequest, ReadRequest},
};
use serde_json::json;
use std::{num::NonZeroU64, process::Command};

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires Bun and CORE_ROOT pointing to the pinned Core checkout with its TS dependencies installed"]
async fn rust_and_typescript_share_all_four_stores() -> Result<(), Box<dyn std::error::Error>> {
    let sdk = std::env::var("CORE_ROOT")?;
    let dir = std::env::temp_dir().join(format!("core-interop-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let file = dir.join("shared.sqlite3");
    let db = corbits_core_sqlite::open(&file, "rust")?;
    let run = Id::new("rust")?;
    db.lease
        .acquire(AcquireRequest::new(
            run.clone(),
            Name::new("rust")?,
            NonZeroU64::new(60000).ok_or("ttl")?,
        ))
        .await?;
    let start = serde_json::from_value(json!({
        "v":1,"runId":run,"id":"e1","at":"2026-01-01T00:00:00.000Z",
        "actor":{"executorId":"rust","lease":1},"kind":"run.started",
        "data":{"directorRef":"demo/example","trigger":{"type":"manual","payload":"rust"}}
    }))?;
    assert_eq!(
        db.log
            .append(AppendRequest::new(run.clone(), 1, 0, vec![start]))
            .await?
            .into_result(),
        Ok(1)
    );
    let message = NewInput::new(
        json!({"kind":"input.message","data":{"inputId":"rust","message":{"content":"rust"}}}),
    )?;
    assert!(db.inbox.push(&run, message, None).await?.is_ok());
    let name = db
        .blobs
        .as_ref()
        .ok_or("missing blobs")?
        .put(&run, None, b"rust")
        .await?
        .blob;
    drop(db);
    let child = Command::new("bun")
        .arg("tests/interop.ts")
        .arg(sdk)
        .arg(&file)
        .arg(name)
        .output()?;
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    let db = corbits_core_sqlite::open(&file, "rust")?;
    let run = Id::new("typescript")?;
    assert_eq!(
        db.lease
            .holder(&run)
            .await?
            .ok_or("no lease")?
            .executor_id
            .as_str(),
        "typescript"
    );
    let events = db.log.read(ReadRequest::new(run.clone())).await?;
    assert_eq!(
        serde_json::to_value(events.first().ok_or("no start")?)?.pointer("/data/trigger/payload"),
        Some(&json!("typescript"))
    );
    let inputs = db
        .inbox
        .pull(PullRequest::new(run.clone(), NonZeroU64::MIN))
        .await?;
    assert_eq!(
        inputs.first().ok_or("no input")?.input_id().as_str(),
        "typescript"
    );
    let blob = String::from_utf8(child.stdout)?;
    let body = db
        .blobs
        .as_ref()
        .ok_or("missing blobs")?
        .get(&run, &blob, BlobPart::Content)
        .await?
        .ok_or("missing body")?;
    assert_eq!(body.bytes, b"typescript");
    drop(db);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
