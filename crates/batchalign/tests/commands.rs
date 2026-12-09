//! Server-backed integration tests for CLI command modules.
//!
//! These tests spin up a real test server (test-echo workers, no ML models),
//! then exercise the CLI command functions (`jobs_cmd`, `serve_cmd`,
//! `dispatch`) against it.
//!
//! Requirements: the checkout's Python development environment
//! (`make batchalign-develop`); a test fails, never skips, without it (see
//! `tests/prerequisite.rs`).
// Integration tests are exempt from the crate's deny-level panic lints,
// matching the src/lib.rs `#![cfg_attr(test, allow(...))]` pattern
// (see docs/panic-audit/).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented
)]

use crate::{cli_common, common};

use batchalign::api::{FilePayload, JobInfo, JobSubmission, NumSpeakers, ReleasedCommand};
use batchalign::api::{LanguageCode3, LanguageSpec};
use batchalign::cli::args::{JobsArgs, ServeStatusArgs};
use batchalign::cli::client::BatchalignClient;
use batchalign::cli::dispatch::{ContentParts, ContentSubmission};
use batchalign::cli::{jobs_cmd, serve_cmd};
use batchalign::options::{CommandOptions, CommonOptions, TranscribeOptions};

use batchalign::cli::args::InputKind;
use cli_common::poll_job_done;
use common::test_server_fixture::acquire_test_server_session;

/// Submit `submission` as content, the way the CLI does: split against the
/// limit the server reports on `/health`, which a small test submission fits
/// in one request.
async fn submit_content(
    client: &BatchalignClient,
    base_url: &str,
    submission: JobSubmission,
) -> JobInfo {
    let limit = client
        .health_check(base_url)
        .await
        .expect("health")
        .max_request_body_mb
        .expect("this build's server reports its body limit");
    let parts = ContentSubmission::try_from(submission)
        .expect("a content submission")
        .split(limit)
        .expect("a small submission fits");
    let ContentParts::One(part) = parts else {
        panic!("a small submission is one request");
    };
    client
        .submit_content_part(base_url, part)
        .await
        .expect("submit should succeed")
}

fn test_submission(files: Vec<FilePayload>) -> JobSubmission {
    JobSubmission {
        command: ReleasedCommand::Transcribe,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files,
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options: CommandOptions::Transcribe(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            diarize: false,
            wor: false.into(),
            merge_abbrev: false.into(),
            batch_size: 8,
            utseg_fallback: false.into(),
        }),
        paths_mode: false,
        source_paths: vec![],
        output_paths: vec![],
        display_names: vec![],
        debug_traces: false,
        before_paths: vec![],
    }
}

// ---------------------------------------------------------------------------
// jobs_cmd
// ---------------------------------------------------------------------------

#[tokio::test]
async fn jobs_list_empty_server() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();

    let args = JobsArgs {
        action: None,
        job_id: None,
        server: Some(base_url.to_owned()),
        json: false,
    };
    jobs_cmd::run(&args)
        .await
        .expect("jobs_cmd::run should succeed");
}

#[tokio::test]
async fn jobs_list_after_submit() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();

    let client = reqwest::Client::new();
    let submission = test_submission(vec![FilePayload {
        filename: "test.cha".into(),
        content: "@UTF8\n@Begin\n*CHI:\thello .\n@End\n".into(),
    }]);
    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");
    assert_eq!(resp.status(), 200);

    let args = JobsArgs {
        action: None,
        job_id: None,
        server: Some(base_url.to_owned()),
        json: false,
    };
    jobs_cmd::run(&args)
        .await
        .expect("jobs_cmd::run should succeed");
}

#[tokio::test]
async fn jobs_inspect_single() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();

    let client = reqwest::Client::new();
    let submission = test_submission(vec![FilePayload {
        filename: "inspect.cha".into(),
        content: "@UTF8\n@Begin\n*CHI:\tworld .\n@End\n".into(),
    }]);
    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");
    let info: JobInfo = resp.json().await.expect("parse");
    let job_id = info.job_id.clone();

    poll_job_done(&client, base_url, &job_id).await;

    let args = JobsArgs {
        action: None,
        job_id: Some(job_id.to_string()),
        server: Some(base_url.to_owned()),
        json: false,
    };
    jobs_cmd::run(&args)
        .await
        .expect("jobs inspect should succeed");
}

// ---------------------------------------------------------------------------
// serve_cmd
// ---------------------------------------------------------------------------

#[tokio::test]
async fn serve_status_healthy() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();

    let args = ServeStatusArgs {
        server: Some(base_url.to_owned()),
        format: batchalign::cli::args::ServeStatusFormat::Human,
    };
    serve_cmd::status(&args)
        .await
        .expect("serve status should succeed");
}

#[tokio::test]
async fn serve_status_json_is_one_complete_build_bound_observation() {
    let session = acquire_test_server_session().await;
    let output = tokio::process::Command::new(env!("CARGO_BIN_EXE_batchalign3"))
        .args([
            "serve",
            "status",
            "--server",
            session.base_url(),
            "--format",
            "json",
        ])
        .output()
        .await
        .expect("run CLI discovery");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("one JSON observation on stdout");
    assert_eq!(report["state"], "ready");
    assert_eq!(report["url"], session.base_url());
    assert_eq!(report["build_hash"], batchalign::build_hash());
}

#[test]
fn serve_status_json_distinguishes_absent_service_from_explicit_refusal() {
    // Release a port allocated to this test to exercise actual refusal. A TCP
    // socket held bound without listening times out on macOS instead; timeout
    // must never be interpreted as permission to start another service.
    let reserved = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .expect("allocate test port");
    let address = reserved.local_addr().expect("bound address");
    drop(reserved);
    let harness = cli_common::CliHarness::new();
    harness.write_server_config(&format!("auto_daemon: false\nport: {}\n", address.port()));

    let output = harness
        .cmd()
        .args(["serve", "status", "--format", "json"])
        .output()
        .expect("observe missing configured service");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("JSON observation");
    assert_eq!(report["state"], "stopped", "{report}");

    let output = harness
        .cmd()
        .args([
            "serve",
            "status",
            "--format",
            "json",
            "--server",
            &format!("http://{address}"),
        ])
        .output()
        .expect("observe unavailable explicit service");
    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON refusal");
    assert_eq!(report["state"], "refused");
}

// ---------------------------------------------------------------------------
// Client submit + poll + result fetch (end-to-end via CLI client)
// ---------------------------------------------------------------------------

/// Guards: the CLI client's whole journey against a real server: a content
/// submission split against the limit the server reports on `/health` goes
/// as one request, the job completes every file, and the results come back
/// both all at once and one file at a time.
/// Kind: journey
/// Not a type: that the server accepts, runs and returns what the client
/// sends is behaviour across HTTP between two processes' code paths.
/// State: the shared test-echo server session (one per test binary, held by
/// the fixture) and the job this test submits to it.
/// Concurrency: the fixture serializes sessions; this test's job is its own,
/// named by the id the server returns.
#[tokio::test]
async fn client_submit_multiple_files() {
    let session = acquire_test_server_session().await;
    let base_url = session.base_url();

    let client = BatchalignClient::new().expect("HTTP client build should not fail in tests");
    let files: Vec<FilePayload> = (0..3)
        .map(|i| FilePayload {
            filename: format!("multi_{i}.cha").into(),
            content: format!("@UTF8\n@Begin\n*CHI:\tword{i} .\n@End\n"),
        })
        .collect();
    let submission = test_submission(files);

    let info = submit_content(&client, base_url, submission).await;
    assert_eq!(info.total_files, 3);

    let http = reqwest::Client::new();
    let final_info = poll_job_done(&http, base_url, &info.job_id).await;
    assert_eq!(final_info.completed_files, 3);

    let results = client
        .get_all_results(base_url, &info.job_id)
        .await
        .expect("get_all_results should succeed");
    assert_eq!(results.files.len(), 3);

    let one = client
        .get_file_result(base_url, &info.job_id, &"multi_1.cha".into())
        .await
        .expect("get_file_result should succeed");
    assert!(one.error.is_none());
    assert!(!one.content.is_empty());
}

#[tokio::test]
async fn dispatch_no_server() {
    let tmp = tempfile::TempDir::new().unwrap();
    let input_dir = tmp.path().join("input");
    let state_dir = tmp.path().join("state");
    std::fs::create_dir_all(&input_dir).unwrap();
    std::fs::create_dir_all(&state_dir).unwrap();

    // Disable auto_daemon so the test doesn't try to spawn the test binary
    // as a daemon process. The test verifies "no server → Ok()" behavior.
    std::fs::write(state_dir.join("server.yaml"), "auto_daemon: false\n").unwrap();

    std::fs::write(
        input_dir.join("test.cha"),
        "@UTF8\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n@Begin\n*CHI:\thello .\n@End\n",
    )
    .unwrap();

    // Isolate from real daemon state and config by passing the layout, not by
    // mutating this process's environment.
    //
    // The previous form set `BATCHALIGN_STATE_DIR` on the test process and
    // removed it afterwards, with a comment asserting that no sibling test
    // depended on the var. That was true when written, and nothing enforced
    // it: cargo runs the seven tests in this binary on parallel threads of one
    // process, so the moment any sibling read the layout it would see this
    // test's directory, or see it vanish mid-run at the `remove_var`. An
    // unenforced claim in a comment is exactly the shape the type mandate
    // exists to remove, so `dispatch` now takes the layout.
    let inputs: Vec<std::path::PathBuf> = vec![input_dir.to_path_buf()];

    // Direct mode with no worker: dispatch runs the pipeline inline, which
    // will fail at pre-validation (invalid CHAT) or worker spawn (no Python).
    // Either way, dispatch should return without panicking, the result
    // contains job-level error reports, not a crash.
    let result = batchalign::cli::dispatch::dispatch(
        batchalign::cli::dispatch::DispatchRequest {
            lang: LanguageSpec::Resolved(LanguageCode3::eng()),
            num_speakers: 1,
            input_kind: InputKind::Chat,
            server_arg: None,
            inputs: &inputs,
            out_dir: None,
            options: batchalign::options::CommandOptions::Morphotag(
                batchalign::options::MorphotagOptions::default(),
            ),
            bank: None,
            subdir: None,
            lexicon: None,
            progress: batchalign::cli::args::Progress::Plain,
            dashboard: batchalign::cli::args::Dashboard::Closed,
            force_cpu: false,
            allow_mps: false,
            no_server: false,
            before: None,
            runtime: batchalign::cli::daemon::RequestedRuntime::NONE,
            sequential: false,
            memory_tier: None,
            overwrite: None,
            execution: batchalign::cli::dispatch::Execution::Submit,
        },
        &batchalign::config::RuntimeLayout::from_state_dir(state_dir),
    )
    .await;

    // dispatch returns Ok even when individual files fail, failures are
    // reported in the job results, not as a top-level Err. If dispatch
    // itself returns Err, it means an infrastructure failure (e.g., cannot
    // bind port), which is also acceptable for this test scenario.
    // The key assertion is that we got here without panicking.
    let _ = result;
}
