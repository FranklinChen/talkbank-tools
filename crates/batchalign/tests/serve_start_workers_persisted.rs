//! Subprocess regression test: `serve start --workers N` must propagate
//! into the per-job worker count recorded for submitted batches.
//!
//! Scenario:
//!
//! ```text
//! batchalign3 serve stop
//! batchalign3 serve start --workers 4
//! batchalign3 transcribe <multi-file batch> ...
//! ```
//!
//! On hosts where `gpu.is_functional_for_batchalign()` returns false
//! (Apple Silicon with MPS excluded, hosts without CUDA, hosts that
//! set `--force-cpu` explicitly), the recommended
//! `gpu_thread_pool_size` collapses to 1. Without this regression
//! guard the planner clamps every GPU-tagged command (transcribe,
//! align, benchmark) to a single worker per job, silently shadowing
//! the operator's explicit `--workers N`.
//!
//! See [`compute_workers_force_cpu_treats_gpu_commands_as_cpu_bound`]
//! in `runner::util` for the same invariant pinned at the planner
//! level.
//!
//! Run: `cargo test -p batchalign --test cli_integration_suite serve_start_workers_persisted::`
//! (fails, never skips, without the Python development environment).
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

use crate::cli_common;
use crate::live_deadline::CliRunBudget;

use batchalign::api::{FilePayload, JobInfo, JobSubmission, NumSpeakers, ReleasedCommand};
use batchalign::api::{LanguageCode3, LanguageSpec};
use batchalign::options::{AsrEngineName, CommandOptions, CommonOptions, TranscribeOptions};

use cli_common::{CliHarness, poll_job_done};

/// The detached server must receive the operator's worker override. Completed
/// jobs respect that ceiling, with CPU and memory admission allowed to grant less.
/// Inspect the actual child's arguments so a constrained CI host still detects a
/// missing forwarded override even when both runs would grant a single worker.
/// Guards: `serve start --workers 4` forwards the flag to the detached daemon it spawns, and a job that daemon runs uses at most four workers.
/// Kind: journey
/// Not a type: The flag crosses a process boundary as command-line text to a child the CLI spawns and detaches; only the running child's own arguments show it arrived.
/// State: A detached daemon started from the built binary with test-echo workers, its own state directory, server configuration and memory ledger, because the defect lived in how one process starts another.
/// Concurrency: The daemon binds port 0 and keeps its own state and ledger, so it shares nothing with other test servers; it is stopped before the assertions so a failure leaks no process.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_start_workers_propagates_to_submitted_job_num_workers() {
    let python = crate::prerequisite::PythonWorker::require().interpreter();

    let daemon = DaemonSession(CliHarness::new());
    let harness = &daemon.0;

    // This test exercises flag forwarding with echo workers, not production
    // headroom sizing. A positive explicit floor survives YAML deserialization
    // (zero means automatic) and keeps a small CI host from queuing for RAM
    // reserved for unrelated live-model tests.
    harness
        .write_server_config("host: 127.0.0.1\nport: 0\nauto_daemon: false\nmemory_gate_mb: 1\n");

    // Explicit background-mode `serve start --workers 4`. NOT
    // `transcribe`, which would go through the separate
    // `ensure_daemon_locked` auto-start path and miss this seam.
    let start_output = harness
        .cmd()
        // This daemon owns its test workload, so synthetic reservations from
        // other servers in this test binary must not occupy its ledger.
        .env(
            batchalign::host_memory::HOST_MEMORY_LEDGER_ENV,
            harness.state_dir().join("host-memory.json"),
        )
        .args([
            "serve",
            "start",
            "--test-echo",
            "--python",
            &python,
            "--port",
            "0",
            "--workers",
            "4",
            "--config",
            harness.server_config_path().to_str().unwrap(),
        ])
        .timeout(CliRunBudget::DaemonStart.as_duration())
        .output()
        .expect("start daemon");

    assert!(
        start_output.status.success(),
        "serve start failed: {}",
        String::from_utf8_lossy(&start_output.stderr),
    );
    let handshake = batchalign::server_handshake::ServerHandshake::read(
        harness.state_dir(),
        batchalign::server_handshake::HandshakeSlot::Main,
    )
    .expect("read handshake")
    .expect("started daemon publishes handshake");
    let port = handshake.bound_port().expect("daemon bound its port").get();
    let pid = sysinfo::Pid::from_u32(handshake.pid());
    let mut processes = sysinfo::System::new().expect("the test host reports processes");
    processes.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::Some(&[pid]),
        true,
        sysinfo::ProcessRefreshKind::nothing().with_cmd(sysinfo::UpdateKind::Always),
    );
    let child_args = processes.process(pid).map(|process| process.cmd().to_vec());
    let base_url = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::new();

    // Poll for daemon health (test-echo warm-up can take several seconds
    // on first launch).
    let ready = wait_for_health(&client, &base_url, 30).await;
    if !ready {
        panic!("daemon never became healthy on port {port}");
    }

    // Submit a 6-file batch (paths_mode=false, embedded content) so the
    // job planner has 6 work units to distribute across the daemon's
    // workers.
    let submission = JobSubmission {
        command: ReleasedCommand::Transcribe,
        lang: LanguageSpec::Resolved(LanguageCode3::eng()),
        num_speakers: NumSpeakers(1),
        files: (1..=6)
            .map(|i| FilePayload {
                filename: format!("f{i}.cha").into(),
                content: "@UTF8\n@Begin\n*CHI:\thello .\n@End\n".into(),
            })
            .collect(),
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        // test-echo workers bypass real ASR; engine name is required by the
        // submission schema but not actually invoked.
        options: CommandOptions::Transcribe(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: AsrEngineName::RevAi,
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
    };

    let resp = client
        .post(format!("{base_url}/jobs"))
        .json(&submission)
        .send()
        .await
        .expect("POST /jobs");
    assert!(
        resp.status().is_success(),
        "job submission failed: {}",
        resp.status()
    );
    let info: JobInfo = resp.json().await.expect("parse JobInfo");

    let final_info = poll_job_done(&client, &base_url, &info.job_id).await;

    // Cleanup: stop daemon before assertion so a failure doesn't leak a
    // background process across test runs.
    drop(daemon);

    let child_args = child_args.expect("inspect the running daemon's arguments");
    assert!(
        child_args
            .windows(2)
            .any(|pair| pair[0] == "--workers" && pair[1] == "4"),
        "detached daemon lost --workers 4: {child_args:?}",
    );
    assert!(
        matches!(final_info.num_workers, Some(1..=4)),
        "job must respect --workers 4 and host admission: {final_info:?}",
    );
    assert_eq!(final_info.status, batchalign::api::JobStatus::Completed);
}

async fn wait_for_health(client: &reqwest::Client, base_url: &str, timeout_s: u64) -> bool {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_s);
    while std::time::Instant::now() < deadline {
        if let Ok(resp) = client.get(format!("{base_url}/health")).send().await
            && resp.status().is_success()
        {
            return true;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    false
}

/// Own daemon teardown even when a poll or assertion unwinds the test.
struct DaemonSession(CliHarness);

impl Drop for DaemonSession {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "daemon log: {:?}",
                std::fs::read_to_string(self.0.server_log_path())
            );
        }
        let _ = self
            .0
            .cmd()
            .args(["serve", "stop"])
            .timeout(CliRunBudget::ServeStop.as_duration())
            .output();
    }
}
