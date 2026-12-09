//! CLI journeys that load real model weights: Stanza for morphotag, Whisper
//! for transcription, Whisper forced alignment for align.
//!
//! These lived in `cli.rs` inside `cli_integration_suite`, which CI runs in
//! its worker job. That job has test-echo workers, no cached weights and a
//! 16 GB runner. On 2026-12-09 these tests downloaded multi-GB models there
//! and one aligns with Whisper FA at about 13 GB peak; the runner died
//! mid-suite. A cold-cache run on a development machine
//! (`scripts/no-model-downloads.sh`) failed exactly these four and no
//! other test in that suite.
//!
//! They are their own target, `live_models`, which the test-target registry
//! records as run by the local pre-push gate and by no CI job. Each is
//! `#[ignore]`d with that reason, so a `--workspace` run (CI's coverage job)
//! lists them as ignored rather than running them, and the gate runs them
//! with `--ignored`, one at a time: two Whisper FA servers at once would
//! need about 26 GB.

use crate::cli_common::{CliHarness, start_live_server, transcode_audio_to_mp4};
use crate::live_deadline::CliRunBudget;
use batchalign::media::tools::MediaTool;

/// The port the auto-spawned daemon published for itself.
///
/// Used by the auto-daemon tests, which never run `serve start` and so cannot
/// take the port from `start_daemon_on_ephemeral_port` in cli.rs. Both slots are
/// checked because `transcribe` may be routed to either the main daemon or the
/// transcribe sidecar.
///
/// This replaces `reserve_ephemeral_port`, which bound a port only to learn its
/// number, released it, and hoped the daemon won the ensuing race. It lost that
/// race twice in one session under full-suite load. Nothing reserves a port
/// now: the daemon binds whatever the OS gives it and reports what it got.
fn published_daemon_port(harness: &CliHarness) -> u16 {
    use batchalign::server_handshake::{HandshakeSlot, ServerHandshake};
    for slot in [HandshakeSlot::Main, HandshakeSlot::Sidecar] {
        if let Ok(Some(handshake)) = ServerHandshake::read(harness.state_dir(), slot)
            && let Some(port) = handshake.bound_port()
        {
            return port.get();
        }
    }
    panic!("the auto-spawned daemon published no port in either slot");
}

/// Last few KB of a log file, for a failure message.
///
/// Returns why it could not be read rather than an empty string: "the log was
/// absent" and "the log was empty" are different diagnoses, and a silent empty
/// string would let a reader assume the second when it was the first.
fn read_log_tail(path: &std::path::Path) -> String {
    const TAIL_BYTES: usize = 4096;
    match std::fs::read_to_string(path) {
        Ok(text) if text.is_empty() => "(log exists but is empty)".to_string(),
        Ok(text) => {
            let start = text.len().saturating_sub(TAIL_BYTES);
            text[start..].to_string()
        }
        Err(error) => format!("(could not read log: {error})"),
    }
}

/// Start a live server and run `batchalign3 morphotag` as a CLI subprocess
/// against it, verifying end-to-end that the binary can talk to a real server,
/// process files, and produce output with %mor and %gra tiers.
///
/// Guards: the released binary's `morphotag --server` journey against a live
///   server with real Stanza writes a transcript carrying %mor and %gra.
/// Kind: journey
/// Not a type: the tiers come from a real Stanza model in a worker process
///   behind HTTP; the route, the worker and the model output are effects no
///   type in the CLI can stand for.
/// State: a live server owning temporary jobs, state and database folders,
///   one authored transcript, and Stanza's English models from this machine's
///   own cache.
/// Concurrency: the server listens on an OS-chosen loopback port and is shut
///   down before the assertions; the CLI runs on a blocking task.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "loads real model weights; run by `make batchalign-test-live-models` (local gate)"]
async fn cli_morphotag_real_server() {
    use batchalign::worker::InferTask;

    let python_path = crate::prerequisite::PythonWorker::require().interpreter();

    let tmp = tempfile::TempDir::new().expect("tempdir");
    // Set up input directory with a .cha file
    let in_dir = tmp.path().join("input");
    let out_dir = tmp.path().join("output");
    std::fs::create_dir_all(&in_dir).expect("mkdir input");
    std::fs::create_dir_all(&out_dir).expect("mkdir output");
    std::fs::write(
        in_dir.join("test.cha"),
        "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI||female|||Target_Child|||\n*CHI:\thello world .\n@End\n",
    ).expect("write input");

    let server = start_live_server(
        &python_path,
        vec![batchalign_types::paths::ServerPath::new(in_dir.clone())],
    )
    .await
    .unwrap_or_else(|message| {
        panic!("PREREQUISITE MISSING: the live server did not start: {message}")
    });
    assert!(
        server.has_infer_task(InferTask::Morphosyntax),
        "PREREQUISITE MISSING: live server does not advertise morphosyntax infer support"
    );

    // Run CLI subprocess in a blocking task so it doesn't block the tokio
    // runtime (which is serving the axum server on the same runtime).
    let in_str = in_dir.to_str().unwrap().to_string();
    let out_str = out_dir.to_str().unwrap().to_string();
    let url = server.base_url().to_string();
    let cli_result = batchalign::blocking::spawn_in_span(move || {
        let harness = CliHarness::new();
        let mut command = harness.cmd();
        command
            .args(["morphotag", &in_str, &out_str, "--server", &url])
            .output()
            .expect("spawn CLI")
    })
    .await
    .expect("blocking task");

    server.shutdown().await;

    let stderr = String::from_utf8_lossy(&cli_result.stderr);
    let stdout = String::from_utf8_lossy(&cli_result.stdout);
    eprintln!("CLI stdout: {stdout}");
    eprintln!("CLI stderr: {stderr}");
    assert!(
        cli_result.status.success(),
        "CLI should succeed. stderr: {stderr}"
    );

    // The CLI should succeed and report "All done!" or "written".
    // With test-echo workers, the morphosyntax pipeline may not produce
    // valid output (test-echo echoes raw IPC, not NLP results), so we
    // only verify the CLI completes without error.
    assert!(
        stderr.contains("All done") || stderr.contains("written"),
        "CLI should report completion. stderr: {stderr}"
    );

    let output_chat =
        std::fs::read_to_string(out_dir.join("test.cha")).expect("read morphotag output");
    assert!(
        output_chat.contains("%mor:"),
        "morphotag output should contain a %mor tier. output:\n{output_chat}"
    );
    assert!(
        output_chat.contains("%gra:"),
        "morphotag output should contain a %gra tier. output:\n{output_chat}"
    );
}

// Test concurrency live-align-server: each align test starts its own live
// server on an OS-chosen loopback port through `run_live_whisper_align`, runs
// the CLI on a blocking task, and shuts the server down before asserting.

/// What one live Whisper align run produced: the CLI's exit status and
/// streams, and the output directory (kept alive with its temp root).
struct LiveAlignRun {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
    out_dir: std::path::PathBuf,
    _tmp: tempfile::TempDir,
}

/// Align the committed fixture pair with Whisper FA against a live server
/// on the stated machine, keeping BA3's default headroom free.
async fn run_live_whisper_align(host_facts: batchalign::host_facts::HostFacts) -> LiveAlignRun {
    use batchalign::worker::InferTask;

    let python_path = crate::prerequisite::PythonWorker::require().interpreter();

    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir parent")
        .parent()
        .expect("repo root");
    let source_audio = repo.join("batchalign/tests/support/test.mp3");
    let source_chat = repo.join("batchalign/tests/formats/chat/support/test.cha");
    if !source_audio.is_file() || !source_chat.is_file() {
        panic!("PREREQUISITE MISSING: committed align fixture pair is unavailable")
    }

    let tmp = tempfile::TempDir::new().expect("tempdir");
    let in_dir = tmp.path().join("input");
    let out_dir = tmp.path().join("output");
    std::fs::create_dir_all(&in_dir).expect("mkdir input");
    std::fs::create_dir_all(&out_dir).expect("mkdir output");
    std::fs::copy(&source_audio, in_dir.join("test.mp3")).expect("copy audio");

    let stripped_chat = std::fs::read_to_string(&source_chat)
        .expect("read source chat")
        .lines()
        .filter(|line| {
            !(line.starts_with("%mor:") || line.starts_with("%gra:") || line.starts_with("%wor:"))
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(in_dir.join("test.cha"), stripped_chat).expect("write stripped chat");

    let server = crate::cli_common::start_live_server_on(
        &python_path,
        vec![batchalign_types::paths::ServerPath::new(in_dir.clone())],
        host_facts,
        crate::cli_common::LiveHeadroom::ProductDefault,
    )
    .await
    .unwrap_or_else(|message| {
        panic!("PREREQUISITE MISSING: the live server did not start: {message}")
    });
    assert!(
        server.has_infer_task(InferTask::Fa),
        "PREREQUISITE MISSING: live server does not advertise FA infer support"
    );

    let in_str = in_dir.to_str().unwrap().to_string();
    let out_str = out_dir.to_str().unwrap().to_string();
    let url = server.base_url().to_string();
    let cli_result = batchalign::blocking::spawn_in_span(move || {
        let harness = CliHarness::new();
        let mut command = harness.cmd();
        command
            .args([
                "align",
                &in_str,
                "-o",
                &out_str,
                "--server",
                &url,
                "--whisper-fa",
                "--no-utr",
            ])
            .timeout(CliRunBudget::LiveModelRun.as_duration())
            .output()
            .expect("spawn CLI")
    })
    .await
    .expect("blocking task");

    server.shutdown().await;

    let stderr = String::from_utf8_lossy(&cli_result.stderr).into_owned();
    let stdout = String::from_utf8_lossy(&cli_result.stdout).into_owned();
    eprintln!("CLI stdout: {stdout}");
    eprintln!("CLI stderr: {stderr}");
    LiveAlignRun {
        status: cli_result.status,
        stdout,
        stderr,
        out_dir,
        _tmp: tmp,
    }
}

/// Whisper FA needs about 13 GB at peak (measured: 12.9 to 13.7 GB for one
/// 30 s window), so a machine with room for it, its headroom kept, aligns
/// every word.
///
/// Guards: on a declared 64 GB host keeping BA3's default headroom, the
///   released binary aligns the committed fixture with Whisper FA and writes
///   a %wor tier.
/// Kind: journey
/// Not a type: admission against the declared host, the worker's real FA
///   model run and the written output cross process and model boundaries.
/// State: a live server on declared host facts with temporary folders, the
///   committed audio and transcript pair, and Whisper FA weights from this
///   machine's cache.
/// Concurrency: [live-align-server]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "loads real model weights; run by `make batchalign-test-live-models` (local gate)"]
async fn cli_align_real_server_live_fa_succeeds() {
    let run =
        run_live_whisper_align(batchalign::host_facts::test_helpers::apple_silicon_64gb()).await;
    let (stdout, stderr) = (&run.stdout, &run.stderr);
    assert!(
        run.status.success(),
        "CLI should succeed. stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stderr.contains("All done! 1 file(s) written"),
        "CLI should report a completed write. stderr: {stderr}"
    );
    let output_chat =
        std::fs::read_to_string(run.out_dir.join("test.cha")).expect("read aligned output");
    assert!(
        output_chat.contains("%wor:"),
        "aligned output should contain a %wor tier. output:\n{output_chat}"
    );
}

/// With BA3's default headroom kept free, the same laptop can never hold
/// Whisper FA: the file fails promptly and says what it needs and what the
/// host can offer, rather than waiting for memory that will never come or
/// switching engines unasked.
///
/// Guards: on a declared 16 GB laptop keeping the default headroom, Whisper
///   FA fails within the budget and names what the host can offer.
/// Kind: policy
/// Not a type: the refusal is reached only after the worker resolves the FA
///   model, then the memory admission runs on the declared host; both happen
///   in the server and its worker, across processes.
/// State: as the succeeding test, on declared laptop host facts.
/// Concurrency: [live-align-server]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "loads real model weights; run by `make batchalign-test-live-models` (local gate)"]
async fn cli_align_live_whisper_fa_on_a_host_too_small_fails_with_the_numbers() {
    let started = std::time::Instant::now();
    let run = run_live_whisper_align(batchalign::host_facts::test_helpers::laptop_16gb()).await;
    let (stdout, stderr) = (&run.stdout, &run.stderr);
    assert!(
        !run.status.success(),
        "a host too small for Whisper FA must not report success. stderr: {stderr}"
    );
    assert!(
        stderr.contains("this host can ever offer") || stdout.contains("this host can ever offer"),
        "the failure must name what the host can offer. stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(240),
        "the refusal must be prompt, not a memory wait that times out"
    );
}

/// Guards: `transcribe --in-place` on an mp4 through the auto-spawned daemon
///   with real Whisper writes a sibling CHAT file, fills the injected media
///   cache with the decoded WAV, and keeps the original media basename.
/// Kind: journey
/// Not a type: decoding through the pinned ffmpeg, the daemon's real ASR run
///   and the files it leaves are effects of separate processes.
/// State: a `CliHarness` with its own Batchalign home and an injected media
///   cache folder, an mp4 transcoded from the committed speech fixture, and
///   Whisper weights from this machine's cache.
/// Concurrency: the daemon binds an OS-chosen port and publishes it; the test
///   stops that daemon before asserting.
#[test]
#[ignore = "loads real model weights; run by `make batchalign-test-live-models` (local gate)"]
fn cli_transcribe_in_place_mp4_populates_injected_media_cache_live() {
    let python_path = crate::prerequisite::PythonWorker::require().interpreter();
    MediaTool::require_pinned_release().expect("the pinned ffmpeg release is on PATH");

    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir parent")
        .parent()
        .expect("repo root");
    let source_audio = repo.join("batchalign/tests/support/test.mp3");
    if !source_audio.is_file() {
        panic!("PREREQUISITE MISSING: committed speech fixture is unavailable")
    }

    let harness = CliHarness::new();
    let media_file = harness.home_dir().join("input").join("clip.mp4");
    let cache_dir = harness.home_dir().join("media-cache");
    std::fs::create_dir_all(media_file.parent().expect("media parent")).expect("mkdir input");
    std::fs::create_dir_all(&cache_dir).expect("mkdir cache");
    transcode_audio_to_mp4(&source_audio, &media_file);

    // Ephemeral: the auto-daemon binds whatever the OS gives it and publishes
    // the result, so no port number is reserved or handed over and there is no
    // window for another process to take one.
    harness.write_server_config("host: 127.0.0.1\nport: 0\nauto_daemon: true\n");

    let cli_result = harness
        .cmd()
        .env("BATCHALIGN_PYTHON", &python_path)
        .env("BATCHALIGN_MEDIA_CACHE_DIR", &cache_dir)
        .args([
            "transcribe",
            "--in-place",
            media_file.to_str().unwrap(),
            "--lang",
            "eng",
            "--whisper",
        ])
        .timeout(CliRunBudget::LiveModelRun.as_duration())
        .output()
        .expect("spawn CLI");

    // Read the port the daemon published, before stopping it. This is the same
    // number the CLI printed, read from the daemon's own record rather than
    // predicted by the test.
    let port = published_daemon_port(&harness);

    let _ = harness
        .cmd()
        .env("BATCHALIGN_PYTHON", &python_path)
        .args(["serve", "stop"])
        .timeout(CliRunBudget::ServeStop.as_duration())
        .output();

    let stderr = String::from_utf8_lossy(&cli_result.stderr);
    let stdout = String::from_utf8_lossy(&cli_result.stdout);
    eprintln!("CLI stdout: {stdout}");
    eprintln!("CLI stderr: {stderr}");
    assert!(
        cli_result.status.success(),
        "CLI should succeed. stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "Submitting to local daemon at http://127.0.0.1:{port}"
        )),
        // The CLI's own advice on this failure is "check daemon.log", so read it
        // here rather than telling a future reader to go and find a temp
        // directory that the harness deletes on drop. Without this the panic
        // says only "could not start local daemon", which is the symptom the
        // CLI already printed and names no cause. Observed 2026-07-31 under
        // full-suite load; the same test passes alone in ~125s.
        "CLI should use the isolated local daemon. stderr: {stderr}\n\
         --- daemon.log ({daemon_log}) ---\n{daemon_log_tail}",
        daemon_log = harness.home_dir().join(".batchalign3/daemon.log").display(),
        daemon_log_tail = read_log_tail(&harness.home_dir().join(".batchalign3/daemon.log")),
    );
    assert!(
        stderr.contains("All done! 1 file(s) written"),
        "CLI should report a completed write. stderr: {stderr}"
    );

    let output_chat = std::fs::read_to_string(media_file.with_extension("cha"))
        .expect("read in-place transcribe output");
    let cached_wavs = std::fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "wav"))
        .collect::<Vec<_>>();
    assert!(
        !cached_wavs.is_empty(),
        "real mp4 transcribe should populate the injected media cache. stderr: {stderr}"
    );
    assert!(
        output_chat.contains("@Media:\tclip, audio"),
        "output should preserve the original media basename even when a cached WAV is used internally. output:\n{output_chat}"
    );
}
