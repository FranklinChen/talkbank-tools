//! Shared test infrastructure for CLI integration tests.
//!
//! Reuses the pattern from `batchalign-server/tests/integration.rs`:
//! resolve Python, spin up a test server, poll for job completion.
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
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use assert_cmd::cargo::cargo_bin_cmd;
use batchalign::AppState;
use batchalign::api::{JobInfo, JobStatus, MemoryMb, NumSpeakers};
use batchalign::config::ServerConfig;
use batchalign::host_facts::PerProfile;
use batchalign::media::tools::MediaTool;
use batchalign::options::{
    AlignOptions, AvqiOptions, BenchmarkOptions, CommandOptions, CommonOptions, CompareOptions,
    CorefOptions, MorphotagOptions, OpensmileOptions, TranscribeOptions, TranslateOptions,
    UtsegOptions,
};
use batchalign::worker::InferTask;
use batchalign::worker::pool::PoolConfig;

use crate::live_deadline::{HarnessBudget, ProgressSnapshot, ServerTestDeadline, WaitSubject};

/// Create a subprocess command for the published `batchalign3` binary.
///
/// Tests use a shared baseline environment so they do not accidentally pick up
/// a developer's configured remote server or auto-open browser behavior.
///
/// The child reads the live host, so it gets a ledger private to this test
/// process, handed to it on its own command: it never shares the machine's
/// ledger with real servers, another test binary, or this process's
/// declared host.
pub fn cli_cmd() -> assert_cmd::Command {
    use batchalign::host_memory::{
        HOST_MEMORY_LEDGER_ENV, PrivateLedger, private_test_ledger_path,
    };
    let mut command = cargo_bin_cmd!("batchalign3");
    command.env_remove("BATCHALIGN_SERVER");
    command.env("BATCHALIGN_NO_BROWSER", "1");
    command.env(
        HOST_MEMORY_LEDGER_ENV,
        private_test_ledger_path(PrivateLedger::ChildProcesses),
    );
    command
}

/// The server config every harness starts from: no auto-daemon, and no
/// port to discover.
///
/// `auto_daemon: false` stops the harness SPAWNING a daemon on the default
/// port 8000. It does not stop the CLI DISCOVERING whatever already listens
/// there: dispatch step 4 auto-detects a loopback server started outside the
/// daemon flow, and that path does not consult `auto_daemon` (correctly, since
/// a launchd- or `serve`-started server is exactly what it is for). So the
/// harness used to isolate half the hazard its own comment described, and on
/// 2026-08-27 two tests failed against an unrelated local service that held
/// port 8000.
///
/// `port: 0` closes the other half: it parses as `PortRequest::Ephemeral`, for
/// which `local_port` returns `None` because there is nothing to guess, so
/// `local_server_url` is `None` and discovery is skipped outright. No test now
/// depends on what happens to be listening on the developer's machine.
///
/// Defence in depth, not the fix: the probe itself no longer accepts a process
/// that fails to identify as a Batchalign server. Both matter, because a real
/// Batchalign daemon on 8000 would pass identification and still be the wrong
/// server for a test to use.
///
/// Tests that exercise the auto-daemon path overwrite this via
/// `write_server_config` and stop the daemon themselves.
const ISOLATED_SERVER_YAML: &str = "auto_daemon: false\nport: 0\n";

/// Shared isolated filesystem layout for CLI subprocess tests.
pub struct CliHarness {
    _scratch: tempfile::TempDir,
    home_dir: PathBuf,
    state_dir: PathBuf,
}

impl CliHarness {
    /// Create a harness with an isolated `HOME` and `.batchalign3` state dir.
    ///
    /// Seeds a minimal `~/.batchalign.ini` so the first-run setup gate
    /// (which matches batchalign2 behavior) does not block test commands.
    pub fn new() -> Self {
        let scratch = tempfile::TempDir::new().expect("tempdir");
        let home_dir = scratch.path().join("home");
        let state_dir = home_dir.join(".batchalign3");
        std::fs::create_dir_all(&state_dir).expect("mkdir state dir");

        // Seed config so processing commands don't trigger interactive setup.
        let config_path = home_dir.join(".batchalign.ini");
        std::fs::write(&config_path, "[asr]\nengine = whisper\n")
            .expect("write test .batchalign.ini");

        let harness = Self {
            _scratch: scratch,
            home_dir,
            state_dir,
        };
        harness.write_server_config(ISOLATED_SERVER_YAML);
        harness
    }

    /// Create a command bound to this harness's isolated Batchalign home.
    ///
    /// `BATCHALIGN_HOME`, never `HOME`: it isolates what Batchalign owns
    /// (config, state, its caches) and nothing else, so model libraries keep
    /// their real caches. Faking `HOME` relocated those too, and every live
    /// test re-downloaded its models into a temporary directory.
    pub fn cmd(&self) -> assert_cmd::Command {
        let mut command = cli_cmd();
        command.env(batchalign::runtime_paths::HOME_ENV, &self.home_dir);
        command
    }

    /// Path to the isolated `HOME` directory.
    pub fn home_dir(&self) -> &Path {
        &self.home_dir
    }

    /// Path to the isolated `.batchalign3` state directory.
    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    /// Path to the daemon's log under this harness.
    ///
    /// The same join the production writer uses
    /// (`RuntimeLayout::server_log_path`), rather than a second spelling that
    /// would go stale if the layout moved.
    pub fn server_log_path(&self) -> PathBuf {
        self.state_dir.join("server.log")
    }

    /// Path to the default daemon/server config under this harness.
    pub fn server_config_path(&self) -> PathBuf {
        self.state_dir.join("server.yaml")
    }

    /// Write a `server.yaml` file under this harness: `yaml`, given the one
    /// paths-mode folder every harness server uses unless `yaml` names its
    /// own, the system temporary folder, where every fixture's inputs and
    /// outputs live. A server admits paths-mode paths only inside its
    /// `paths_mode_roots`, and the CLI uses paths mode for a server on this
    /// machine. This is the one writer of the harness config, so no test can
    /// start a server that refuses its files. Parsed and re-serialized, never
    /// appended to as text.
    pub fn write_server_config(&self, yaml: &str) {
        let mut config: yaml_serde::Value = if yaml.trim().is_empty() {
            yaml_serde::Value::Mapping(yaml_serde::Mapping::new())
        } else {
            yaml_serde::from_str(yaml).expect("test server.yaml is YAML")
        };
        let yaml_serde::Value::Mapping(entries) = &mut config else {
            panic!("test server.yaml must be a mapping: {yaml}");
        };
        let key = yaml_serde::Value::from("paths_mode_roots");
        if !entries.contains_key(&key) {
            entries.insert(
                key,
                yaml_serde::Value::Sequence(vec![yaml_serde::Value::from(
                    std::env::temp_dir().to_string_lossy().into_owned(),
                )]),
            );
        }
        std::fs::write(
            self.server_config_path(),
            yaml_serde::to_string(&config).expect("serialize test server.yaml"),
        )
        .expect("write server config");
    }

    /// Restore this harness's isolation config.
    ///
    /// Writes [`ISOLATED_SERVER_YAML`] through the one writer, as the
    /// constructor does.
    /// It used to write `"auto_daemon: false\n"` by hand, which silently
    /// dropped the `port: 0` half of the isolation for any binary that called
    /// it (`command_matrix.rs` does), leaving those tests probing whatever
    /// held port 8000 again. Two writers of one config that disagreed; there
    /// is one owner now.
    pub fn disable_auto_daemon(&self) {
        self.write_server_config(ISOLATED_SERVER_YAML);
    }
}

pub fn write_silent_wav(path: &Path) {
    let sample_rate = 16_000u32;
    let channels = 1u16;
    let bits_per_sample = 16u16;
    let sample_count = sample_rate as usize / 10;
    let data_len = (sample_count * std::mem::size_of::<i16>()) as u32;
    let byte_rate = sample_rate * channels as u32 * bits_per_sample as u32 / 8;
    let block_align = channels * bits_per_sample / 8;
    let chunk_size = 36 + data_len;

    let mut bytes = Vec::with_capacity(44 + data_len as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&chunk_size.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&bits_per_sample.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    bytes.resize(44 + data_len as usize, 0);

    std::fs::write(path, bytes).expect("write wav");
}

pub fn write_silent_mp4(path: &Path) {
    MediaTool::require_pinned_release().expect("the pinned ffmpeg release is on PATH");
    let output = MediaTool::Ffmpeg
        .command()
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "0.10",
            "-c:a",
            "aac",
            path.to_str().expect("mp4 path should be valid UTF-8"),
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg should generate the mp4 fixture: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

pub fn transcode_audio_to_mp4(input: &Path, output: &Path) {
    MediaTool::require_pinned_release().expect("the pinned ffmpeg release is on PATH");
    let ffmpeg_output = MediaTool::Ffmpeg
        .command()
        .args([
            "-y",
            "-i",
            input.to_str().expect("input path should be valid UTF-8"),
            "-c:a",
            "aac",
            output.to_str().expect("output path should be valid UTF-8"),
        ])
        .output()
        .expect("run ffmpeg");
    assert!(
        ffmpeg_output.status.success(),
        "ffmpeg should convert the audio fixture to mp4: {}",
        String::from_utf8_lossy(&ffmpeg_output.stderr)
    );
}

pub struct LiveTestServer {
    base_url: String,
    infer_tasks: Vec<InferTask>,
    state: Arc<AppState>,
    server_task: tokio::task::JoinHandle<()>,
    _scratch: tempfile::TempDir,
}

impl LiveTestServer {
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn has_infer_task(&self, task: InferTask) -> bool {
        self.infer_tasks.contains(&task)
    }

    pub async fn shutdown(self) {
        self.server_task.abort();
        let _ = self.server_task.await;
        match self
            .state
            .shutdown_for_reuse(HarnessBudget::SessionShutdown.as_duration())
            .await
        {
            Ok(shutdown) if shutdown.timed_out || shutdown.remaining_jobs > 0 => {
                eprintln!(
                    "WARN: live CLI test server shutdown left {} tracked jobs (timed_out={})",
                    shutdown.remaining_jobs, shutdown.timed_out
                );
            }
            Ok(_) => {}
            Err(error) => {
                eprintln!(
                    "WARN: live CLI test server shutdown failed to report runtime status: {error}"
                );
            }
        }
    }
}

pub async fn start_live_server(
    python_path: &str,
    media_roots: Vec<batchalign_types::paths::ServerPath>,
) -> Result<LiveTestServer, String> {
    start_live_server_on(
        python_path,
        media_roots,
        batchalign::host_facts::test_helpers::laptop_16gb(),
        LiveHeadroom::None,
    )
    .await
}

/// How much memory a live test server keeps free on its declared host.
#[derive(Clone, Copy, Debug)]
pub enum LiveHeadroom {
    /// None: live models get everything the declared host offers, so a real
    /// model run fits the default 16 GB laptop.
    None,
    /// BA3's own default for the host's tier: what a user's machine keeps.
    ProductDefault,
}

/// [`start_live_server`] on a stated machine and headroom, owning its host,
/// workers, state and cache.
pub async fn start_live_server_on(
    python_path: &str,
    media_roots: Vec<batchalign_types::paths::ServerPath>,
    host_facts: batchalign::host_facts::HostFacts,
    headroom: LiveHeadroom,
) -> Result<LiveTestServer, String> {
    let tmp = tempfile::TempDir::new().map_err(|error| format!("tempdir failed: {error}"))?;
    let jobs_dir = tmp.path().join("jobs");
    std::fs::create_dir_all(&jobs_dir).map_err(|error| format!("mkdir jobs failed: {error}"))?;
    let db_dir = tmp.path().join("db");
    std::fs::create_dir_all(&db_dir).map_err(|error| format!("mkdir db failed: {error}"))?;

    let config = ServerConfig {
        host: "127.0.0.1".into(),
        port: batchalign::config::PortRequest::from_u16(0),
        media_roots,
        // Every fixture's files live under the system temporary folder.
        paths_mode_roots: vec![std::env::temp_dir()],
        memory_gate_mb: match headroom {
            LiveHeadroom::None => Some(MemoryMb(0)),
            LiveHeadroom::ProductDefault => None,
        },
        ..Default::default()
    };
    let state_dir = tmp.path().join("state");
    std::fs::create_dir_all(&state_dir).map_err(|error| format!("mkdir state failed: {error}"))?;
    // One host for the app and its workers: a worker pool reading another
    // declared machine would admit model memory the app never offered.
    let host = std::sync::Arc::new(batchalign::host_facts::HostSnapshot::declared_in(
        &config,
        host_facts,
        tmp.path().join("host-memory.json"),
    ));
    let defaults = PoolConfig::for_tests();
    let pool_config = PoolConfig {
        python_path: python_path.into(),
        test_echo: false,
        runtime: batchalign::worker::handle::WorkerRuntimeConfig {
            host: host.runtime_host(),
            state_dir: Some(state_dir.clone()),
            ..defaults.runtime.clone()
        },
        // A private registry, so this server adopts no worker that another
        // test's server admitted under another host.
        worker_registry_path: Some(tmp.path().join("workers.json")),
        health_check_interval_s: batchalign::api::PositiveSeconds::literal::<3_600>(),
        // One number buys both winning a host-wide startup slot and this
        // worker's own startup; see `HarnessBudget::FixtureWorkerReady`.
        startup_stall: batchalign::worker::LoadingStall::new(
            HarnessBudget::FixtureWorkerReady.as_positive_seconds(),
        ),
        max_workers_per_key: PerProfile::uniform(2),
        verbose: 0,
        ..defaults
    };
    // The fixture owns its host, its workers and its cache: a cached result
    // from another test's server would answer without the model memory this
    // server's host is being tested for.
    let (router, state) = batchalign::create_app_with_runtime(
        config,
        host,
        pool_config,
        batchalign::config::RuntimeLayout::from_state_dir(state_dir),
        batchalign::AppStorageOverrides {
            jobs_dir: Some(jobs_dir.to_string_lossy().into()),
            db_dir: Some(db_dir),
            cache_dir: Some(tmp.path().join("cache")),
        },
        Some(batchalign::build_hash().into()),
        std::sync::Arc::new(batchalign::clock::SystemClock),
    )
    .await
    .map_err(|error| format!("could not create live server app: {error}"))?;

    let infer_tasks = state.infer_tasks().to_vec();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|error| format!("bind failed: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("local_addr failed: {error}"))?
        .port();
    let base_url = format!("http://127.0.0.1:{port}");

    let server_task = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .ok();
    });

    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

    Ok(LiveTestServer {
        base_url,
        infer_tasks,
        state,
        server_task,
        _scratch: tmp,
    })
}

/// Minimal valid CHAT content for test-echo round-trips.
pub const MINIMAL_CHAT: &str = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant
@ID:\teng|test|PAR|||||Participant|||
*PAR:\thello world .
@End
";

/// [`MINIMAL_CHAT`] with a declared recording, which is what `align` looks for.
pub const MEDIA_CHAT: &str = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant
@ID:\teng|test|PAR|||||Participant|||
@Media:\tsample, audio
*PAR:\thello world .
@End
";

/// This machine's own non-loopback IPv4 address, or `None` where it has none.
///
/// A UDP `connect` to a documentation address chooses the outbound interface
/// without sending anything; the socket's local address is the answer.
pub fn non_loopback_local_ipv4() -> Option<std::net::Ipv4Addr> {
    let probe = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    probe.connect("192.0.2.1:9").ok()?;
    match probe.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

/// Whether the CLI ever reached a [`RemoteStub`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteStubOutcome {
    Contacted,
    NeverContacted,
}

/// An HTTP stub the CLI classifies as REMOTE: bound on this machine's
/// non-loopback address, it answers exactly one request with a canned status
/// line and no body, and reports whether that request ever came.
///
/// `answering` is the only constructor and [`outcome`](Self::outcome) the only
/// way to finish, so a test that starts a stub also settles it: on the path
/// where the CLI never connected, `outcome` connects once itself to release
/// the listener's `accept`, so nothing is left parked.
#[must_use = "settle the stub with `outcome`, which also releases its listener"]
pub struct RemoteStub {
    origin: String,
    address: std::net::SocketAddr,
    contacted: std::sync::mpsc::Receiver<()>,
}

impl RemoteStub {
    /// Start a stub answering its one request with `status_line`, or `None`
    /// where this machine has no non-loopback address to bind.
    pub fn answering(status_line: &'static str) -> Option<Self> {
        let ip = non_loopback_local_ipv4()?;
        let listener = std::net::TcpListener::bind((ip, 0)).expect("bind the remote stub");
        let address = listener.local_addr().expect("remote stub address");
        let (contacted_tx, contacted) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            // Read to the end of the request head before answering; a client
            // still writing can lose a reply sent earlier.
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            while let Ok(n) = stream.read(&mut chunk) {
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&chunk[..n]);
                if request.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            // The release connection from `outcome` sends nothing and is not
            // a contact.
            if request.is_empty() {
                return;
            }
            let _ = write!(
                stream,
                "{status_line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = contacted_tx.send(());
        });
        Some(Self {
            origin: format!("http://{address}"),
            address,
            contacted,
        })
    }

    /// The `--server` origin to hand the CLI.
    pub fn origin(&self) -> &str {
        &self.origin
    }

    /// Settle the stub once the CLI has exited. The one-second grace covers
    /// only the gap between the stub's reply and its own report.
    pub fn outcome(self) -> RemoteStubOutcome {
        match self
            .contacted
            .recv_timeout(std::time::Duration::from_secs(1))
        {
            Ok(()) => RemoteStubOutcome::Contacted,
            Err(_) => {
                let _ = std::net::TcpStream::connect(self.address);
                RemoteStubOutcome::NeverContacted
            }
        }
    }
}

/// CHAT content with @Options: dummy header.
pub const DUMMY_CHAT: &str = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant
@ID:\teng|test|PAR|||||Participant|||
@Options:\tdummy
*PAR:\thello .
@End
";

/// CHAT content with @Options: `NoAlign` header.
pub const NOALIGN_CHAT: &str = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant
@ID:\teng|test|PAR|||||Participant|||
@Options:\tNoAlign
*PAR:\thello .
@End
";

/// Build a default `CommandOptions` for the given command name.
pub fn default_options_for(command: &str) -> CommandOptions {
    match command {
        "align" => CommandOptions::Align(AlignOptions {
            common: CommonOptions::default(),
            fa_engine: batchalign::options::FaEngineName::Wave2Vec,
            utr: Default::default(),
            boundaries: Default::default(),
            pauses: false,
            wor: true.into(),
            media_dir: None,
            bullet_repair: false,
            review_level: Default::default(),
        }),
        "transcribe" => CommandOptions::Transcribe(TranscribeOptions {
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
        "transcribe_s" => CommandOptions::TranscribeS(TranscribeOptions {
            auto_speakers: false,
            speaker_roster: None,
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            diarize: true,
            wor: false.into(),
            merge_abbrev: false.into(),
            batch_size: 8,
            utseg_fallback: false.into(),
        }),
        "morphotag" => CommandOptions::Morphotag(MorphotagOptions {
            common: CommonOptions::default(),

            ..Default::default()
        }),
        "translate" => CommandOptions::Translate(TranslateOptions {
            common: CommonOptions::default(),
            ..TranslateOptions::default()
        }),
        "coref" => CommandOptions::Coref(CorefOptions {
            common: CommonOptions::default(),
        }),
        "utseg" => CommandOptions::Utseg(UtsegOptions {
            common: CommonOptions::default(),
            utseg_fallback: false.into(),
        }),
        "benchmark" => CommandOptions::Benchmark(BenchmarkOptions {
            common: CommonOptions::default(),
            asr_engine: batchalign::options::AsrEngineName::RevAi,
            wor: false.into(),
        }),
        "opensmile" => CommandOptions::Opensmile(OpensmileOptions {
            common: CommonOptions::default(),
            feature_set: "eGeMAPSv02".into(),
        }),
        "compare" => CommandOptions::Compare(CompareOptions {
            common: CommonOptions::default(),
        }),
        "avqi" => CommandOptions::Avqi(AvqiOptions {
            common: CommonOptions::default(),
        }),
        // Unknown commands: fall back to transcribe options so the struct
        // compiles; the server will reject the submission based on the
        // mismatched command string.
        _ => CommandOptions::Transcribe(TranscribeOptions {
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
    }
}

/// Submit a content-mode job, poll to completion, return all file results.
///
/// Uses the `transcribe` command (goes through `process` path, compatible
/// with test-echo workers that don't advertise `infer_tasks`).
pub async fn run_job_to_completion(
    client: &reqwest::Client,
    base_url: &str,
    command: batchalign::api::ReleasedCommand,
    lang: &str,
    files: Vec<batchalign::api::FilePayload>,
    options: CommandOptions,
) -> (JobInfo, Vec<batchalign::api::FileResult>) {
    run_job_to_completion_with_speakers(
        client,
        base_url,
        command,
        lang,
        files,
        speakers_for_command(command),
        options,
    )
    .await
}

/// The speaker count a command MEANS when a test does not say otherwise.
///
/// `transcribe_s` is diarized transcription: asking it to separate speakers
/// while asserting the recording has one is refused at submission, so the
/// default for it is the smallest count that asks a real question. Every other
/// command carries one speaker, which is what the old single literal meant for
/// them and still means.
const fn speakers_for_command(command: batchalign::api::ReleasedCommand) -> NumSpeakers {
    match command {
        batchalign::api::ReleasedCommand::TranscribeS => NumSpeakers(2),
        _ => NumSpeakers(1),
    }
}

/// Submit one job whose speaker count the caller states.
pub async fn run_job_to_completion_with_speakers(
    client: &reqwest::Client,
    base_url: &str,
    command: batchalign::api::ReleasedCommand,
    lang: &str,
    files: Vec<batchalign::api::FilePayload>,
    num_speakers: NumSpeakers,
    options: CommandOptions,
) -> (JobInfo, Vec<batchalign::api::FileResult>) {
    let submission = batchalign::api::JobSubmission {
        command,
        lang: batchalign::api::LanguageSpec::try_from(lang).expect("test lang"),
        num_speakers,
        files,
        media_files: vec![],
        media_mapping: Default::default(),
        media_subdir: Default::default(),
        source_dir: Default::default(),
        options,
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
    let status = resp.status();
    if status != 200 {
        // The server's refusal says why; a bare status code does not.
        let body = resp
            .text()
            .await
            .unwrap_or_else(|error| format!("<unreadable body: {error}>"));
        panic!("job submission refused with {status}: {body}");
    }
    let info: JobInfo = resp.json().await.expect("parse initial JobInfo");

    let final_info = poll_job_done(client, base_url, &info.job_id).await;

    let results_resp: batchalign::api::JobResultResponse = client
        .get(format!("{base_url}/jobs/{}/results", info.job_id))
        .send()
        .await
        .expect("GET results")
        .json()
        .await
        .expect("parse results");

    (final_info, results_resp.files)
}

/// Poll until a job reaches a terminal state.
///
/// The wait extends while the job keeps changing and refuses when it stops;
/// see `tests/live_deadline` for why a fixed deadline here reported contention
/// as failure.
pub async fn poll_job_done(client: &reqwest::Client, base_url: &str, job_id: &str) -> JobInfo {
    let mut deadline = ServerTestDeadline::new(WaitSubject::job_completion(job_id));

    loop {
        let resp = client
            .get(format!("{base_url}/jobs/{job_id}"))
            .send()
            .await
            .expect("GET job");
        let info: JobInfo = resp.json().await.expect("parse job");

        if matches!(
            info.status,
            JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
        ) {
            return info;
        }

        deadline.keep_waiting(ProgressSnapshot::job(&info)).await;
    }
}
