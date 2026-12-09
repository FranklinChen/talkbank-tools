//! Typed CLI errors with stable exit codes for scripting.
//!
//! Every error the CLI can encounter is represented as a [`CliError`] variant.
//! Each variant maps to one of five failure exit code categories (2--6) via
//! [`CliError::exit_code()`], providing a stable contract that shell scripts
//! and CI pipelines can match on without parsing stderr text.
//!
//! Exit code 1 (`EXIT_GENERAL`) covers a run that worked and answered "no":
//! today only an offline evaluation replay whose recomputed result differs from
//! the retained artifact ([`CliError::ReplayDiffers`]). Keeping it distinct from
//! the structured categories (2--6) also leaves an unexpected panic or
//! catch-all distinguishable from a known failure category.
//!
//! Exit code 7 (`EXIT_DIAGNOSED`) is a job that completed with every output
//! written, some of it with diagnostics ([`CliError::WrittenWithDiagnostics`]):
//! nothing failed, but the output is not certified complete, so a script must
//! not read it as a clean success (exit 0).

use std::path::PathBuf;

use crate::api::{JobId, ReleasedCommand};

/// All errors that the CLI can encounter.
///
/// Each variant maps to a stable exit code category via [`CliError::exit_code()`].
/// Scripts should match on exit codes, not error messages.
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    /// The operating system would not report this host's memory or
    /// processes, which the command needs to size or admit its work.
    #[error(transparent)]
    HostUnreadable(#[from] crate::host_memory::HostUnreadable),
    /// A binary result did not match its admitted encoding/identity or could
    /// not be published new-only. A bad producer is not a CLI argument error.
    #[error("binary result {filename} refused: {refusal}")]
    BinaryResult {
        /// Exact result identity returned by the server.
        filename: crate::api::DisplayPath,
        /// Structured admission/publication refusal.
        #[source]
        refusal: crate::cli::output::BinaryResultRefusal,
    },
    /// Chatter refused a CHAT artifact, or a document an offline command
    /// rebuilt, before offline analysis. Invalid input exits 2; a tool fault
    /// (an internal failure, an unreported parser recovery or validation
    /// Chatter could not complete) exits 6, never bad input.
    #[error("{origin}: {refusal}")]
    ChatAdmission {
        /// The artifact or rebuilt representation Chatter refused.
        origin: ChatParseOrigin,
        /// The refusal, each finding located in the refused text.
        #[source]
        refusal: crate::error::SourceRefusal<batchalign_transform::ValidatedParseError>,
    },

    /// The local CHAT grammar could not be initialized. This is a runtime
    /// failure, not an invalid command argument or invalid submitted CHAT.
    #[error(transparent)]
    ParserInitialization(#[from] talkbank_parser::ParserInitError),

    /// ASR backend admission failed before inference. Exit code 2.
    #[error(transparent)]
    AsrPlan(#[from] crate::transcribe::TranscribeAsrPlanError),
    /// Speaker count or separation admission failed before inference. Exit
    /// code 2.
    #[error(transparent)]
    SpeakerPlan(#[from] crate::transcribe::SpeakerPlanError),
    /// No input files or directories were provided on the command line or via
    /// `--file-list`. Triggers before any server communication.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("no input paths provided")]
    NoInputPaths,

    /// A path explicitly named on the command line does not exist on disk.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("input path does not exist: {0}")]
    InputMissing(PathBuf),

    /// The file given to `--file-list` does not exist.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("file list does not exist: {0}")]
    FileListMissing(PathBuf),

    /// The `--file-list` file exists but contains no usable paths.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("file list is empty")]
    FileListEmpty,

    /// An entry in the `--file-list` file names a path that does not exist.
    /// Carries the list file and line so the list can be fixed directly.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("{list}:{line}: input path does not exist: {path}")]
    FileListEntryMissing {
        /// The `--file-list` file containing the entry.
        list: PathBuf,
        /// Line of the entry within that file.
        line: crate::cli::resolve::FileListLine,
        /// The entry's path, already resolved against the list file's directory.
        path: PathBuf,
    },

    /// A CLI argument value failed validation (e.g. invalid language code).
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("{0}")]
    InvalidArgument(String),

    /// Distinct sources cannot share a submission identity. Exit code 2.
    #[error(
        "inputs {first} and {second} share server name {name}; submit separately or use one common input root"
    )]
    InputNameCollision {
        /// Colliding source-relative identity.
        name: String,
        /// First source.
        first: PathBuf,
        /// Second source.
        second: PathBuf,
    },

    /// A generated result would replace a file that already exists beside its
    /// source, and nothing authorized that. Refused before submission, so no
    /// provider is called and no model runs for a file that will not be
    /// written. Exit code 2.
    #[error(
        "{destination} already exists; nothing was submitted. Pass --overwrite to replace it, or \
         -o DIR to write the result for {input} under DIR"
    )]
    ExistingOutput {
        /// The planned destination that is already a file.
        destination: PathBuf,
        /// The input whose result would have gone there. (Not `source`:
        /// thiserror reads a field of that name as the error's cause.)
        input: PathBuf,
    },

    /// Distinct artifacts cannot share a write destination. Exit code 2.
    #[error("outputs for {first} and {second} collide at {destination}; nothing was submitted")]
    OutputCollision {
        /// Admitted filesystem identity of the destination.
        destination: PathBuf,
        /// First owning source.
        first: PathBuf,
        /// Second owning source.
        second: PathBuf,
    },

    /// The server returned an artifact absent from the admitted plan. Exit code 5.
    #[error("server returned unplanned result {0}; refusing to choose a destination")]
    UnplannedResult(crate::api::DisplayPath),

    /// The server result contradicts its planned content type. Exit code 5.
    #[error("server returned unexpected content type for {0}; refusing to write")]
    ResultTypeMismatch(crate::api::DisplayPath),

    /// The server at `url` did not respond to a health check or connection
    /// attempt. This covers DNS failures, refused connections, and TLS errors.
    /// Exit code: [`EXIT_NETWORK`](Self::EXIT_NETWORK) (4).
    #[error("cannot reach server at {url}: {source}")]
    ServerUnreachable {
        /// Base URL of the unreachable server.
        url: String,
        /// Underlying connection error.
        #[source]
        source: reqwest::Error,
    },

    /// The server is reachable but does not advertise support for the
    /// requested command (e.g. `transcribe` on a text-only server).
    /// Detected via the capabilities probe before job submission.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("server {server} does not support command '{command}'")]
    UnsupportedCommand {
        /// Requested processing command.
        command: ReleasedCommand,
        /// Server URL that was queried.
        server: String,
    },

    /// The server's `/health` build identity is not this CLI's build, or the
    /// server reports none. Detected before any job is submitted, so no work
    /// ran; the remedy is to restart that server with this build.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error(
        "server {server} is running {server_build}, but this CLI is build {client_build}; \
         nothing was submitted. Restart that server with this build (on its host: \
         `batchalign3 serve stop`, then `batchalign3 serve start`) and run the command again"
    )]
    ServerBuildMismatch {
        /// Server URL that was queried.
        server: String,
        /// What the server said about its build.
        server_build: ServerBuild,
        /// This CLI's build identity.
        client_build: String,
    },

    /// A same-build server's `/health` lacked a field this build always
    /// reports, so the response did not come from the build it names.
    /// Nothing was submitted.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error(
        "server {server} names this CLI's build but its /health has no \
         max_request_body_mb, which that build always reports; nothing was submitted"
    )]
    ServerHealthIncomplete {
        /// Server URL that was queried.
        server: String,
    },

    /// One input, sent alone, would still be over the server's request body
    /// limit, so the submission cannot be split to fit. Nothing was
    /// submitted.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error(
        "{input} needs a {bytes}-byte request, over the server's limit of {limit} MiB; \
         nothing was submitted. Raise max_body_bytes_mb in that server's server.yaml, or \
         run this input on the server's own host"
    )]
    InputOverBodyLimit {
        /// The input's name as submitted.
        input: String,
        /// Bytes of a request carrying this input alone.
        bytes: u64,
        /// The server's limit.
        limit: crate::api::RequestBodyLimitMb,
    },

    /// A submission split into several jobs to fit the server's request
    /// limit completed, and every output was written, but files in one or
    /// more of those jobs were written with diagnostics.
    /// Exit code: [`EXIT_DIAGNOSED`](Self::EXIT_DIAGNOSED) (7).
    #[error("{0}")]
    DiagnosedParts(DiagnosedParts),

    /// A submission split into several jobs ran every job to its end, and
    /// files in one or more of them failed. The other jobs' outputs were
    /// written. Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5), as for
    /// one job with failed files.
    #[error("{0}")]
    FailedParts(FailedParts),

    /// The server returned a non-2xx HTTP status during job submission or
    /// result retrieval. `detail` contains the response body or status text.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("server returned {status}: {detail}")]
    ServerHttp {
        /// HTTP status code.
        status: u16,
        /// Response body or status text.
        detail: String,
    },

    /// The local auto-daemon could not be spawned or failed its health check
    /// after startup. Check `~/.batchalign3/daemon.log` for details.
    /// Exit code: [`EXIT_CONFIG`](Self::EXIT_CONFIG) (3).
    #[error("daemon failed to start")]
    DaemonStartFailed,

    /// The invocation passed `--workers` or `--timeout`, and the server it
    /// would have used runs other values (or does not record its own), so the
    /// request cannot be honoured. Nothing was submitted; the message names
    /// both runtimes and the two ways out.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error(transparent)]
    DaemonRuntime(#[from] crate::cli::daemon::RuntimeRefusal),

    /// The CLI exhausted its retry budget while polling for job completion.
    /// This usually indicates the server crashed or became unresponsive
    /// mid-job rather than a transient network blip.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("poll exhausted after {attempts} failures")]
    PollExhausted {
        /// Number of consecutive poll failures before giving up.
        attempts: u32,
    },

    /// The server acknowledged the job but later returned 404 when polled.
    /// Indicates the server restarted and lost in-memory state, or the job
    /// was garbage-collected before the client retrieved results.
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("server lost job {job_id}")]
    JobLost {
        /// ID of the job that disappeared from the server.
        job_id: JobId,
    },

    /// The server kept the job record, but it reached a terminal non-success
    /// state (`failed`, `cancelled`, or `interrupted`) or surfaced file-level
    /// errors while polling.
    ///
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("job {job_id} finished with status {status}: {detail}")]
    JobFailed {
        /// ID of the terminal job.
        job_id: JobId,
        /// The job's terminal status, as the server reported it.
        status: crate::api::JobStatus,
        /// Best available human-readable failure detail.
        detail: String,
    },

    /// The job completed and every output was written, but some files were
    /// written with diagnostics: on disk, not certified complete. Exit code:
    /// [`EXIT_DIAGNOSED`](Self::EXIT_DIAGNOSED) (7).
    #[error(
        "job {job_id} completed, but {diagnosed} of {total} file(s) need review before \
         use: what to check in each is listed above{}",
        .relist.again(job_id)
    )]
    WrittenWithDiagnostics {
        /// ID of the completed job.
        job_id: JobId,
        /// Files written with diagnostics.
        diagnosed: std::num::NonZeroUsize,
        /// Files in the job.
        total: u64,
        /// How the reader can list them again after this run.
        relist: DiagnosedRelist,
    },

    /// A server-returned filename would resolve to a path outside the output
    /// directory (e.g. `../../../etc/passwd`). The write is blocked to prevent
    /// a malicious or misconfigured server from overwriting arbitrary files.
    /// Exit code: [`EXIT_USAGE`](Self::EXIT_USAGE) (2).
    #[error("path escapes output directory: {0}")]
    PathTraversal(String),

    /// An error propagated from the embedded server crate (e.g. when
    /// running `batchalign3 serve start --foreground`).
    /// Exit code: [`EXIT_SERVER`](Self::EXIT_SERVER) (5).
    #[error("server error: {0}")]
    Server(#[from] crate::error::ServerError),

    /// Database error from the local utterance cache database.
    /// Exit code: [`EXIT_LOCAL_RUNTIME`](Self::EXIT_LOCAL_RUNTIME) (6).
    #[error("cache database error: {0}")]
    Database(#[from] sqlx::Error),

    /// Filesystem I/O error. Exit code depends on the [`ErrorKind`](std::io::ErrorKind):
    /// `InvalidInput`/`InvalidData` map to [`EXIT_USAGE`](Self::EXIT_USAGE) (2);
    /// everything else maps to [`EXIT_LOCAL_RUNTIME`](Self::EXIT_LOCAL_RUNTIME) (6).
    #[error(transparent)]
    Io(#[from] std::io::Error),

    /// HTTP client error not associated with a specific server URL (e.g.
    /// timeout during result download, TLS handshake failure).
    /// Exit code: [`EXIT_NETWORK`](Self::EXIT_NETWORK) (4).
    #[error(transparent)]
    Http(#[from] reqwest::Error),

    /// JSON serialization/deserialization failure, typically when parsing a
    /// server response or writing the job submission payload.
    /// Exit code: [`EXIT_LOCAL_RUNTIME`](Self::EXIT_LOCAL_RUNTIME) (6).
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Configuration file error (malformed `server.yaml` or
    /// `~/.batchalign.ini`). Propagated from the config loader in
    /// `batchalign_types`.
    /// Exit code: [`EXIT_CONFIG`](Self::EXIT_CONFIG) (3).
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),

    /// A daemon state file or server handshake exists but cannot be read, so
    /// nothing was started or stopped over it: it may name a running server.
    /// Exit code: [`EXIT_LOCAL_RUNTIME`](Self::EXIT_LOCAL_RUNTIME) (6).
    #[error(transparent)]
    UnreadableRecord(#[from] crate::cli::daemon::UnreadableRecord),

    /// An offline evaluation replay ran to completion and what it recomputed
    /// does not reproduce the retained artifact it was replayed against. The
    /// inputs were admitted and nothing failed: this is the comparison's
    /// answer, which is why it is neither a usage error nor a runtime one.
    /// Exit code: [`EXIT_GENERAL`](Self::EXIT_GENERAL) (1).
    #[error("{0}")]
    ReplayDiffers(crate::cli::eval_cmd::utseg_replay::UtsegReproductionDifference),
    /// Read-only inspection completed but selected ASR evidence was not admitted. Exit 1.
    #[error("ASR cache evidence was not admitted; see the inspection report")]
    CacheEvidenceUnavailable,
}

/// Origin of a failed offline parser attempt, without inventing a file path.
#[derive(Debug)]
pub enum ChatParseOrigin {
    /// An artifact explicitly selected by the operator.
    Artifact(PathBuf),
    /// CHAT serialized by a named production/replay stage.
    Rebuilt(&'static str),
}

impl std::fmt::Display for ChatParseOrigin {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Artifact(path) => path.display().fmt(formatter),
            Self::Rebuilt(stage) => write!(formatter, "rebuilt {stage}"),
        }
    }
}

/// One job of a split submission whose files were written with diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosedJob {
    /// The job, which keeps its per-file review on the server.
    pub job_id: JobId,
    /// How many of its files were written with diagnostics.
    pub files: std::num::NonZeroUsize,
}

/// One job of a split submission that ended with files failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedJob {
    /// The job.
    pub job_id: JobId,
    /// Its terminal status.
    pub status: crate::api::JobStatus,
    /// The first failure the server reported for it.
    pub detail: String,
}

/// The jobs of a split submission that completed with files written with
/// diagnostics, and nothing failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosedParts {
    /// The server the jobs ran on, where each keeps its per-file review.
    pub server: String,
    /// The diagnosed jobs, in submission order.
    pub jobs: talkbank_model::model::NonEmptyVec<DiagnosedJob>,
    /// Files in the whole submission, over every job.
    pub total: usize,
}

impl std::fmt::Display for DiagnosedParts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let diagnosed: usize = self.jobs.iter().map(|job| job.files.get()).sum();
        write!(
            f,
            "the submission completed in parts, but {diagnosed} of {} file(s) need review \
             before use: what to check in each is listed above; to list them again:",
            self.total
        )?;
        relist(f, &self.server, self.jobs.iter().map(|job| &job.job_id))
    }
}

/// The jobs of a split submission that ended with files failed, and those
/// whose files were written with diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedParts {
    /// The server the jobs ran on.
    pub server: String,
    /// The jobs with failed files, in submission order.
    pub failed: talkbank_model::model::NonEmptyVec<FailedJob>,
    /// The jobs, of the rest, whose files were written with diagnostics.
    pub diagnosed: Vec<DiagnosedJob>,
    /// How many jobs the submission went as.
    pub jobs: usize,
}

impl std::fmt::Display for FailedParts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the submission went as {} jobs and {} of them had files fail:",
            self.jobs,
            self.failed.len()
        )?;
        for job in &self.failed {
            write!(
                f,
                " job {} finished with status {}: {};",
                job.job_id, job.status, job.detail
            )?;
        }
        write!(f, " to list them again:")?;
        relist(f, &self.server, self.failed.iter().map(|job| &job.job_id))?;
        if !self.diagnosed.is_empty() {
            let diagnosed: usize = self.diagnosed.iter().map(|job| job.files.get()).sum();
            write!(
                f,
                " and {diagnosed} file(s) of the other jobs need review before use:"
            )?;
            relist(
                f,
                &self.server,
                self.diagnosed.iter().map(|job| &job.job_id),
            )?;
        }
        Ok(())
    }
}

/// The `batchalign3 jobs` command that lists each job's files again.
fn relist<'a>(
    f: &mut std::fmt::Formatter<'_>,
    server: &str,
    jobs: impl Iterator<Item = &'a JobId>,
) -> std::fmt::Result {
    for job_id in jobs {
        write!(f, " batchalign3 jobs --server {server} {job_id};")?;
    }
    Ok(())
}

/// What a server's `/health` said about its build identity when it is not this
/// CLI's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerBuild {
    /// A different build identity.
    Reported(String),
    /// No build identity at all.
    Unreported,
}

impl std::fmt::Display for ServerBuild {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reported(build) => write!(f, "build {build}"),
            Self::Unreported => f.write_str("a build that reports no build identity"),
        }
    }
}

/// How a diagnosed job's per-file review can be shown again once the run
/// that printed it is over: the job's record lives on a server, or only in
/// this run's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosedRelist {
    /// The job ran on this server, which keeps its per-file review:
    /// `batchalign3 jobs --server URL JOB_ID` prints it again.
    Server(String),
    /// The job ran in this process; no record outlives the run, so the list
    /// printed above is the only copy.
    ThisRunOnly,
}

impl DiagnosedRelist {
    /// The end of the diagnosed-job message: the command that lists the
    /// files again, or nothing when there is none.
    fn again(&self, job_id: &JobId) -> String {
        match self {
            Self::Server(url) => {
                format!("; to list it again: batchalign3 jobs --server {url} {job_id}")
            }
            Self::ThisRunOnly => String::new(),
        }
    }
}

impl CliError {
    /// A command that ran correctly and reported a negative answer, and the
    /// catch-all for unexpected failures (panics, unclassified errors).
    /// Value 1 follows the Unix convention where any nonzero exit means failure;
    /// keeping it distinct from the structured codes (2--6) lets scripts detect
    /// "the comparison said no" or "something truly unexpected happened" vs. a
    /// known failure category.
    pub const EXIT_GENERAL: i32 = 1;

    /// The user supplied invalid arguments or paths that could be corrected
    /// without changing the environment. Mirrors the BSD `sysexits.h` `EX_USAGE`
    /// convention (value 64 there, but we use a compact 2--6 range so that
    /// callers can test with simple numeric comparisons).
    pub const EXIT_USAGE: i32 = 2;

    /// A required configuration file is missing, malformed, or contains
    /// invalid values. The user needs to fix config before retrying.
    /// Separated from USAGE because the fix is editing a file, not changing
    /// CLI flags.
    pub const EXIT_CONFIG: i32 = 3;

    /// The CLI could not reach any server (connection refused, DNS failure,
    /// TLS error). Retrying after a network change
    /// or server restart may help.
    pub const EXIT_NETWORK: i32 = 4;

    /// The server was reachable but the job failed on the server side:
    /// HTTP errors, unsupported commands, poll exhaustion, lost jobs.
    /// Distinguished from NETWORK because the connection succeeded --
    /// the problem is in the server's processing or state.
    pub const EXIT_SERVER: i32 = 5;

    /// A local runtime dependency failed: SQLite, JSON parsing, GUI launch,
    /// or general I/O errors (disk full, permission denied). These are not
    /// user-input or network problems -- something on the local machine is
    /// broken or misconfigured.
    pub const EXIT_LOCAL_RUNTIME: i32 = 6;

    /// The job completed with every output written, but some of it was
    /// written with diagnostics: not a failure, and not a clean success.
    pub const EXIT_DIAGNOSED: i32 = 7;

    /// Stable process exit code for this error category.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ChatAdmission { refusal, .. } => match refusal.fault() {
                crate::error::RefusalFault::InvalidInput => Self::EXIT_USAGE,
                crate::error::RefusalFault::ToolFailure => Self::EXIT_LOCAL_RUNTIME,
            },
            Self::ParserInitialization(_) | Self::HostUnreadable(_) => Self::EXIT_LOCAL_RUNTIME,
            Self::NoInputPaths
            | Self::InputMissing(_)
            | Self::FileListMissing(_)
            | Self::FileListEmpty
            | Self::FileListEntryMissing { .. }
            | Self::InvalidArgument(_)
            | Self::InputNameCollision { .. }
            | Self::ExistingOutput { .. }
            | Self::OutputCollision { .. }
            | Self::AsrPlan(_)
            | Self::SpeakerPlan(_)
            | Self::DaemonRuntime(_)
            | Self::PathTraversal(_) => Self::EXIT_USAGE,
            Self::Config(_) | Self::DaemonStartFailed => Self::EXIT_CONFIG,
            Self::ServerUnreachable { .. } | Self::Http(_) => Self::EXIT_NETWORK,
            Self::UnsupportedCommand { .. }
            | Self::ServerBuildMismatch { .. }
            | Self::ServerHealthIncomplete { .. }
            | Self::InputOverBodyLimit { .. }
            | Self::ServerHttp { .. }
            | Self::UnplannedResult(_)
            | Self::ResultTypeMismatch(_)
            | Self::BinaryResult { .. }
            | Self::PollExhausted { .. }
            | Self::JobLost { .. }
            | Self::JobFailed { .. }
            | Self::FailedParts(_)
            | Self::Server(_) => Self::EXIT_SERVER,
            Self::Database(_) | Self::Json(_) | Self::UnreadableRecord(_) => {
                Self::EXIT_LOCAL_RUNTIME
            }
            // Nothing failed: the replay ran and its answer was "this does not
            // reproduce". That is neither a usage error nor a broken machine.
            Self::ReplayDiffers(_) | Self::CacheEvidenceUnavailable => Self::EXIT_GENERAL,
            // Nothing failed either, but the output is not certified.
            Self::WrittenWithDiagnostics { .. } | Self::DiagnosedParts(_) => Self::EXIT_DIAGNOSED,
            Self::Io(err) => match err.kind() {
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData => {
                    Self::EXIT_USAGE
                }
                _ => Self::EXIT_LOCAL_RUNTIME,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CliError;
    use std::path::PathBuf;

    use crate::config::ConfigError;

    #[test]
    fn usage_errors_map_to_exit_usage() {
        let errs = [
            CliError::NoInputPaths,
            CliError::InputMissing(PathBuf::from("/tmp/missing.cha")),
            CliError::FileListMissing(PathBuf::from("/tmp/list.txt")),
            CliError::FileListEmpty,
            CliError::PathTraversal("../escape".into()),
            CliError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "bad flag",
            )),
        ];
        for err in &errs {
            assert_eq!(err.exit_code(), CliError::EXIT_USAGE);
        }
    }

    #[test]
    fn config_errors_map_to_exit_config() {
        let cfg_err = ConfigError::Parse(PathBuf::from("/tmp/server.yaml"), "bad yaml".into());
        assert_eq!(CliError::Config(cfg_err).exit_code(), CliError::EXIT_CONFIG);
        assert_eq!(
            CliError::DaemonStartFailed.exit_code(),
            CliError::EXIT_CONFIG
        );
    }

    /// A replay that ran and answered "this does not reproduce" is not a usage
    /// error, a configuration error or a broken machine, and its exit code must
    /// not tell a script that it was one.
    #[test]
    fn a_replay_difference_maps_to_exit_general() {
        use crate::cli::eval_cmd::utseg_replay::{FirstDifference, UtsegReproductionDifference};

        let difference =
            UtsegReproductionDifference::new(12, 13, FirstDifference::Line { index: 7 });
        assert_eq!(
            CliError::ReplayDiffers(difference).exit_code(),
            CliError::EXIT_GENERAL
        );
    }

    #[test]
    fn local_runtime_errors_map_to_exit_local_runtime() {
        let json_err = serde_json::from_str::<serde_json::Value>("not json").unwrap_err();
        let io_err = std::io::Error::other("disk full");
        let errs = [CliError::Json(json_err), CliError::Io(io_err)];
        for err in &errs {
            assert_eq!(err.exit_code(), CliError::EXIT_LOCAL_RUNTIME);
        }
    }
}
