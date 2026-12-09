//! `ServerConfig` struct and serde defaults.
//!
//! The main configuration type deserialized from `server.yaml`. All fields
//! have sensible defaults so an empty YAML file (or a missing file) produces
//! a working configuration. The `FleetTarget` sub-struct also lives here.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::serde_helpers::{
    empty_path_as_none, zero_as_default, zero_as_no_override, zero_as_none,
};
use super::{JobTtlDays, LeaseTtl, MemoryGatePollSeconds, WorkerStartupLimit};
use crate::api::{LanguageCode3, MemoryMb, PositiveSeconds, RequestBodyLimitMb};
use crate::types::worker_v2::TaskTimeoutOverrides;

/// Configuration for the Batchalign processing server.
///
/// Deserialized from the runtime-owned `server.yaml`. All fields have sensible
/// defaults so an empty YAML file (or a missing file) produces a working
/// configuration. A scalar below its floor (`job_ttl_days`,
/// `memory_gate_poll_s`, `max_concurrent_worker_startups`,
/// `local_lease_ttl_s`) is refused where the file is read, naming the field;
/// nothing is corrected silently.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
// Missing fields come from `impl Default`: one table of defaults, so an
// empty `server.yaml` and `ServerConfig::default()` cannot differ.
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    /// Filesystem directories the server searches when resolving media files
    /// for transcribe/align.  Availability is checked only when media is requested,
    /// never while loading configuration.
    pub media_roots: Vec<batchalign_types::paths::ServerPath>,
    /// Folders paths-mode jobs may read from and write to. Empty (the
    /// default) turns paths mode off: the server has no authentication and a
    /// paths-mode job names files on the server's own disk, so which folders
    /// a client may name is the server's explicit choice. Each must be an
    /// absolute, existing folder; the server refuses to start otherwise.
    pub paths_mode_roots: Vec<std::path::PathBuf>,
    /// Named media directory mappings (e.g. `{"childes-data": "/nfs/childes"}`).
    /// Clients reference the key in `JobSubmission.media_mapping`; the server
    /// resolves it to the filesystem root.  Allows stable logical names even
    /// when mount paths change.
    pub media_mappings:
        BTreeMap<batchalign_types::paths::MediaMappingKey, batchalign_types::paths::ServerPath>,
    /// Server log verbosity level: 0=warn (default), 1=info, 2=debug.
    /// Controls the tracing filter when the server starts in daemon mode.
    /// Equivalent to the number of `-v` flags on the CLI.
    /// Set to 1 in fleet server.yaml for production observability.
    pub verbose: u8,
    /// 3-letter ISO language code used when the client omits `lang`.
    /// Defaults to `"eng"`.
    pub default_lang: LanguageCode3,
    /// Operator override for the maximum number of jobs processed in
    /// parallel. `None` (the canonical post-migration form) means
    /// "use the recommendation for the resolved memory tier and the
    /// host's CPU count" (`EffectiveConfig::max_concurrent_jobs`, which
    /// `JobStore::new` reads through the host snapshot). The `zero_as_none`
    /// shim collapses pre-migration `max_concurrent_jobs: 0` to
    /// `None`; the field is unsigned, so the legacy sentinel has
    /// migrated to the type system.
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_concurrent_jobs: Option<u32>,
    /// TCP port for the HTTP server.
    ///
    /// A REQUEST, not the port the server ends up on: `0` asks the OS to
    /// choose, and the granted port is published in the server handshake
    /// rather than predicted from here. Default: 8000.
    pub port: super::PortRequest,
    /// Bind address for the HTTP server. Default: `"127.0.0.1"` (this machine
    /// only). The server has no authentication and accepts paths on its own
    /// filesystem, so serving other machines (`"0.0.0.0"` or an address) is an
    /// explicit choice for a trusted network.
    pub host: String,

    /// Operator override for the worker-side "skip GPU detection,
    /// force CPU-only inference" mode. `None` (the canonical post-
    /// migration form) means "let `EffectiveConfig::resolve` derive
    /// the value from `HostFacts`": today
    /// `recommend_force_cpu` returns `true` when the GPU is
    /// non-functional for batchalign (Apple Silicon MPS, no GPU,
    /// CUDA with `device_count == 0`) and `false` on functional
    /// CUDA hosts. The CLI `--force-cpu` switch is converted to
    /// `Some(true)` at the builder boundary; an operator can also
    /// set `force_cpu: false` in `server.yaml` to assert "use GPU
    /// even on a host where the recommendation would force CPU"
    /// (the validator may warn).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_cpu: Option<bool>,

    /// Explicit Apple-GPU opt-in. `Some(true)` lets engines use MPS
    /// (still CUDA > MPS > CPU, still fp32 dtypes, never the speaker
    /// stage). `None`/`Some(false)` keep the safe CPU default: MPS
    /// failures proved rare but catastrophic (Apr 2026 kernel
    /// deadlock), so bravery is opt-in per operator.
    pub allow_mps: Option<bool>,
    /// Operator override for the per-job worker-process cap. `None`
    /// (the canonical post-migration form) means "let
    /// `EffectiveConfig::max_workers_per_job(command)` derive the
    /// per-command value from `HostFacts`": today the recommendation
    /// formula matches the legacy `compute_job_workers` auto-tune
    /// logic. `Some(n)` applies uniformly across every command (the
    /// legacy single-knob shape). The `zero_as_none` shim collapses
    /// pre-migration `max_workers_per_job: 0` to `None`. Phase G2 of
    /// the host-facts migration removes the shim.
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_workers_per_job: Option<u32>,
    /// Number of days to retain completed/failed job metadata in SQLite
    /// before automatic purge. Must be >= 1; a smaller value is refused
    /// where `server.yaml` is read. Default: 7.
    pub job_ttl_days: JobTtlDays,
    /// Whether the CLI should auto-spawn a local daemon when no explicit
    /// `--server` is configured. Default: `true`.
    pub auto_daemon: bool,
    /// Operator override for the host-memory headroom (MB) the
    /// coordinator keeps free after worker-start and job-execution
    /// reservations. `None` (the canonical post-migration form) means
    /// "keep the fixed OS-protection floor", as
    /// `EffectiveConfig::memory_gate_mb` resolves it. The `zero_as_none` shim
    /// collapses pre-migration `memory_gate_mb: 0` (the legacy
    /// "disable host-memory checks" sentinel and the value used by
    /// `--sequential` mode) to `None`; setting an explicit small
    /// value like `MemoryMb(1)` still expresses "effectively disabled
    /// without skipping resolution".
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub memory_gate_mb: Option<MemoryMb>,
    /// Seconds between worker health checks. Default: 30. Never zero; a
    /// legacy `0`, which meant the default, is read as the default.
    #[serde(deserialize_with = "zero_as_default::<_, DEFAULT_WORKER_HEALTH_INTERVAL_S>")]
    pub worker_health_interval_s: PositiveSeconds,

    /// Maximum number of local worker/model startups allowed at once across all
    /// participating batchalign3 processes on the host. Default: 1.
    pub max_concurrent_worker_startups: WorkerStartupLimit,

    /// Operator override for the maximum Python worker processes per
    /// `(profile, lang, engine)` key. `None` takes the host-facts
    /// recommendation, which differs by profile (gpu = ram/16GB,
    /// stanza = min(ram/12GB, logical cores/7), io = 1); `Some(n)` applies `n` to every
    /// profile, as `EffectiveConfig::max_workers_per_key_by_profile`
    /// resolves it. The `zero_as_none` shim collapses pre-migration
    /// `max_workers_per_key: 0` to `None`.
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_workers_per_key: Option<u32>,

    /// Operator override for the hard ceiling on total workers across
    /// all `(profile, lang, engine)` keys. `None` (the canonical
    /// post-migration form) means "let `EffectiveConfig::resolve`
    /// derive the value from `HostFacts`": today
    /// `recommend_max_total_workers` returns
    /// `clamp(ram_total_mb / 6GB, 2, 32)`, with a fallback to 4 when
    /// `ram_total_mb` is zero. The `zero_as_none` shim collapses
    /// legacy `max_total_workers: 0` from pre-migration `server.yaml`
    /// files to `None` so deployed configs continue to mean "auto".
    /// Phase G2 of the host-facts migration removes the shim once
    /// every fleet `server.yaml` has been re-rendered.
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_total_workers: Option<u32>,

    /// How long, in seconds, a starting worker may go without reporting
    /// progress that advanced (a download growing, a load phase reached)
    /// before it is retired as stalled. A stall window, not a limit on the
    /// whole startup: a worker downloading for twenty minutes is fine while
    /// it reports growth. Default: 300. Never zero.
    pub worker_startup_stall_s: PositiveSeconds,

    /// Largest HTTP request body this server accepts, in mebibytes; reported
    /// on `/health` so a content client can split its submission to fit.
    /// Default: 512. Never zero: a configured `0` is refused when the
    /// configuration is read.
    pub max_body_bytes_mb: RequestBodyLimitMb,

    /// Seconds to wait for host-memory reservations to fit before rejecting or
    /// deferring a job. Default: 120. Never zero: a configured `0` is refused
    /// when the configuration is read.
    pub memory_gate_timeout_s: PositiveSeconds,

    /// Seconds between host-memory reservation polling checks. Default: 5.
    pub memory_gate_poll_s: MemoryGatePollSeconds,

    /// Low-memory warning threshold in MB. Default: 4096.
    pub memory_warning_mb: MemoryMb,

    /// Operator override for the GPU worker's in-process dispatch
    /// concurrency. `None` (the canonical post-migration form) means
    /// "let `EffectiveConfig::resolve` derive the value from
    /// `HostFacts`": today that yields `4` on CUDA-functional hosts
    /// and `1` on hosts where the GPU is non-functional (Apple Silicon
    /// MPS, no GPU). The `zero_as_none` shim collapses legacy
    /// `gpu_thread_pool_size: 0` from pre-migration `server.yaml`
    /// files to `None` so deployed configs continue to mean "auto".
    /// Phase G2 of the host-facts migration removes the shim once
    /// every fleet `server.yaml` has been re-rendered.
    #[serde(
        deserialize_with = "zero_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub gpu_thread_pool_size: Option<u32>,

    /// How long a locally-dispatched lease lives without renewal before it
    /// is considered orphaned; written as `local_lease_ttl_s` (whole seconds,
    /// default 300) and refused unless longer than the lease heartbeat.
    #[serde(rename = "local_lease_ttl_s")]
    pub local_lease_ttl: LeaseTtl,

    /// Override, in seconds, of the transport ceiling for audio-heavy worker
    /// tasks (ASR, FA, speaker). Absent: the built-in ceiling (1800 for FA
    /// and speaker; ASR's scales with the audio and an override can only
    /// raise it). Increase for very long recordings. A legacy `0`, which
    /// meant "absent", is read as absent.
    #[serde(
        deserialize_with = "zero_as_no_override",
        skip_serializing_if = "Option::is_none"
    )]
    pub audio_task_timeout_s: Option<PositiveSeconds>,

    /// Override, in seconds, of the transport ceiling for lightweight
    /// analysis tasks (`OpenSMILE`, AVQI). Absent: 120. A legacy `0` is read as
    /// absent.
    #[serde(
        deserialize_with = "zero_as_no_override",
        skip_serializing_if = "Option::is_none"
    )]
    pub analysis_task_timeout_s: Option<PositiveSeconds>,

    /// How long, in seconds, an on-demand model load (`ensure_task`) may go
    /// without reporting progress that advanced before its worker is retired
    /// as stalled. A stall window, not a limit on the load: a first download
    /// takes as long as it takes while it reports growth. Default: 120. Never
    /// zero.
    pub ensure_task_stall_s: PositiveSeconds,

    /// Path to the worker registry file for discovering pre-started TCP
    /// workers. Absent: `workers.json` in the state directory. A legacy empty
    /// string, which meant "absent", is read as absent.
    #[serde(
        deserialize_with = "empty_path_as_none",
        skip_serializing_if = "Option::is_none"
    )]
    pub worker_registry_path: Option<std::path::PathBuf>,

    /// Override the auto-detected memory tier. When absent, the tier is
    /// detected from total system RAM. This overrides all tier-derived
    /// defaults (headroom, startup reservations, idle timeout, max workers)
    /// unless those fields are also explicitly set.
    pub memory_tier: Option<crate::types::runtime::MemoryTierKind>,

    /// Override GPU worker startup reservation (MB).
    ///
    /// `None` (or YAML `0`, via the `zero_as_none` shim) → use the
    /// resolved tier's default. `Some(value)` overrides unconditionally.
    /// The shim preserves wire-format compatibility with operators who
    /// have `gpu_startup_mb: 0` in `server.yaml` from before the type
    /// migration; the `0`-sentinel pattern is no longer expressible
    /// in-code (per `~/.claude/CLAUDE.md` "no sentinel values").
    #[serde(deserialize_with = "zero_as_none")]
    pub gpu_startup_mb: Option<MemoryMb>,

    /// Override Stanza worker startup reservation (MB). See
    /// [`Self::gpu_startup_mb`] for the `None`/`Some` semantics.
    #[serde(deserialize_with = "zero_as_none")]
    pub stanza_startup_mb: Option<MemoryMb>,

    /// Override IO worker startup reservation (MB). See
    /// [`Self::gpu_startup_mb`] for the `None`/`Some` semantics.
    #[serde(deserialize_with = "zero_as_none")]
    pub io_startup_mb: Option<MemoryMb>,

    /// Fleet server target for automatic remote execution routing.
    ///
    /// When present and non-empty, the local daemon auto-routes jobs:
    /// - Media already visible on the fleet server (NFS) → submit directly
    /// - Media only local → stage via rsync, execute remotely, copy back
    /// - Fleet server unreachable → fall back to local execution
    ///
    /// When absent or empty (the default for external `uv tool install`
    /// users), all jobs execute locally. No network probing, no SSH
    /// attempts, no fleet behavior.
    ///
    /// Deployed by Ansible to fleet machines only.
    pub fleet_target: Option<FleetTarget>,
}

/// Fleet server connection details.
///
/// Tells the local daemon how to reach the fleet's primary compute
/// server for automatic job routing. Deployed by Ansible, external
/// users never see this.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FleetTarget {
    /// HTTP URL of the batchalign server (e.g. `"http://your-server:8001"`).
    pub url: String,
    /// SSH host for rsync file transfer (e.g. `"your-server"`).
    pub ssh_host: String,
    /// SSH user for rsync file transfer (e.g. `"operator"`).
    pub ssh_user: String,
    /// Base directory on the remote host for staged job scratch space.
    pub scratch_base: String,
}

// ---------------------------------------------------------------------------
// Default values, read by `impl Default` (and so by serde for a missing field)
// ---------------------------------------------------------------------------

pub(crate) fn default_host() -> String {
    "127.0.0.1".to_string()
}

pub(crate) const fn default_job_ttl_days() -> JobTtlDays {
    JobTtlDays::literal::<7>()
}

/// Default seconds between worker health checks.
pub(crate) const DEFAULT_WORKER_HEALTH_INTERVAL_S: u64 = 30;

/// Default startup stall window, seconds (`worker_startup_stall_s`).
pub(crate) const DEFAULT_WORKER_STARTUP_STALL_S: u64 = 300;

/// Default on-demand load stall window, seconds (`ensure_task_stall_s`).
pub(crate) const DEFAULT_ENSURE_TASK_STALL_S: u64 = 120;

pub(crate) const fn default_worker_health_interval_s() -> PositiveSeconds {
    PositiveSeconds::literal::<DEFAULT_WORKER_HEALTH_INTERVAL_S>()
}

pub(crate) const fn default_max_concurrent_worker_startups() -> WorkerStartupLimit {
    WorkerStartupLimit::literal::<1>()
}

pub(crate) const fn default_worker_startup_stall_s() -> PositiveSeconds {
    PositiveSeconds::literal::<DEFAULT_WORKER_STARTUP_STALL_S>()
}

pub(crate) const fn default_ensure_task_stall_s() -> PositiveSeconds {
    PositiveSeconds::literal::<DEFAULT_ENSURE_TASK_STALL_S>()
}

pub(crate) const fn default_max_body_bytes_mb() -> RequestBodyLimitMb {
    // 500 files of CHAT text from large corpora (e.g. childes-eng-uk,
    // childes-other) routinely exceed 100 MB when the CLI ships content
    // (`paths_mode=false`). 512 MB is the observed ceiling for a
    // 500-file chunk plus headroom; `server.yaml`'s `max_body_bytes_mb`
    // still overrides if a deployment needs a different ceiling.
    RequestBodyLimitMb::literal::<512>()
}

pub(crate) const fn default_memory_gate_timeout_s() -> PositiveSeconds {
    PositiveSeconds::literal::<120>()
}

pub(crate) const fn default_memory_gate_poll_s() -> MemoryGatePollSeconds {
    MemoryGatePollSeconds::literal::<5>()
}

pub(crate) const fn default_memory_warning_mb() -> MemoryMb {
    MemoryMb(4096)
}

pub(crate) const fn default_local_lease_ttl() -> LeaseTtl {
    LeaseTtl::DEFAULT
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            verbose: 0,
            media_roots: Vec::new(),
            paths_mode_roots: Vec::new(),
            media_mappings: BTreeMap::new(),
            default_lang: LanguageCode3::eng(),
            max_concurrent_jobs: None,
            port: super::PortRequest::default(),
            host: default_host(),
            force_cpu: None,
            allow_mps: None,
            max_workers_per_job: None,
            job_ttl_days: default_job_ttl_days(),
            auto_daemon: true,
            memory_gate_mb: None,
            worker_health_interval_s: default_worker_health_interval_s(),
            max_concurrent_worker_startups: default_max_concurrent_worker_startups(),
            max_workers_per_key: None,
            max_total_workers: None,
            worker_startup_stall_s: default_worker_startup_stall_s(),
            max_body_bytes_mb: default_max_body_bytes_mb(),
            memory_gate_timeout_s: default_memory_gate_timeout_s(),
            memory_gate_poll_s: default_memory_gate_poll_s(),
            memory_warning_mb: default_memory_warning_mb(),
            gpu_thread_pool_size: None,
            local_lease_ttl: default_local_lease_ttl(),
            audio_task_timeout_s: None,
            analysis_task_timeout_s: None,
            ensure_task_stall_s: default_ensure_task_stall_s(),
            worker_registry_path: None,
            memory_tier: None,
            gpu_startup_mb: None,
            stanza_startup_mb: None,
            io_startup_mb: None,
            fleet_target: None,
        }
    }
}

impl ServerConfig {
    /// How long a starting worker may go without advancing: the one
    /// boundary from `worker_startup_stall_s` to its type.
    #[must_use]
    pub const fn worker_startup_stall(&self) -> crate::worker::LoadingStall {
        crate::worker::LoadingStall::new(self.worker_startup_stall_s)
    }

    /// How long an on-demand load may go without advancing: the one
    /// boundary from `ensure_task_stall_s` to its type.
    #[must_use]
    pub const fn ensure_task_stall(&self) -> crate::worker::LoadingStall {
        crate::worker::LoadingStall::new(self.ensure_task_stall_s)
    }

    /// The operator's transport-ceiling overrides, as the worker layer reads
    /// them.
    #[must_use]
    pub const fn task_timeouts(&self) -> TaskTimeoutOverrides {
        TaskTimeoutOverrides {
            audio: self.audio_task_timeout_s,
            analysis: self.analysis_task_timeout_s,
        }
    }
}
