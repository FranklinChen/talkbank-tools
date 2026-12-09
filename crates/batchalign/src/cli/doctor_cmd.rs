//! `batchalign3 doctor`: pre-flight diagnostic for the worker pipeline.
//!
//! Starts the worker a morphotag job would start, sends it known inputs the
//! way a job does, and admits the reply with the job's own decoder. Catches
//! machine-specific issues (stale models, missing processors, MWT quirks)
//! before they become production failures.

use crate::cli::args::{DoctorArgs, Knob};
use crate::cli::error::CliError;
use crate::cli::python::resolve_python_executable;

use crate::config::{self, RuntimeLayout};
use crate::host_facts::{
    self, EffectiveConfig, HostFacts, HostFactsSource, PerProfile, RealHostFactsSource, Resolved,
    ValueSource,
};

use crate::media::tools::MediaTool;
use std::process::{Command, Stdio};
use std::time::Instant;

/// Result of a single diagnostic check.
#[derive(Debug, serde::Serialize)]
struct CheckResult {
    name: String,
    status: CheckStatus,
    detail: String,
    /// How long the check took; `None` for a check that is a reading rather
    /// than a timed probe (memory, the config load), shown as untimed and
    /// written as `null`, never as a measured `0`.
    duration_ms: Option<u64>,
}

/// Outcome of a diagnostic check.
#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum CheckStatus {
    Pass,
    Fail,
    /// Reserved for checks that are not applicable to the current environment.
    #[allow(dead_code)]
    Skip,
}

impl std::fmt::Display for CheckStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pass => write!(f, "PASS"),
            Self::Fail => write!(f, "FAIL"),
            Self::Skip => write!(f, "SKIP"),
        }
    }
}

/// Aggregated host-facts view for doctor output.
///
/// Bundles the raw [`HostFacts`] snapshot, the resolved
/// [`EffectiveConfig`] knobs that will govern this host's runtime,
/// and any validation findings. Serialized verbatim under the
/// `host_facts` key in JSON mode; rendered as a section in human
/// mode. The schema is the operator's contract for `--format json`,
/// so adding fields is backwards-compatible but renaming or
/// removing them is not.
#[derive(Debug, serde::Serialize)]
struct HostFactsReport {
    detected: HostFacts,
    effective: EffectiveConfigSummary,
    validation: ValidationReport,
}

/// JSON-friendly summary of the resolved config knobs. The flat
/// scalar fields (`gpu_thread_pool_size`, `force_cpu`, …) project
/// [`EffectiveConfig`]'s resolved values; the `audit` sibling adds
/// per-knob `recommendation` + `operator_override` + `redundant`
/// detail so operators can identify `server.yaml` overrides that are
/// no-ops relative to the host-facts recommendation
/// (`redundant: true` entries are deletion candidates). Both are read
/// from the one [`EffectiveConfig`], so the audit describes the
/// resolution the server runs with.
#[derive(Debug, serde::Serialize)]
struct EffectiveConfigSummary {
    gpu_thread_pool_size: u32,
    force_cpu: bool,
    max_total_workers: u32,
    max_concurrent_jobs: u32,
    memory_gate_mb: crate::api::MemoryMb,
    max_workers_per_key_gpu: u32,
    max_workers_per_key_stanza: u32,
    max_workers_per_key_io: u32,
    /// Per-knob recommendation/override/redundancy detail. Used by
    /// operators auditing whether each `server.yaml` override is
    /// still load-bearing relative to the live host-facts
    /// recommendation.
    audit: ConfigAudit,
}

impl EffectiveConfigSummary {
    /// Project the resolved [`EffectiveConfig`]: each knob's value in
    /// force, and its audit.
    fn from_effective(e: &EffectiveConfig) -> Self {
        let per_key = e.max_workers_per_key_by_profile.value();
        Self {
            gpu_thread_pool_size: e.gpu_thread_pool_size.value(),
            force_cpu: e.force_cpu.value(),
            max_total_workers: e.max_total_workers.value(),
            max_concurrent_jobs: e.max_concurrent_jobs.value(),
            memory_gate_mb: e.memory_gate_mb.value(),
            max_workers_per_key_gpu: per_key.gpu,
            max_workers_per_key_stanza: per_key.stanza,
            max_workers_per_key_io: per_key.io,
            audit: ConfigAudit::of(e),
        }
    }
}

/// The wire form of one [`Resolved`] knob: the value in force, the
/// recommendation, the override, and whether the override is redundant
/// (equal to the recommendation, so deleting it from `server.yaml` or
/// `fleet-inventory.yml` changes nothing). Built only from a `Resolved`,
/// so its four fields cannot disagree with the resolution.
#[derive(Debug, serde::Serialize)]
struct KnobAudit<T: serde::Serialize> {
    effective: T,
    recommended: T,
    /// `None` when the operator did not override this knob.
    #[serde(rename = "override")]
    operator_override: Option<T>,
    redundant: bool,
}

impl<T: Copy + PartialEq + serde::Serialize> KnobAudit<T> {
    fn of(knob: Resolved<T>) -> Self {
        Self {
            effective: knob.value(),
            recommended: knob.recommended(),
            operator_override: knob.operator_override(),
            redundant: knob.redundant(),
        }
    }
}

impl KnobAudit<u32> {
    /// `max_workers_per_key` resolves to one count per worker profile, but
    /// its audit keeps the scalar wire shape: the GPU profile's count is the
    /// comparison point, and `redundant` is the whole resolution's, true only
    /// when the uniform override equals all three recommendations.
    fn per_key(knob: Resolved<PerProfile<u32>>) -> Self {
        Self {
            effective: knob.value().gpu,
            recommended: knob.recommended().gpu,
            operator_override: knob.operator_override().map(|counts| counts.gpu),
            redundant: knob.redundant(),
        }
    }
}

/// Per-knob audit bundle. Field names mirror the flat
/// `EffectiveConfigSummary` knobs so a JSON consumer can navigate
/// directly from `effective.<knob>` to `effective.audit.<knob>` for
/// the override-vs-recommendation detail.
#[derive(Debug, serde::Serialize)]
struct ConfigAudit {
    gpu_thread_pool_size: KnobAudit<u32>,
    force_cpu: KnobAudit<bool>,
    max_total_workers: KnobAudit<u32>,
    max_concurrent_jobs: KnobAudit<u32>,
    memory_gate_mb: KnobAudit<crate::api::MemoryMb>,
    max_workers_per_key: KnobAudit<u32>,
}

impl ConfigAudit {
    fn of(e: &EffectiveConfig) -> Self {
        Self {
            gpu_thread_pool_size: KnobAudit::of(e.gpu_thread_pool_size),
            force_cpu: KnobAudit::of(e.force_cpu),
            max_total_workers: KnobAudit::of(e.max_total_workers),
            max_concurrent_jobs: KnobAudit::of(e.max_concurrent_jobs),
            memory_gate_mb: KnobAudit::of(e.memory_gate_mb),
            max_workers_per_key: KnobAudit::per_key(e.max_workers_per_key_by_profile),
        }
    }

    /// Whether the operator's override of `knob` is redundant.
    const fn redundant(&self, knob: Knob) -> bool {
        match knob {
            Knob::GpuThreadPoolSize => self.gpu_thread_pool_size.redundant,
            Knob::ForceCpu => self.force_cpu.redundant,
            Knob::MaxTotalWorkers => self.max_total_workers.redundant,
            Knob::MaxConcurrentJobs => self.max_concurrent_jobs.redundant,
            Knob::MaxWorkersPerKey => self.max_workers_per_key.redundant,
            Knob::MemoryGateMb => self.memory_gate_mb.redundant,
        }
    }

    /// Names of knobs whose operator override is redundant, i.e.
    /// equals the recommendation and could be deleted from
    /// `server.yaml` without behavior change.
    fn redundant_knob_names(&self) -> Vec<&'static str> {
        Knob::ALL
            .iter()
            .copied()
            .filter(|knob| self.redundant(*knob))
            .map(Knob::name)
            .collect()
    }
}

/// The typed validation, serialized as the `--format json` contract:
/// `{"warnings": [..], "errors": [..]}`, each finding rendered as its rich
/// `Display` string so the consumer doesn't have to know the variant tag
/// layout. `errors` is empty when startup is admitted. The strings exist
/// only on the wire; doctor's own decisions read the verdict.
#[derive(Debug)]
struct ValidationReport(host_facts::ConfigValidation);

impl serde::Serialize for ValidationReport {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Wire {
            warnings: Vec<String>,
            errors: Vec<String>,
        }
        let errors = match &self.0.verdict {
            host_facts::StartupVerdict::Admitted => Vec::new(),
            host_facts::StartupVerdict::Refused(error) => vec![error.to_string()],
        };
        Wire {
            warnings: self.0.warnings.iter().map(ToString::to_string).collect(),
            errors,
        }
        .serialize(serializer)
    }
}

/// Whether `doctor --check` treats warnings as fatal (`--warnings-as-errors`,
/// the CI-gate posture for zero-warning deployments) or as advice (the
/// default: the operator may have overridden a recommendation on purpose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WarningPolicy {
    Advisory,
    Fatal,
}

impl WarningPolicy {
    const fn from_flag(warnings_as_errors: bool) -> Self {
        if warnings_as_errors {
            Self::Fatal
        } else {
            Self::Advisory
        }
    }
}

/// What `doctor --check` concludes from one validation under one policy:
/// the message it prints and its exit status both follow from this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckOutcome {
    /// Startup would be refused.
    Refused,
    /// Warnings, made fatal by the policy.
    WarningsFatal,
    /// Warnings, advisory.
    Warned,
    /// No findings.
    Clean,
}

impl CheckOutcome {
    const fn of(validation: &host_facts::ConfigValidation, policy: WarningPolicy) -> Self {
        match (&validation.verdict, validation.warnings.is_empty(), policy) {
            (host_facts::StartupVerdict::Refused(_), _, _) => Self::Refused,
            (host_facts::StartupVerdict::Admitted, true, _) => Self::Clean,
            (host_facts::StartupVerdict::Admitted, false, WarningPolicy::Fatal) => {
                Self::WarningsFatal
            }
            (host_facts::StartupVerdict::Admitted, false, WarningPolicy::Advisory) => Self::Warned,
        }
    }

    const fn summary(self) -> &'static str {
        match self {
            Self::Refused => {
                "Validation found errors. Resolve the configurations above before deploying."
            }
            Self::WarningsFatal => {
                "Validation passed with warnings; --warnings-as-errors is set, so they are fatal."
            }
            Self::Warned => {
                "Validation passed with warnings. The deployment is safe but not optimal."
            }
            Self::Clean => "Validation passed cleanly.",
        }
    }

    fn exit(self) -> Result<(), CliError> {
        match self {
            Self::Refused => Err(CliError::InvalidArgument(
                "host-facts validation found errors".into(),
            )),
            Self::WarningsFatal => Err(CliError::InvalidArgument(
                "host-facts validation found warnings (--warnings-as-errors)".into(),
            )),
            Self::Warned | Self::Clean => Ok(()),
        }
    }
}

/// Run the doctor command.
pub async fn run(args: &DoctorArgs) -> Result<(), CliError> {
    let mut results: Vec<CheckResult> = Vec::new();

    // `--explain <knob>` traces why one resolved value is what it is
    // (operator override vs. recommendation rule). Implies `--check`
    //: never spawns a worker, never runs the model pipeline.
    if let Some(knob) = args.explain {
        return run_explain(knob, &args.format);
    }

    // `--check` skips the worker-pipeline phase entirely (no Python
    // spawn, no model load); only host-facts inspection runs. Useful
    // for fast config-sanity verification.
    if args.check {
        return run_host_facts_only(
            &args.format,
            WarningPolicy::from_flag(args.warnings_as_errors),
        );
    }

    let python = args
        .python
        .clone()
        .unwrap_or_else(resolve_python_executable);

    // --- Check 1: Python availability ---
    let start = Instant::now();
    let python_check = Command::new(&python)
        .args(["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"])
        .output();

    record(
        &mut results,
        "python",
        start,
        match python_check {
            Ok(output) if output.status.success() => {
                let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
                Ok(format!("{python} -> Python {version}"))
            }
            Ok(output) => Err(format!(
                "Python exited with {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )),
            Err(e) => Err(format!("Cannot spawn {python}: {e}")),
        },
    );

    // --- Check 2: Worker module importable ---
    let start = Instant::now();
    // Isolated as a real worker is, so this checks the import a worker does.
    let import_check = crate::worker::python::isolated_python(&python)
        .args(["-c", "from batchalign.worker import main; print('ok')"])
        .output();

    record(
        &mut results,
        "worker_import",
        start,
        match import_check {
            Ok(output) if output.status.success() => Ok("batchalign.worker importable".to_owned()),
            Ok(output) => Err(format!(
                "Import failed: {}",
                String::from_utf8_lossy(&output.stderr)
                    .trim()
                    .chars()
                    .take(200)
                    .collect::<String>()
            )),
            Err(e) => Err(format!("Cannot spawn: {e}")),
        },
    );

    let start = Instant::now();
    record(&mut results, "ffmpeg", start, check_ffmpeg());

    let start = Instant::now();
    record(
        &mut results,
        "media_decode",
        start,
        check_media_decode(&python)
            .map(|capability| {
                format!(
                    "decoded {} frames at {} Hz",
                    capability.frames, capability.sample_rate
                )
            })
            .map_err(|fault| fault.explain()),
    );

    // --- Checks 3 and 4: the morphotag worker, launched and asked through
    // the pool's own path (see "Why doctor owns no worker client") ---
    // A malformed server.yaml is a failed check, not a silent default: the
    // worker checks and the host-facts report then use the defaults, and the
    // `server_config` row (recorded below, in its usual place) says so.
    let (config, config_check) = match load_doctor_server_config() {
        Ok(config) => (
            config,
            CheckResult {
                name: "server_config".into(),
                status: CheckStatus::Pass,
                detail: "server.yaml reads (or is absent: defaults)".into(),
                duration_ms: None,
            },
        ),
        Err(error) => (
            crate::config::ServerConfig::default(),
            CheckResult {
                name: "server_config".into(),
                status: CheckStatus::Fail,
                detail: format!(
                    "{error}; the worker checks and host-facts report use the defaults"
                ),
                duration_ms: None,
            },
        ),
    };
    let launch = doctor_worker_pool(&config, &python)
        .and_then(|pool| prepare_smoke_probe(&args.lang).map(|probe| (pool, probe)));

    let start = Instant::now();
    let echo_check = match &launch {
        Ok((pool, probe)) => check_worker_ready(pool, probe).await,
        Err(reason) => Err(reason.clone()),
    };
    record(&mut results, "worker_ready_echo", start, echo_check);

    // Loads the Stanza model, and so waits for host memory as a job would.
    let start = Instant::now();
    let morpho_check = match launch {
        Ok((pool, probe)) => check_morphosyntax(&pool, probe).await,
        Err(reason) => Err(reason),
    };
    record(&mut results, "morphosyntax_smoke", start, morpho_check);

    // --- Check 5: Memory ---
    let memory_reading = crate::host_memory::read_system_memory()
        .map(|memory| (memory.total_mb, memory.available_mb));
    results.push(match memory_reading {
        Ok((total, available)) => CheckResult {
            name: "memory".into(),
            status: if available.0 >= 4096 {
                CheckStatus::Pass
            } else {
                CheckStatus::Fail
            },
            detail: format!("{} MB available / {} MB total", available.0, total.0),
            duration_ms: None,
        },
        Err(error) => CheckResult {
            name: "memory".into(),
            status: CheckStatus::Fail,
            detail: error.to_string(),
            duration_ms: None,
        },
    });

    // --- Server config ---
    results.push(config_check);

    // --- Host-facts report ---
    let host_facts_report = build_host_facts_report(&config)?;

    // --- Output ---
    let any_fail = results
        .iter()
        .any(|r| matches!(r.status, CheckStatus::Fail));
    let any_validation_error = matches!(
        host_facts_report.validation.0.verdict,
        host_facts::StartupVerdict::Refused(_)
    );

    match args.format {
        crate::cli::args::DoctorFormat::Human => {
            for r in &results {
                let icon = match r.status {
                    CheckStatus::Pass => "\u{2713}",
                    CheckStatus::Fail => "\u{2717}",
                    CheckStatus::Skip => "-",
                };
                let timing = match r.duration_ms {
                    Some(ms) => format!(" ({ms} ms)"),
                    None => String::new(),
                };
                eprintln!(
                    "  {icon} [{:>4}] {:25} {}{timing}",
                    r.status, r.name, r.detail
                );
            }
            print_host_facts_human(&host_facts_report);
            if any_fail || any_validation_error {
                eprintln!(
                    "\nSome checks FAILED. Fix the issues above before using this machine for production."
                );
            } else {
                eprintln!("\nAll checks passed.");
            }
        }
        crate::cli::args::DoctorFormat::Json => {
            // Compose a single object so JSON consumers parse one
            // payload instead of two arrays from stdout.
            let payload = serde_json::json!({
                "checks": results,
                "host_facts": host_facts_report,
            });
            let json = serde_json::to_string_pretty(&payload).map_err(|e| {
                CliError::InvalidArgument(format!("JSON serialization failed: {e}"))
            })?;
            println!("{json}");
        }
    }

    if any_fail || any_validation_error {
        Err(CliError::InvalidArgument("doctor checks failed".into()))
    } else {
        Ok(())
    }
}

/// Run host-facts inspection only (the `--check` path). Skips the
/// Python worker-pipeline phase entirely. The exit policy is
/// [`CheckOutcome`]'s.
fn run_host_facts_only(
    format: &crate::cli::args::DoctorFormat,
    policy: WarningPolicy,
) -> Result<(), CliError> {
    let report = build_host_facts_report(&load_doctor_server_config()?)?;
    let outcome = CheckOutcome::of(&report.validation.0, policy);
    match format {
        crate::cli::args::DoctorFormat::Human => {
            print_host_facts_human(&report);
            eprintln!("\n{}", outcome.summary());
        }
        crate::cli::args::DoctorFormat::Json => {
            let json = serde_json::to_string_pretty(&report).map_err(|e| {
                CliError::InvalidArgument(format!("JSON serialization failed: {e}"))
            })?;
            println!("{json}");
        }
    }
    outcome.exit()
}

/// Trace why one knob's resolved value is what it is.
///
/// Resolves the deployed [`ServerConfig`] against the detected
/// [`HostFacts`] once, explains one knob of that resolution, and
/// renders it in the requested format.
fn run_explain(knob: Knob, format: &crate::cli::args::DoctorFormat) -> Result<(), CliError> {
    let config = load_doctor_server_config()?;
    let effective = EffectiveConfig::for_config(&config, RealHostFactsSource.detect()?);
    let explanation = explain_knob(knob, &effective);
    match format {
        crate::cli::args::DoctorFormat::Human => print_explanation_human(&explanation),
        crate::cli::args::DoctorFormat::Json => {
            let json = serde_json::to_string_pretty(&explanation).map_err(|e| {
                CliError::InvalidArgument(format!("JSON serialization failed: {e}"))
            })?;
            println!("{json}");
        }
    }
    Ok(())
}

/// Per-knob explanation rendered by `--explain`. The string fields
/// (`rule`, `facts_used`) are pre-rendered narrative; JSON consumers
/// receive the same human-readable text under stable keys.
#[derive(Debug, serde::Serialize)]
struct KnobExplanation {
    knob: &'static str,
    resolved_value: String,
    source: ValueSource,
    /// Always populated. When `source = OperatorOverride`, this is
    /// what the recommendation *would have* returned, useful for
    /// "is my override still needed?" reasoning.
    recommendation: String,
    /// Narrative description of the recommendation rule (e.g.,
    /// "1 when GPU is non-functional, 4 otherwise").
    rule: &'static str,
    /// Narrative description of the facts that drove the
    /// recommendation (e.g., "gpu = `AppleMps` { ... }, `ram_total_mb`
    /// = 65536").
    facts_used: String,
}

impl KnobExplanation {
    /// Explain one scalar knob from its resolution and its narrative.
    fn scalar<T: Copy + PartialEq + std::fmt::Display>(
        knob: Knob,
        resolved: Resolved<T>,
        rule: &'static str,
        facts_used: String,
    ) -> Self {
        Self {
            knob: knob.name(),
            resolved_value: resolved.value().to_string(),
            source: resolved.source(),
            recommendation: resolved.recommended().to_string(),
            rule,
            facts_used,
        }
    }
}

/// Explain one knob of the resolution `effective`: its value, where the
/// value came from, and the recommendation rule and facts behind it.
fn explain_knob(knob: Knob, effective: &EffectiveConfig) -> KnobExplanation {
    let host = effective.host();
    let facts = host.facts();
    match knob {
        Knob::GpuThreadPoolSize => KnobExplanation::scalar(
            knob,
            effective.gpu_thread_pool_size,
            "1 when GPU is non-functional for batchalign \
             (Apple Silicon MPS, no GPU, CUDA with device_count=0); \
             4 otherwise",
            format!("gpu = {:?}", facts.gpu),
        ),
        Knob::ForceCpu => KnobExplanation::scalar(
            knob,
            effective.force_cpu,
            "true when GPU is non-functional for batchalign; false otherwise. \
             The CLI `--force-cpu` switch sets `Some(true)` at the builder \
             boundary; server.yaml can express either Some(true) or Some(false).",
            format!("gpu = {:?}", facts.gpu),
        ),
        Knob::MaxTotalWorkers => KnobExplanation::scalar(
            knob,
            effective.max_total_workers,
            "clamp(ram_total_mb / 6 GB, 2, 32); fallback 4 when ram_total_mb = 0",
            format!("ram_total_mb = {}", facts.ram_total_mb),
        ),
        Knob::MaxConcurrentJobs => KnobExplanation::scalar(
            knob,
            effective.max_concurrent_jobs,
            "tier-and-CPU-bounded job concurrency (see \
             recommend_max_concurrent_jobs in host_facts/recommendations.rs)",
            format!(
                "memory tier = {:?}, ram_total_mb = {}, cpu_logical_count = {}",
                host.tier().kind,
                facts.ram_total_mb,
                facts.cpu_logical_count
            ),
        ),
        Knob::MaxWorkersPerKey => KnobExplanation::scalar(
            knob,
            effective.max_workers_per_key_by_profile,
            "per-profile workers that fit: gpu = ram/16GB clamped \
             to [1,8]; stanza = min(ram/12GB, logical cores/7) \
             clamped to [1,8]; io = 1 (flat). The single \
             server.yaml value applies uniformly across profiles.",
            format!(
                "ram_total_mb = {}, cpu_logical_count = {}",
                facts.ram_total_mb, facts.cpu_logical_count
            ),
        ),
        Knob::MemoryGateMb => KnobExplanation::scalar(
            knob,
            effective.memory_gate_mb,
            "operator override if set, otherwise the fixed OS-protection \
             floor the worker-pool admission gate enforces; neither the \
             host facts nor the memory tier change it",
            "none: the floor is the same on every host".to_owned(),
        ),
    }
}

/// Render an explanation for human consumption.
fn print_explanation_human(e: &KnobExplanation) {
    eprintln!("\n{}: {}", e.knob, e.resolved_value);
    let source = match e.source {
        ValueSource::OperatorOverride => "operator override (server.yaml)",
        ValueSource::Recommendation => "host-facts recommendation",
    };
    eprintln!("  source:         {source}");
    if matches!(e.source, ValueSource::OperatorOverride) {
        eprintln!(
            "  recommended:    {} (would apply if no override)",
            e.recommendation
        );
    }
    eprintln!("  rule:           {}", e.rule);
    eprintln!("  facts:          {}", e.facts_used);
}

/// Production entry point: loads the deployed `server.yaml` and
/// detects facts via [`RealHostFactsSource`], then delegates to the
/// pure [`build_host_facts_report_from`] for the actual assembly.
fn build_host_facts_report(
    config: &crate::config::ServerConfig,
) -> Result<HostFactsReport, crate::host_memory::HostUnreadable> {
    build_host_facts_report_from(config, &RealHostFactsSource)
}

/// Pure assembly: bundles a [`HostFacts`] snapshot, the resolved
/// [`EffectiveConfig`], and the validation report into one
/// [`HostFactsReport`]. Both inputs are injected so tests can drive
/// the renderer with a [`host_facts::MockHostFactsSource`] and a
/// synthesized [`ServerConfig`], producing deterministic output.
fn build_host_facts_report_from(
    config: &crate::config::ServerConfig,
    source: &dyn HostFactsSource,
) -> Result<HostFactsReport, crate::host_memory::HostUnreadable> {
    let detected = source.detect()?;
    let effective = EffectiveConfig::for_config(config, detected.clone());
    let validation = host_facts::validate(&effective);
    let summary = EffectiveConfigSummary::from_effective(&effective);
    Ok(HostFactsReport {
        detected,
        effective: summary,
        validation: ValidationReport(validation),
    })
}

/// Best-effort load of the deployed `server.yaml` for validation. A
/// missing config is the default config (a fresh checkout); an unreadable
/// or malformed one is returned as the error it is, for the caller to
/// report.
fn load_doctor_server_config() -> Result<crate::config::ServerConfig, crate::config::ConfigError> {
    let layout = RuntimeLayout::from_env();
    config::load_config_from_layout(&layout, None)
}

/// The pool configuration a direct morphotag run on this host would use,
/// with doctor's interpreter. A malformed `server.yaml` is reported by the
/// `server_config` check; the worker checks then run on the defaults, as the
/// host-facts report does.
fn doctor_worker_pool(
    config: &crate::config::ServerConfig,
    python: &str,
) -> Result<crate::worker::pool::PoolConfig, String> {
    let host = crate::host_facts::HostSnapshot::read(config)
        .map_err(|e| format!("Cannot read this host's facts: {e}"))?;
    let layout = RuntimeLayout::from_env();
    Ok(crate::cli::dispatch::build_local_pool_config(
        config,
        &host,
        layout.state_dir(),
        crate::cli::dispatch::WorkerLaunch {
            python_path: python.to_owned(),
            ..crate::cli::dispatch::WorkerLaunch::direct()
        },
    ))
}

/// Render the host-facts section in human-readable form.
///
/// Format intentionally avoids fancy boxes/colors so the output
/// composes cleanly with the existing check rows above it.
fn print_host_facts_human(report: &HostFactsReport) {
    let f = &report.detected;
    eprintln!("\nHost facts (snapshot at startup):");
    eprintln!(
        "  os/arch:           {:?}/{:?} ({} logical cores, {} physical)",
        f.os, f.arch, f.cpu_logical_count, f.cpu_physical_count
    );
    eprintln!(
        "  ram:               {} MB total, {} MB available",
        f.ram_total_mb, f.ram_available_mb
    );
    eprintln!("  gpu:               {:?}", f.gpu);
    if !f.detection_warnings.is_empty() {
        eprintln!("  detect warnings:   {:?}", f.detection_warnings);
    }

    let e = &report.effective;
    eprintln!("\nEffective config (after operator-override + recommendation merge):");
    eprintln!("  gpu_thread_pool_size: {}", e.gpu_thread_pool_size);
    eprintln!("  force_cpu:           {}", e.force_cpu);
    eprintln!("  max_total_workers:   {}", e.max_total_workers);
    eprintln!("  max_concurrent_jobs: {}", e.max_concurrent_jobs);
    eprintln!("  memory_gate_mb:      {}", e.memory_gate_mb);
    eprintln!(
        "  max_workers_per_key: gpu={} stanza={} io={}",
        e.max_workers_per_key_gpu, e.max_workers_per_key_stanza, e.max_workers_per_key_io,
    );

    let redundant = e.audit.redundant_knob_names();
    if redundant.is_empty() {
        eprintln!(
            "\nOverride audit:       no redundant overrides (every operator override differs from the host-facts recommendation)"
        );
    } else {
        eprintln!(
            "\nOverride audit:       {} redundant override(s) (override == recommendation; safe to delete from server.yaml):",
            redundant.len()
        );
        for name in &redundant {
            eprintln!("  - {name}");
        }
    }

    let v = &report.validation.0;
    match (&v.verdict, v.warnings.is_empty()) {
        (host_facts::StartupVerdict::Admitted, true) => {
            eprintln!("\nValidation:           OK (no override contradicts detected facts)");
        }
        (verdict, _) => {
            eprintln!("\nValidation findings:");
            for w in &v.warnings {
                eprintln!("  WARN  {w}");
            }
            if let host_facts::StartupVerdict::Refused(e) = verdict {
                eprintln!("  ERROR {e}");
            }
        }
    }
}

/// Spawn a worker and check it emits a valid ready signal.
/// Proof that this machine can actually DECODE audio.
///
/// Constructible only by decoding a real waveform through the same call the
/// pipeline uses, so holding one means decoding worked here, not that a module
/// looked importable.
#[derive(Debug, serde::Deserialize)]
struct MediaDecodeCapability {
    frames: u64,
    sample_rate: u32,
}

/// Why decoding is unavailable.
///
/// # What this type actually buys, stated honestly
///
/// NOTHING BRANCHES ON THE VARIANTS. The only consumer is `explain`, and its
/// only caller renders that string into a `CheckResult`. An earlier version of
/// this comment claimed each variant "is a DIFFERENT operator action, which is
/// why this is a sum type and not a string", which was an argument for a
/// distinction no code drew. Two of the variants it named no longer exist.
///
/// What it does buy is worth keeping, and is smaller than that claim: every
/// detection site must CLASSIFY its failure rather than reach for a free-form
/// string, and `explain`'s exhaustive match means a new fault cannot be added
/// without deciding what to tell the operator. That is a discipline on the
/// author, not a capability for the caller.
///
/// If a caller ever needs to branch, `doctor --format json` is where it would
/// surface, and the variants are already the right shape for it. Until then
/// this comment should not imply that day has arrived.
#[derive(Debug)]
enum MediaDecodeFault {
    /// The decode call itself failed, with whatever it said.
    ///
    /// Carries the diagnostic rather than an ffmpeg version: an earlier shape
    /// spawned `ffmpeg -version` a SECOND time to interpolate a version into a
    /// sentence that reads "this is NOT an `FFmpeg` version problem", while the
    /// `ffmpeg` check two lines above had already printed that banner.
    DecoderUnusable { detail: String },
    /// A module the decode path needs is missing from the interpreter.
    ModuleAbsent(String),
    /// The resolved interpreter could not be run.
    InterpreterUnusable(String),
    /// It ran, but returned something this check cannot interpret.
    Unintelligible(String),
}

impl MediaDecodeFault {
    /// One sentence a user can act on, never a dynamic-loader traceback.
    fn explain(&self) -> String {
        match self {
            Self::DecoderUnusable { detail } => format!(
                "audio decoding failed, so transcription and alignment will \
                 fail at job time. Batchalign decodes through soundfile and \
                 converts media with the `ffmpeg` BINARY, whose version does \
                 not matter, so this points at a broken soundfile install \
                 rather than at FFmpeg. Reinstall batchalign3. It said: \
                 {detail}"
            ),
            Self::ModuleAbsent(name) => format!(
                "the resolved interpreter is missing `{name}`, which the audio \
                 path needs. Reinstall batchalign3."
            ),
            Self::InterpreterUnusable(why) => {
                format!("could not run the resolved interpreter: {why}")
            }
            Self::Unintelligible(what) => {
                format!("the decode probe returned something unreadable: {what}")
            }
        }
    }
}

/// Decode a generated waveform through `torchaudio.load`.
///
/// # Why it decodes rather than importing
///
/// A previous version of this check imported `torchcodec.decoders` and a still
/// earlier one was DELETED on the reasoning that nothing used torchcodec. Both
/// were wrong in the same way: they asked whether a name resolved. When
/// Homebrew moved to `FFmpeg` 9, every torchcodec library (built for majors 4 to
/// 8) stopped loading and transcription began failing at job time, while
/// `import torchaudio` kept succeeding and `torchaudio.load` still existed as
/// an attribute. Only CALLING it reveals the fault, which is why this probe
/// decodes a waveform instead of asking whether a module imports.
///
/// The waveform is generated here rather than shipped as a fixture so the
/// check has no data dependency and cannot pass by reading a stale file.
fn check_media_decode(python: &str) -> Result<MediaDecodeCapability, MediaDecodeFault> {
    let output = Command::new(python)
        .args(["-m", "batchalign.inference.audio"])
        .stdin(Stdio::null())
        .output()
        .map_err(|e| MediaDecodeFault::InterpreterUnusable(e.to_string()))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let last = stdout.lines().last().unwrap_or_default().trim();

    if let Ok(capability) = serde_json::from_str::<MediaDecodeCapability>(last) {
        return Ok(capability);
    }
    if stderr.contains("ModuleNotFoundError") {
        // The NAME, not the whole diagnostic line: `explain` renders this as
        // "missing `{name}`", and stuffing the full "ModuleNotFoundError: No
        // module named 'soundfile'" in produced "missing `ModuleNotFoundError:
        // No module named 'soundfile'`".
        let missing = stderr
            .lines()
            .find_map(|line| {
                line.split_once("No module named")
                    .map(|(_, name)| name.trim().trim_matches(['\'', '"']).to_owned())
            })
            .unwrap_or_else(|| "a module the audio path needs".to_owned());
        return Err(MediaDecodeFault::ModuleAbsent(missing));
    }
    if output.status.success() {
        return Err(MediaDecodeFault::Unintelligible(last.to_owned()));
    }
    Err(MediaDecodeFault::DecoderUnusable {
        detail: stderr
            .lines()
            .last()
            .unwrap_or("no diagnostic")
            .trim()
            .to_owned(),
    })
}

/// Record one check's verdict, timing it from `start`.
///
/// # Why this exists
///
/// The six checks each open with the same fourteen lines: a `match` on a
/// `Result<String, String>`, two `CheckResult` literals differing only in
/// `status`, and `duration_ms` computed identically in both arms. Four were
/// byte-identical apart from the name.
///
/// That shape does not just cost lines, it INVITES the next copy, and a copy
/// is where the name and the status drift apart. A check is now one call, and
/// the Pass/Fail mapping has one definition: `Ok` is a pass, `Err` is a
/// failure, and neither arm can be given the wrong `status` because neither
/// arm is written at the call site any more.
fn record(
    results: &mut Vec<CheckResult>,
    name: &str,
    start: Instant,
    outcome: Result<String, String>,
) {
    let duration_ms = start.elapsed().as_millis() as u64;
    let (status, detail) = match outcome {
        Ok(detail) => (CheckStatus::Pass, detail),
        Err(detail) => (CheckStatus::Fail, detail),
    };
    results.push(CheckResult {
        name: name.into(),
        status,
        detail,
        duration_ms: Some(duration_ms),
    });
}

/// Whether the `ffmpeg` binary this machine needs is actually present.
///
/// # The verdict is production's, the detail is extra
///
/// Batchalign shells out to `ffmpeg` at five production call sites: it
/// transcodes arbitrary media to wav, prepares artifact segments, and probes
/// duration with `ffprobe`. Without it, any job whose input is not already a
/// wav fails. Nothing checked for it before.
///
/// PASS/FAIL is whether the binary answers `-version`. That is deliberately a
/// DIFFERENT question from the one production asks, which is whether the spawn
/// it needed returned `ErrorKind::NotFound`, and the two can disagree: on a
/// host where ffmpeg exists but `-version` exits non-zero, doctor says FAIL
/// and production reports `TranscodeError::Failed` rather than
/// `FfmpegMissing`. Doctor
/// asks the version question because it has a banner to print.
///
/// An earlier version demanded a non-empty banner AND a working `ffprobe` as
/// part of the verdict, which could fail a host where every conversion works.
///
/// The banner and `ffprobe` are still reported, as DETAIL. A missing `ffprobe`
/// is worth an operator's attention (duration probing uses it) without being
/// the same claim as "ffmpeg is unusable".
fn check_ffmpeg() -> Result<String, String> {
    // Asking for the banner asks production's question and keeps the answer it
    // already captured, so the verdict and the detail cost one spawn between
    // them. See `MediaTool::banner`.
    let Some(version) = MediaTool::Ffmpeg.banner() else {
        return Err(
            "ffmpeg is not usable, so any job whose media is not already a wav \
             will fail: transcoding, artifact segment preparation and duration \
             probing all shell out to it. Install it (macOS: `brew install \
             ffmpeg`; Debian/Ubuntu: `apt install ffmpeg`)."
                .to_owned(),
        );
    };

    // ffprobe is reported as DETAIL, never as part of the verdict: a doctor
    // that fails a host where every conversion works is reporting on something
    // other than production.
    //
    // Asked through the same predicate as ffmpeg's. This was an open-coded
    // spawn, which is how the two probes came to differ in whether they closed
    // stdin: a difference nobody chose, because nothing stated it once.
    if MediaTool::Ffprobe.banner().is_some() {
        Ok(version)
    } else {
        Ok(format!(
            "{version} (NOTE: ffprobe is not usable, so duration probing will \
             fail; both ship together, so this usually means a partial install)"
        ))
    }
}

// ---------------------------------------------------------------------------
// The worker checks, through the pool's own launch and execute path
// ---------------------------------------------------------------------------
//
// # Why doctor owns no worker client
//
// Doctor once had its own stdio client: its own command line, ready loop,
// request and reply reader. Each was a copy of the real path that could
// drift, and they did: the command line lacked `--serving`, so the worker
// refused every doctor launch; the reply was walked as untyped JSON at a path
// the worker no longer used, so the check passed with "0 words"; and it sent
// `batch_infer`, which real morphotag jobs stopped sending, so a machine could
// pass doctor and still fail every job. Its timeouts were checked only when a
// line arrived, so a silent worker hung it.
//
// Both worker checks now go through `PoolConfig::spawn_standalone`, which
// launches the worker a pool would launch for the morphotag request, and
// `StandaloneWorker::execute`, which loads and executes it as a pool dispatch
// does. The prepared request owns admission of its reply on both paths.
// What doctor still owns is only its verdict.

/// The doctor's self-test batch and its encoded request.
type SmokeProbe = crate::morphosyntax::PreparedMorphosyntaxRequest<'static>;

fn prepare_smoke_probe(lang: &str) -> Result<SmokeProbe, String> {
    let code = talkbank_model::LanguageCode::new(lang)
        .map_err(|e| format!("--lang {lang:?} is not a language code: {e}"))?;
    let items = smoke_batch_items(&code)?;
    let lang3 = crate::api::LanguageCode3::try_new(lang)
        .map_err(|e| format!("--lang {lang:?} is not a three-letter code: {e}"))?;
    // No MWT lexicon and no retokenization: the defaults a morphotag job
    // runs with when the operator names neither.
    let analysis = crate::worker::text_request_v2::MorphosyntaxRequestMode::for_language(
        &lang3,
        crate::chat_ops::morphosyntax_ops::TokenizationMode::Preserve,
    );
    SmokeProbe::prepare(
        analysis,
        crate::worker::text_request_v2::MorphosyntaxRequestItems::Owned(items),
        &crate::chat_ops::morphosyntax_ops::MwtDict::new(),
    )
    .map_err(|e| format!("Cannot encode the morphotag request: {e}"))
}

/// An echo worker, launched as the pool would launch the morphotag worker,
/// starts and signals ready. Loads no model.
async fn check_worker_ready(
    pool: &crate::worker::pool::PoolConfig,
    probe: &SmokeProbe,
) -> Result<String, String> {
    let echo = crate::worker::pool::PoolConfig {
        test_echo: true,
        ..pool.clone()
    };
    let worker = echo
        .spawn_standalone(probe.request(), probe.worker_language())
        .await
        .map_err(|e| format!("Cannot start the worker: {e}"))?;
    let pid = worker.pid();
    worker
        .shutdown()
        .await
        .map_err(|e| format!("The worker did not shut down: {e}"))?;
    Ok(format!("Ready signal received (pid {pid})"))
}

/// A real worker loads Stanza and analyzes the probe, read exactly as a
/// morphotag job reads it.
async fn check_morphosyntax(
    pool: &crate::worker::pool::PoolConfig,
    probe: SmokeProbe,
) -> Result<String, String> {
    let mut worker = pool
        .spawn_standalone(probe.request(), probe.worker_language())
        .await
        .map_err(|e| format!("Cannot start the worker: {e}"))?;
    let admitted = probe.execute_on(&mut worker).await;
    // A failed shutdown changes nothing the check reports: the handle's drop
    // kills the worker, and the reply already in hand is the verdict.
    if let Err(error) = worker.shutdown().await {
        tracing::debug!(%error, "doctor's morphosyntax worker did not shut down cleanly");
    }
    let admitted = admitted.map_err(|e| e.to_string())?;
    summarize_analyses(admitted.iter().map(|item| item.response().analysis()))
}

/// The doctor's self-test utterances, built the way production builds them.
///
/// # Why it parses a transcript instead of listing words
///
/// `collect_payloads` is the function the real morphotag path calls, so going
/// through it means the check exercises chatter's parser, the payload builder
/// and the worker wire in one pass, rather than an imitation of them that can
/// drift. It also means the terminator, the special-form table and the
/// resolved language are DERIVED from a parsed transcript rather than asserted
/// here, so none of them can be silently wrong or silently absent.
fn smoke_batch_items(
    lang: &talkbank_model::LanguageCode,
) -> Result<Vec<crate::chat_ops::morphosyntax_ops::MorphosyntaxBatchItem>, String> {
    let code = lang.as_str();
    let document = format!(
        "@UTF8\n@Begin\n@Languages:\t{code}\n@Participants:\tCHI Child\n\
         @ID:\t{code}|doctor|CHI|||||Child|||\n\
         *CHI:\tthe dog runs .\n\
         *CHI:\tI dont know ?\n\
         *CHI:\ta .\n\
         @End\n"
    );

    let parser = talkbank_parser::TreeSitterParser::new()
        .map_err(|e| format!("chatter's parser failed to load: {e}"))?;
    let chat_file = match batchalign_transform::parse::parse_strict(&parser, &document) {
        Ok(admitted) => admitted,
        Err(errors) => {
            let reported = errors.errors;
            let first = reported.first();
            return Err(format!(
                "the doctor's own probe transcript no longer parses ({} error(s), \
                 first: {first:?}). That is a chatter defect or a CHAT rule change, \
                 not a worker fault.",
                reported.len()
            ));
        }
    };

    let collection = crate::chat_ops::morphosyntax_ops::collect_payloads(
        &chat_file,
        lang,
        talkbank_model::DeclaredLanguagesRef::new(std::slice::from_ref(lang))
            .map_err(|error| format!("doctor language context: {error}"))?,
        crate::chat_ops::morphosyntax_ops::MultilingualPolicy::ProcessAll,
    );
    if collection.batch_items.is_empty() {
        return Err(
            "the probe transcript produced no batch items; the payload builder \
             considers every one of its utterances unanalysable"
                .to_owned(),
        );
    }
    Ok(collection
        .batch_items
        .into_iter()
        .map(crate::chat_ops::morphosyntax_ops::CollectedUtterance::into_item)
        .collect())
}

/// The check's verdict over the admitted analyses: it passes only when every
/// item was analyzed into a sentence with words.
///
/// Every field a word must carry was already enforced when the reply was
/// admitted (the production parser refuses a word without them), so what is
/// left to judge is only the item states, matched exhaustively.
fn summarize_analyses<'a, E: 'a>(
    analyses: impl Iterator<Item = &'a batchalign_transform::morphosyntax::UdAnalysis<E>>,
) -> Result<String, String> {
    use batchalign_transform::morphosyntax::UdAnalysis;

    let mut items = 0usize;
    let mut words = 0usize;
    let mut problems: Vec<String> = Vec::new();
    for (index, analysis) in analyses.enumerate() {
        items = index + 1;
        match analysis {
            UdAnalysis::Sentence { sentence, .. } => words += sentence.words.len(),
            // Every probe sentence has words, so "none" is itself a fault.
            UdAnalysis::Empty => {
                problems.push(format!(
                    "item {index}: the worker found no words to analyze"
                ));
            }
            UdAnalysis::WorkerFailed(reason) => problems.push(format!("item {index}: {reason}")),
        }
    }
    if items == 0 {
        problems.push("the worker answered no items".to_owned());
    }
    if problems.is_empty() {
        Ok(format!("{items} sentences, {words} words analyzed"))
    } else {
        Err(format!(
            "{} problems: {}",
            problems.len(),
            problems.join("; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards: The morphotag smoke check passes only when every item was analyzed into a sentence with words; a failed item, a wordless item, or no items at all fails the check instead of reporting a pass.
    /// Kind: policy
    /// Not a type: The reply reaches this verdict already admitted by the job's own decoder, and `UdAnalysis` names every item state; which states count as a doctor failure is a choice about what the diagnostic promises, which only its verdict shows.
    /// State: None. Item analyses built in memory through the production Stanza parser; no worker starts.
    /// Concurrency: None. The verdict is a pure function called serially.
    #[test]
    fn morphotag_smoke_fails_unless_every_item_was_analyzed() {
        use batchalign_transform::morphosyntax::{
            AdmittedUdResponse, UdAnalysis, parse_raw_stanza_output,
        };
        let raw = serde_json::json!([[
            {"id": 1, "text": "dog", "lemma": "dog", "upos": "NOUN", "head": 0, "deprel": "root"}
        ]]);
        let analyzed = AdmittedUdResponse::try_from(
            parse_raw_stanza_output(raw.as_array().expect("one sentence")).expect("a word"),
        )
        .expect("one sentence");
        let failed = UdAnalysis::WorkerFailed("load has not completed".to_owned());

        assert_eq!(
            summarize_analyses([analyzed.analysis()].into_iter()),
            Ok("1 sentences, 1 words analyzed".to_owned())
        );
        for (label, analyses) in [
            ("failed item", vec![analyzed.analysis(), &failed]),
            ("wordless item", vec![&UdAnalysis::Empty]),
            ("no items", vec![]),
        ] {
            assert!(
                summarize_analyses(analyses.into_iter()).is_err(),
                "{label} must fail the check"
            );
        }
    }
    use crate::config::ServerConfig;
    use crate::host_facts::test_helpers::apple_silicon_64gb;

    /// Guards: An operator override equal to the host recommendation is marked `redundant: true` in the `effective.audit` JSON and named in doctor's printed list of redundant knobs, the operator's signal that the `server.yaml` line can be deleted without changing behaviour. The default and warning snapshots only ever show `redundant: false`.
    /// Kind: policy
    /// Not a type: The audit is a projection of the resolution's `Resolved` knobs, so it cannot disagree with them, but a matching and a differing override are values of one type; reading equality with the recommendation as "safe to delete" is the chosen semantics, visible only by building the audit.
    /// State: None. One declared 64 GB Apple Silicon host and a config whose `max_total_workers` equals that host's recommendation, both in memory.
    /// Concurrency: [pure-doctor]
    #[test]
    fn audit_flags_redundant_override_matching_recommendation() {
        use crate::host_facts::recommend_max_total_workers;
        let facts = apple_silicon_64gb();
        let recommended_total = recommend_max_total_workers(&facts);
        let cfg = ServerConfig {
            max_total_workers: Some(recommended_total),
            ..Default::default()
        };
        let effective = EffectiveConfig::for_config(&cfg, facts);
        let summary = EffectiveConfigSummary::from_effective(&effective);
        assert!(summary.audit.max_total_workers.redundant);
        assert!(
            summary
                .audit
                .redundant_knob_names()
                .contains(&Knob::MaxTotalWorkers.name())
        );
    }

    // Test concurrency pure-doctor: None. Doctor's report projection, wire serialization and exit policy are pure functions of in-memory values, so these tests share no resource and run in any order or in parallel.

    /// Guards: The `--format json` validation object is `{"warnings": [..], "errors": [..]}` with each finding as its `Display` string: empty lists for the default config, the configured value inside a warning's text, and a refusal as the single error.
    /// Kind: wire
    /// Not a type: `ValidationReport` holds the typed verdict, but the JSON field names and string rendering are an external contract read by scripts, observable only by serializing.
    /// State: None. One declared in-memory host and in-memory configs; no worker or daemon starts.
    /// Concurrency: [pure-doctor]
    #[test]
    fn validation_report_wire_shape() {
        let facts = apple_silicon_64gb();
        let wire = |cfg: &ServerConfig| {
            serde_json::to_value(ValidationReport(host_facts::validate(
                &EffectiveConfig::for_config(cfg, facts.clone()),
            )))
            .expect("serialize")
        };
        assert_eq!(
            wire(&ServerConfig::default()),
            serde_json::json!({"warnings": [], "errors": []})
        );
        let warned = wire(&ServerConfig {
            gpu_thread_pool_size: Some(4),
            ..Default::default()
        });
        let warnings = warned["warnings"].as_array().expect("warnings list");
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0]
                .as_str()
                .unwrap()
                .contains("gpu_thread_pool_size=4"),
            "warning text names the configured value: {warned}"
        );
        assert_eq!(warned["errors"], serde_json::json!([]));
        let refused = wire(&ServerConfig {
            max_concurrent_jobs: Some(99),
            ..Default::default()
        });
        assert_eq!(refused["errors"].as_array().map(Vec::len), Some(1));
    }

    // -----------------------------------------------------------------
    // Snapshot tests for `--format json`
    //
    // These pin the operator-facing JSON wire format. Determinism
    // comes from `MockHostFactsSource` (synthesized facts) +
    // hardcoded `ServerConfig` values: neither the host's live
    // RAM/CPU nor the YAML-on-disk influences the output.
    // -----------------------------------------------------------------

    /// Default config on Apple Silicon: clean validation, recommendations
    /// flow through unchanged.
    #[test]
    fn snapshot_host_facts_report_default_apple_silicon_json() {
        // The tier comes from the mock's RAM (`memory_tier_for_total`),
        // never the machine running the test; the declared Fleet tier
        // pins the case this snapshot records, a declared tier winning
        // over the facts.
        let cfg = ServerConfig {
            memory_tier: Some(crate::types::runtime::MemoryTierKind::Fleet),
            ..Default::default()
        };
        let source = host_facts::MockHostFactsSource::new(apple_silicon_64gb());
        let report = build_host_facts_report_from(&cfg, &source).expect("mock facts");
        insta::assert_json_snapshot!("host_facts_report_default_apple_silicon", report);
    }

    /// Operator override that triggers a warning: `gpu_thread_pool_size=4`
    /// on a non-functional GPU. Snapshot pins both the rendered warning
    /// string and the resolved override propagation.
    #[test]
    fn snapshot_host_facts_report_with_warning_apple_silicon_json() {
        let cfg = ServerConfig {
            gpu_thread_pool_size: Some(4),
            // See the default-snapshot test above for why memory_tier
            // is pinned here.
            memory_tier: Some(crate::types::runtime::MemoryTierKind::Fleet),
            ..Default::default()
        };
        let source = host_facts::MockHostFactsSource::new(apple_silicon_64gb());
        let report = build_host_facts_report_from(&cfg, &source).expect("mock facts");
        insta::assert_json_snapshot!("host_facts_report_with_warning_apple_silicon", report);
    }

    /// Guards: The `doctor --explain gpu_thread_pool_size --format json` payload with no override: its key names, `"source": "recommendation"`, a resolved value equal to the recommendation, and the exact rule and facts narrative an operator reads.
    /// Kind: wire
    /// Not a type: `KnobExplanation` and `ValueSource` fix which fields and variants exist, but the serialized key names, the snake_case variant spelling and the rendered narrative strings are a contract with operators' scripts that only serializing shows.
    /// State: Reads its committed insta `.snap` file; the payload itself comes from one declared Apple Silicon host and the default config in memory.
    /// Concurrency: [pure-doctor] Its snapshot file is read by this test alone.
    #[test]
    fn snapshot_explain_gpu_thread_pool_size_default_apple_silicon_json() {
        let cfg = ServerConfig::default();
        let facts = apple_silicon_64gb();
        let explanation = explain_knob(
            Knob::GpuThreadPoolSize,
            &EffectiveConfig::for_config(&cfg, facts),
        );
        insta::assert_json_snapshot!(
            "explain_gpu_thread_pool_size_default_apple_silicon",
            explanation
        );
    }

    /// Guards: With `gpu_thread_pool_size: 4` overriding a recommendation of 1, the `--explain` JSON says `"source": "operator_override"` and carries both the resolved 4 and the displaced recommendation 1, so an operator can see what the override contradicts.
    /// Kind: wire
    /// Not a type: `explain_knob` projects the resolution's `Resolved` knob, so the two values cannot disagree with what the server runs, but the `operator_override` spelling and the pairing of both values in one payload are script-facing bytes seen only when serialized.
    /// State: Reads its committed insta `.snap` file; the payload comes from one declared Apple Silicon host and an in-memory config overriding one knob.
    /// Concurrency: [pure-doctor] The overridden-case `.snap` file has no other reader.
    #[test]
    fn snapshot_explain_gpu_thread_pool_size_overridden_apple_silicon_json() {
        let cfg = ServerConfig {
            gpu_thread_pool_size: Some(4),
            ..Default::default()
        };
        let facts = apple_silicon_64gb();
        let explanation = explain_knob(
            Knob::GpuThreadPoolSize,
            &EffectiveConfig::for_config(&cfg, facts),
        );
        insta::assert_json_snapshot!(
            "explain_gpu_thread_pool_size_overridden_apple_silicon",
            explanation
        );
    }

    // -----------------------------------------------------------------
    // --check exit policy (--warnings-as-errors)
    // -----------------------------------------------------------------

    /// Guards: `doctor --check` fails exactly when startup is refused, or when warnings exist under `--warnings-as-errors`; warnings alone under the default policy and a clean validation exit 0.
    /// Kind: policy
    /// Not a type: `CheckOutcome::of` is an exhaustive match, but which outcomes exit non-zero is the operator-facing policy choice itself.
    /// State: None. Validations are built in memory; no host is read and no worker starts.
    /// Concurrency: [pure-doctor]
    #[test]
    fn check_outcome_exit_policy_matrix() {
        use host_facts::{ConfigError, ConfigValidation, ConfigWarning, StartupVerdict};
        let warning = ConfigWarning::GpuThreadPoolSizeAboveOneOnCpu {
            configured: 4,
            recommended: 1,
        };
        let refused =
            StartupVerdict::Refused(ConfigError::MaxConcurrentJobsWouldDeterministicallyOom {
                configured: 99,
                ram_total_mb: 65_536,
                per_job_peak_mb: 16_000,
            });
        let validation = |warnings: Vec<ConfigWarning>, verdict: StartupVerdict| ConfigValidation {
            warnings,
            verdict,
        };
        let cases = [
            (
                validation(vec![], StartupVerdict::Admitted),
                WarningPolicy::Advisory,
                CheckOutcome::Clean,
                true,
            ),
            (
                validation(vec![], StartupVerdict::Admitted),
                WarningPolicy::Fatal,
                CheckOutcome::Clean,
                true,
            ),
            (
                validation(vec![warning.clone()], StartupVerdict::Admitted),
                WarningPolicy::Advisory,
                CheckOutcome::Warned,
                true,
            ),
            (
                validation(vec![warning.clone()], StartupVerdict::Admitted),
                WarningPolicy::Fatal,
                CheckOutcome::WarningsFatal,
                false,
            ),
            (
                validation(vec![], refused.clone()),
                WarningPolicy::Advisory,
                CheckOutcome::Refused,
                false,
            ),
            (
                validation(vec![warning], refused),
                WarningPolicy::Fatal,
                CheckOutcome::Refused,
                false,
            ),
        ];
        for (validation, policy, expected, exits_ok) in cases {
            let outcome = CheckOutcome::of(&validation, policy);
            assert_eq!(outcome, expected, "{validation:?} under {policy:?}");
            assert_eq!(outcome.exit().is_ok(), exits_ok, "{expected:?} exit status");
        }
    }
}
