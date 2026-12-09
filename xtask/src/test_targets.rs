//! The registry of every test-bearing Cargo target, and the CI job that runs it.
//!
//! # Why this exists
//!
//! CI used to run a hand-written list of test commands: four crates' library
//! tests, `contract_suite`, and the worker suite. Every other integration test
//! binary in the workspace ran only when somebody typed its name. A test in
//! `cli_integration_suite` failed for four days in December 2026 with CI green
//! throughout, and four `gpu_concurrent_dispatch` tests broke under a change
//! that only a local affected-crate run noticed. A list nobody checks against
//! the workspace drifts the moment a target is added.
//!
//! # The shape
//!
//! [`REGISTRY`] names every target Cargo would test, and assigns each one to
//! exactly one of:
//!
//! - a [`CiJob`], named by the environment it provides, whose make target runs
//!   `xtask test-targets run <job>`; the runner derives its `cargo test`
//!   invocations from this table, so the Makefile carries no list of its own;
//! - a [`Split`] of one target between the two jobs by a test-name substring:
//!   the named job runs the tests whose names contain it and the other job the
//!   rest, so the halves partition the target and cannot name one job twice;
//! - an [`Exclusion`], which carries the reason and, for an opt-in or a
//!   gate-only suite, the make target that does run it. Gate-only targets
//!   load real model weights: the local pre-push gate runs them on a machine
//!   that holds the models, and no CI runner can.
//!
//! `xtask test-targets check` (run by `make lint`, so in CI and in the gate)
//! then refuses, against `cargo metadata` and the sources:
//!
//! 1. a test-bearing target the registry does not name (the drift above);
//! 2. a registry entry naming no target, or one target named twice;
//! 3. a `.rs` file under a package's `tests/` directory that no test target's
//!    module tree reaches. `crates/batchalign` sets `autotests = false`, so a
//!    new `tests/foo.rs` is never compiled unless a suite declares it, and a
//!    test in it would never run anywhere;
//! 4. a job the registry assigns work to that its CI workflow job does not run,
//!    followed from the workflow's `make` steps through the Makefile's rules
//!    (prerequisites and recipe calls, never comment lines), so deleting the
//!    runner line from a recipe cannot leave the table a label;
//! 5. an exclusion whose make target does not exist, or a gate-only one that
//!    `scripts/gate.sh` never reaches.
//!
//! ```mermaid
//! flowchart LR
//!     M[cargo metadata] --> C{check}
//!     R[REGISTRY] --> C
//!     S[tests/ sources] --> C
//!     W[workflow + Makefile] --> C
//!     R --> X[run job] --> T[cargo test per target]
//! ```
//!
//! # Why a table, and not `cargo test --workspace`
//!
//! `--workspace` would include every target automatically, but the targets
//! need two different environments, and Cargo has no way to leave one
//! integration target out of a `--workspace` run except `required-features`,
//! which skips a target without a word: the very silence this module exists
//! to end. The table makes the partition explicit and the check keeps it
//! total.
//!
//! # What it does not prove
//!
//! That a test passes, or that it is not `#[ignore]`d. An ignored test is
//! reported as ignored by the harness, never as a pass.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;

use crate::Result;
use crate::rust_scan::brace_delta;

// ---------------------------------------------------------------------------
// The registry's vocabulary
// ---------------------------------------------------------------------------

/// The workflow whose jobs provide both test environments.
const WORKFLOW: &str = ".github/workflows/batchalign-rust.yml";

/// A CI job that runs Rust tests, named by the environment it provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CiJob {
    /// The `Batchalign Rust` job (`make batchalign-ci-rust`): cargo, protoc,
    /// ripgrep, the pinned ffmpeg, and `PYO3_PYTHON` for linking. No Python
    /// worker environment.
    Rust,
    /// The `Batchalign worker integration` job: everything above plus the
    /// checkout's development environment from `make batchalign-develop`,
    /// selected through `BATCHALIGN_PYTHON`. Targets that spawn real Python
    /// workers (test-echo mode, no model weights) belong here.
    Worker,
}

impl CiJob {
    const ALL: [Self; 2] = [Self::Rust, Self::Worker];

    /// The word `test-targets run` takes.
    fn word(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Worker => "worker",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|job| job.word() == word)
    }

    /// The other job: where the non-matching half of a [`Split`] runs. A third
    /// job fails to compile here until splits say where their rest goes.
    fn other(self) -> Self {
        match self {
            Self::Rust => Self::Worker,
            Self::Worker => Self::Rust,
        }
    }

    /// The id of the job in [`WORKFLOW`] that provides this environment.
    fn workflow_job_id(self) -> &'static str {
        match self {
            Self::Rust => "batchalign-rust",
            Self::Worker => "batchalign-worker-integration",
        }
    }

    /// Environment variables the job must provide; the runner refuses to start
    /// without them. `BATCHALIGN_NO_MODEL_DOWNLOADS` is set only by
    /// scripts/no-model-downloads.sh, so a job started without that wrapper,
    /// whose tests could download models, refuses instead (maintainer ruling,
    /// 2026-12-09: "GitHub CI shouldn't be downloading models").
    /// `BATCHALIGN_PYTHON` keeps a worker test from falling back to another
    /// interpreter.
    fn required_env(self) -> &'static [&'static str] {
        match self {
            Self::Rust => &[NO_MODEL_DOWNLOADS_MARKER],
            Self::Worker => &[NO_MODEL_DOWNLOADS_MARKER, "BATCHALIGN_PYTHON"],
        }
    }
}

impl fmt::Display for CiJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.word())
    }
}

/// The kind of Cargo target, as far as `cargo test` selects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetKind {
    /// A library (`lib`, `rlib`, `cdylib`, ...); selected with `--lib`.
    Lib,
    /// A binary's own unit tests; selected with `--bin <name>`.
    Bin,
    /// An integration test binary; selected with `--test <name>`.
    Test,
}

impl TargetKind {
    /// Classify a metadata target's `kind` list. `None` for a kind the
    /// registry does not model; `check` reports that rather than skipping it.
    fn from_metadata(kinds: &[String]) -> Option<Self> {
        let has = |wanted: &str| kinds.iter().any(|kind| kind == wanted);
        if has("test") {
            Some(Self::Test)
        } else if has("bin") {
            Some(Self::Bin)
        } else if ["lib", "rlib", "cdylib", "dylib", "staticlib", "proc-macro"]
            .into_iter()
            .any(has)
        {
            Some(Self::Lib)
        } else {
            None
        }
    }

    fn word(self) -> &'static str {
        match self {
            Self::Lib => "lib",
            Self::Bin => "bin",
            Self::Test => "test",
        }
    }
}

/// One test-bearing target: package, kind and target name as Cargo names
/// them. Borrowed, so registry rows and `cargo metadata` targets compare in
/// one set without copying.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TargetId<'a> {
    package: &'a str,
    kind: TargetKind,
    name: &'a str,
}

impl fmt::Display for TargetId<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} {}", self.package, self.kind.word(), self.name)
    }
}

/// One target split between the two jobs by a test-name substring.
///
/// `cargo test` selects by substring and `--skip` deselects by the same rule,
/// so one substring partitions the target: `with` runs the tests whose names
/// contain it, and `with.other()` runs the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    substring: &'static str,
    with: CiJob,
}

/// A target no CI job runs, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exclusion {
    /// A feature-gated suite needing real model weights or paid credentials.
    /// `make_target` is its entry point and must exist in the Makefile.
    OptIn {
        make_target: &'static str,
        reason: &'static str,
    },
    /// The target loads real model weights, which a CI runner neither holds
    /// nor has the memory for, so the local pre-push gate runs it, on a
    /// machine that holds the models. `make_target` is its entry point and
    /// must be reached from `scripts/gate.sh`, so it cannot quietly run
    /// nowhere the way the untested binaries this registry replaced did.
    GateOnly {
        make_target: &'static str,
        reason: &'static str,
    },
    /// The target cannot be built on CI's Linux runner.
    NotOnRunner { reason: &'static str },
}

/// Where one target's tests run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assignment {
    Run(CiJob),
    Split(Split),
    Excluded(Exclusion),
}

/// Which of one target's tests an invocation runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Filter {
    All,
    /// Every test whose name does not contain the substring.
    Skip(&'static str),
    /// Only the tests whose names contain it.
    Only(&'static str),
}

impl Assignment {
    /// What `job` runs of this target, or `None` when it runs none of it.
    fn filter_for(self, job: CiJob) -> Option<Filter> {
        match self {
            Self::Run(assigned) => (assigned == job).then_some(Filter::All),
            Self::Split(Split { substring, with }) if with == job => Some(Filter::Only(substring)),
            Self::Split(Split { substring, .. }) => Some(Filter::Skip(substring)),
            Self::Excluded(_) => None,
        }
    }
}

/// One row of the registry.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    target: TargetId<'static>,
    assignment: Assignment,
}

const fn entry(
    package: &'static str,
    kind: TargetKind,
    name: &'static str,
    assignment: Assignment,
) -> Entry {
    Entry {
        target: TargetId {
            package,
            kind,
            name,
        },
        assignment,
    }
}

use Assignment::{Excluded, Run};
use CiJob::{Rust, Worker};
use TargetKind::{Bin, Lib, Test};

/// Every test-bearing target in the workspace. `check` keeps it complete.
/// The job a target is assigned to is the environment it needs (see
/// [`CiJob`]); `test-targets list` prints the table.
pub const REGISTRY: &[Entry] = &[
    entry("batchalign-types", Lib, "batchalign_types", Run(Rust)),
    entry("batchalign-types", Test, "envelope_null_extras", Run(Rust)),
    entry("batchalign-types", Test, "rev_ai_job_id", Run(Rust)),
    entry("batchalign-core", Lib, "batchalign_core", Run(Rust)),
    entry("batchalign-fa-core", Lib, "batchalign_fa_core", Run(Rust)),
    entry(
        "batchalign-transform",
        Lib,
        "batchalign_transform",
        Run(Rust),
    ),
    entry(
        "batchalign-transform",
        Test,
        "morphotag_bug_red_tests",
        Run(Rust),
    ),
    // Links libpython; the Rust job provides it through PYO3_PYTHON.
    entry("batchalign-pyo3", Lib, "batchalign_core", Run(Rust)),
    // The library tests named `worker_roundtrip_*` spawn a real Python worker.
    entry(
        "batchalign",
        Lib,
        "batchalign",
        Assignment::Split(Split {
            substring: "worker_roundtrip_",
            with: Worker,
        }),
    ),
    entry("batchalign", Bin, "batchalign3", Run(Rust)),
    entry("batchalign", Test, "contract_suite", Run(Rust)),
    entry("batchalign", Test, "relative_output_dir", Run(Rust)),
    // These spawn real test-echo Python workers through the shared fixtures.
    entry("batchalign", Test, "cli_integration_suite", Run(Worker)),
    entry("batchalign", Test, "worker_integration_suite", Run(Worker)),
    entry("batchalign", Test, "stress", Run(Worker)),
    entry("batchalign", Test, "turmoil_net", Run(Worker)),
    entry("batchalign", Test, "gpu_concurrent_dispatch", Run(Worker)),
    entry(
        "batchalign",
        Test,
        "ml_golden",
        Excluded(Exclusion::OptIn {
            make_target: "batchalign-test-ml-golden",
            reason: "real engines, multi-GB model weights and hosted-ASR credentials; \
                     behind the ml-golden feature",
        }),
    ),
    entry(
        "batchalign",
        Test,
        "live_models",
        Excluded(Exclusion::GateOnly {
            make_target: "batchalign-test-live-models",
            reason: "loads Stanza and Whisper weights (Whisper FA peaks near 13 GB), and CI \
                     never downloads models; each test is #[ignore]d and the gate runs them \
                     with --ignored, one at a time",
        }),
    ),
    entry("xtask", Bin, "xtask", Run(Rust)),
    entry(
        "batchalign-dashboard-desktop",
        Bin,
        "batchalign-dashboard-desktop",
        Excluded(Exclusion::NotOnRunner {
            reason: "the experimental Tauri shell links GTK and WebKit, which the \
                     ubuntu runner does not provide; outside CI's supported package set",
        }),
    ),
];

// ---------------------------------------------------------------------------
// Running a job
// ---------------------------------------------------------------------------

/// The targets one job runs, with what it runs of each, in registry order.
fn assigned(job: CiJob) -> impl Iterator<Item = (TargetId<'static>, Filter)> {
    REGISTRY.iter().filter_map(move |entry| {
        entry
            .assignment
            .filter_for(job)
            .map(|filter| (entry.target, filter))
    })
}

/// The `cargo test` command for one target and filter.
fn cargo_test(root: &Path, target: TargetId<'_>, filter: Filter) -> Command {
    let mut command = Command::new("cargo");
    command
        .current_dir(root)
        .args(["test", "--locked", "-q", "-p", target.package]);
    match target.kind {
        TargetKind::Lib => command.arg("--lib"),
        TargetKind::Bin => command.args(["--bin", target.name]),
        TargetKind::Test => command.args(["--test", target.name]),
    };
    match filter {
        Filter::All => {}
        Filter::Skip(substring) => {
            command.args(["--", "--skip", substring]);
        }
        Filter::Only(substring) => {
            command.args(["--", substring]);
        }
    }
    command
}

/// Run every target assigned to `job`, each to completion, and fail at the end
/// if any failed. Every target runs even after a failure, so one red binary
/// cannot hide another; the summary names each with its wall-clock time.
fn run_job(root: &Path, job: CiJob) -> Result<()> {
    let missing: Vec<&str> = job
        .required_env()
        .iter()
        .copied()
        .filter(|var| std::env::var_os(var).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "test-targets run {job}: the job's environment is incomplete; unset: {} \
             (see the make target that runs this job)",
            missing.join(", ")
        )
        .into());
    }

    let mut results: Vec<(TargetId<'static>, Duration, bool)> = Vec::new();
    for (target, filter) in assigned(job) {
        let mut command = cargo_test(root, target, filter);
        let shown: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        println!("==> [{job}] {target}: cargo {}", shown.join(" "));
        let started = Instant::now();
        let status = command.status()?;
        results.push((target, started.elapsed(), status.success()));
    }

    println!("==> test-targets run {job}: summary");
    for (target, elapsed, passed) in &results {
        let verdict = if *passed { "ok    " } else { "FAILED" };
        println!("    {verdict} {:>7.1}s  {target}", elapsed.as_secs_f64());
    }
    let failed: Vec<String> = results
        .iter()
        .filter(|(_, _, passed)| !passed)
        .map(|(target, _, _)| target.to_string())
        .collect();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("test targets failed in job {job}: {}", failed.join("; ")).into())
    }
}

/// Print the registry as a table: target, then where it runs.
fn list() {
    for entry in REGISTRY {
        let assignment = match entry.assignment {
            Assignment::Run(job) => format!("job {job}"),
            Assignment::Split(Split { substring, with }) => format!(
                "job {with} (names containing `{substring}`), job {} (the rest)",
                with.other()
            ),
            Assignment::Excluded(Exclusion::OptIn {
                make_target,
                reason,
            }) => format!("opt-in, make {make_target} ({reason})"),
            Assignment::Excluded(Exclusion::GateOnly {
                make_target,
                reason,
            }) => format!("local gate only, make {make_target} ({reason})"),
            Assignment::Excluded(Exclusion::NotOnRunner { reason }) => {
                format!("not in CI ({reason})")
            }
        };
        println!("{}\t{assignment}", entry.target);
    }
}

// ---------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------

/// A finding of the check, printed one per line.
type Findings = Vec<String>;

/// Rules 1 and 2: the registry and the workspace name the same targets.
fn check_registry_matches_metadata(metadata: &crate::Metadata, findings: &mut Findings) {
    let mut registry: BTreeSet<TargetId<'_>> = BTreeSet::new();
    for entry in REGISTRY {
        if !registry.insert(entry.target) {
            findings.push(format!(
                "{}: listed twice in REGISTRY; one row per target",
                entry.target
            ));
        }
    }

    let mut workspace: BTreeSet<TargetId<'_>> = BTreeSet::new();
    for package in &metadata.packages {
        for target in package.targets.iter().filter(|target| target.test) {
            match TargetKind::from_metadata(&target.kind) {
                Some(kind) => {
                    workspace.insert(TargetId {
                        package: &package.name,
                        kind,
                        name: &target.name,
                    });
                }
                None => findings.push(format!(
                    "{} target {} (kind {:?}) runs under `cargo test`, and the registry \
                     models no such kind; extend TargetKind",
                    package.name, target.name, target.kind
                )),
            }
        }
    }

    for target in workspace.difference(&registry) {
        findings.push(format!(
            "{target}: a test target no CI job runs; add it to REGISTRY in \
             xtask/src/test_targets.rs with the job whose environment it needs"
        ));
    }
    for target in registry.difference(&workspace) {
        findings.push(format!(
            "{target}: in REGISTRY but not a test target of the workspace; remove the row"
        ));
    }
}

/// Rule 3: every `.rs` file under a package's `tests/` is compiled by a test
/// target.
fn check_no_orphan_test_sources(root: &Path, metadata: &crate::Metadata, findings: &mut Findings) {
    for package in &metadata.packages {
        let Some(package_dir) = package.manifest_path.parent() else {
            continue;
        };
        let tests_dir = package_dir.join("tests");
        if !tests_dir.is_dir() {
            continue;
        }
        let roots: Vec<PathBuf> = package
            .targets
            .iter()
            .filter(|target| target.kind.iter().any(|kind| kind == "test"))
            .map(|target| target.src_path.clone())
            .collect();
        let reached = match module_tree(&roots, &|path| std::fs::read_to_string(path).ok()) {
            Ok(reached) => reached,
            Err(error) => {
                findings.push(format!("{}: {error}", package.name));
                continue;
            }
        };
        for file in crate::rust_scan::walkdir(&tests_dir) {
            if !reached.contains(&file) {
                findings.push(format!(
                    "{}: no test target compiles it, so its tests never run; declare it \
                     in a suite with `#[path = ...] mod ...;` or add a [[test]] target",
                    file.strip_prefix(root).unwrap_or(&file).display()
                ));
            }
        }
    }
}

/// A `mod name;` or `#[path = "..."] mod name;` declaration line.
static MOD_DECL: LazyLock<Regex> = LazyLock::new(|| {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern, checked by the tests"
    )]
    Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*([;{])")
        .expect("valid module-declaration pattern")
});

/// A `#[path = "..."]` attribute line.
static PATH_ATTR: LazyLock<Regex> = LazyLock::new(|| {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern, checked by the tests"
    )]
    Regex::new(r#"^\s*#\[path\s*=\s*"([^"]+)"\s*\]\s*$"#).expect("valid path-attribute pattern")
});

/// Where a source file puts the files of its `mod x;` children, by the
/// reference's two kinds of module file.
#[derive(Debug, Clone, Copy)]
enum ModuleFile {
    /// A crate root or a `mod.rs`: children beside it.
    OwnsDir,
    /// Any other `foo.rs`: children in `foo/`.
    Nested,
}

/// The source files reached from `roots` (crate root files) by following
/// out-of-line module declarations, by the reference's rules for module
/// source paths:
///
/// - `mod x;` is `x.rs` or `x/mod.rs` in the directory [`ModuleFile`] names;
/// - `#[path = "p"]` outside an inline module is relative to the declaring
///   file's directory; inside inline modules it is relative to the children's
///   directory and the inline modules' names.
///
/// Line-based, like the other xtask scans (`rust_scan` records why xtask does
/// not take `syn`): a declaration must start its line. A declaration whose
/// file does not exist is an error, never a silent skip.
fn module_tree(
    roots: &[PathBuf],
    read: &dyn Fn(&Path) -> Option<String>,
) -> std::result::Result<BTreeSet<PathBuf>, String> {
    let mut reached: BTreeSet<PathBuf> = BTreeSet::new();
    let mut queue: VecDeque<(PathBuf, ModuleFile)> = roots
        .iter()
        .map(|root| (root.clone(), ModuleFile::OwnsDir))
        .collect();
    while let Some((file, kind)) = queue.pop_front() {
        if !reached.insert(file.clone()) {
            continue;
        }
        let text = read(&file).ok_or_else(|| format!("cannot read {}", file.display()))?;
        let file_dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
        // Where `mod x;` children of this file live, before inline modules.
        let child_base = match kind {
            ModuleFile::OwnsDir => file_dir.clone(),
            ModuleFile::Nested => file_dir.join(file.file_stem().unwrap_or_default()),
        };

        let mut depth: isize = 0;
        // Inline modules open at this point: (name, depth inside its braces).
        let mut inline: Vec<(String, isize)> = Vec::new();
        let mut pending_path: Option<String> = None;
        for line in text.lines() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if let Some(captures) = PATH_ATTR.captures(line) {
                pending_path = captures.get(1).map(|m| m.as_str().to_owned());
            } else if let Some(captures) = MOD_DECL.captures(line) {
                let name = captures.get(1).map_or("", |m| m.as_str()).to_owned();
                if captures.get(2).is_some_and(|m| m.as_str() == "{") {
                    // An inline module's body is in this file; only its
                    // name matters, for the declarations inside it.
                    pending_path = None;
                    inline.push((name, depth + 1));
                } else {
                    let child = resolve_child(
                        &file_dir,
                        &child_base,
                        &inline,
                        &name,
                        pending_path.take(),
                        read,
                    );
                    if read(&child).is_none() {
                        return Err(format!(
                            "{} declares `mod {name};`, and {} does not exist",
                            file.display(),
                            child.display()
                        ));
                    }
                    let child_kind = if child.file_name().is_some_and(|name| name == "mod.rs") {
                        ModuleFile::OwnsDir
                    } else {
                        ModuleFile::Nested
                    };
                    queue.push_back((child, child_kind));
                }
            } else if !trimmed.starts_with("#[") {
                pending_path = None;
            }
            depth += brace_delta(line);
            while inline.last().is_some_and(|(_, open)| depth < *open) {
                inline.pop();
            }
        }
    }
    Ok(reached)
}

/// The file one `mod name;` declaration names.
fn resolve_child(
    file_dir: &Path,
    child_base: &Path,
    inline: &[(String, isize)],
    name: &str,
    path_attr: Option<String>,
    read: &dyn Fn(&Path) -> Option<String>,
) -> PathBuf {
    let dir: PathBuf = child_base.join(
        inline
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<PathBuf>(),
    );
    let child = match path_attr {
        Some(path) if inline.is_empty() => file_dir.join(path),
        Some(path) => dir.join(path),
        None => {
            let flat = dir.join(format!("{name}.rs"));
            if read(&flat).is_some() {
                flat
            } else {
                dir.join(name).join("mod.rs")
            }
        }
    };
    normalize(&child)
}

/// Fold `.` and `..` components without touching the filesystem, so the same
/// file reached two ways is one entry.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Rule 4: each job the registry gives work to is run by its workflow job.
fn check_jobs_reach_ci(
    root: &Path,
    rules: &BTreeMap<String, Rule>,
    findings: &mut Findings,
) -> Result<()> {
    let text = std::fs::read_to_string(root.join(WORKFLOW))?;
    let workflow = crate::ci_artifact_flow::parse_workflow(&text)
        .map_err(|error| format!("{WORKFLOW}: {error}"))?;
    for job in CiJob::ALL {
        if assigned(job).next().is_none() {
            continue;
        }
        let job_id = job.workflow_job_id();
        let Some(workflow_job) = workflow.jobs.get(job_id) else {
            findings.push(format!(
                "{WORKFLOW}: has no job `{job_id}`, which runs the `{job}` test targets"
            ));
            continue;
        };
        let reached = reached_targets(
            rules,
            workflow_job
                .steps
                .iter()
                .filter_map(|step| step.run.as_deref())
                .flat_map(make_targets_named),
        );
        let found = reached
            .iter()
            .filter_map(|target| rules.get(target))
            .any(|rule| rule.recipe.iter().any(|line| runs_job(line, job)));
        if !found {
            findings.push(format!(
                "{WORKFLOW} job `{job_id}` never reaches `xtask -- test-targets run {job}` \
                 through its make steps, so the targets REGISTRY assigns to `{job}` run in \
                 no CI job"
            ));
        }
    }
    Ok(())
}

/// Set by scripts/no-model-downloads.sh, and only there: the run has no model
/// caches and no network. See [`CiJob::required_env`].
const NO_MODEL_DOWNLOADS_MARKER: &str = "BATCHALIGN_NO_MODEL_DOWNLOADS";

/// A recipe command that runs `job`'s targets: a `cargo run` of xtask with
/// `test-targets run <job>`, never an `echo` that merely mentions it.
fn runs_job(command: &str, job: CiJob) -> bool {
    static RUNNER: LazyLock<Regex> = LazyLock::new(|| {
        #[expect(
            clippy::expect_used,
            reason = "a literal pattern, checked by the tests"
        )]
        // `cargo` must be in command position: the start of the line (after
        // make's `@`, `-`, `+`) or after a shell separator, optionally behind
        // `NAME=value` environment assignments. Inside an `echo` argument it
        // is not, so a line that only mentions the runner does not match.
        // `[^;&|]*` keeps the match inside that one command. A launcher such
        // as scripts/no-model-downloads.sh may stand before `cargo`.
        Regex::new(
            r#"(?:^|&&|\|\||[;|])\s*[@+-]*\s*(?:[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|\S+)\s+)*(?:\S+\.sh\s+)?cargo\s+run\b[^;&|]*\bxtask\s+--\s+test-targets\s+run\s+([a-z]+)\b"#,
        )
        .expect("valid runner pattern")
    });
    RUNNER.captures_iter(command).any(|captures| {
        captures
            .get(1)
            .is_some_and(|word| word.as_str() == job.word())
    })
}

/// The make targets running `roots` runs: the roots and everything their
/// prerequisites and recipes call, transitively. Names with no rule (a file,
/// a typo) are kept, so a caller can report them.
fn reached_targets(
    rules: &BTreeMap<String, Rule>,
    roots: impl IntoIterator<Item = String>,
) -> BTreeSet<String> {
    let mut queue: VecDeque<String> = roots.into_iter().collect();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    while let Some(target) = queue.pop_front() {
        if !seen.insert(target.clone()) {
            continue;
        }
        if let Some(rule) = rules.get(&target) {
            queue.extend(rule.reaches());
        }
    }
    seen
}

/// The local pre-push gate's script; its `make` lines are what the gate runs.
const GATE_SCRIPT: &str = "scripts/gate.sh";

/// Rule 5: an excluded target's make entry point exists, and a gate-only
/// one is reached from the gate script.
fn check_exclusion_entry_points(
    root: &Path,
    rules: &BTreeMap<String, Rule>,
    findings: &mut Findings,
) -> Result<()> {
    let gate = std::fs::read_to_string(root.join(GATE_SCRIPT))?;
    let gate_reaches = reached_targets(rules, script_make_calls(&gate));
    for entry in REGISTRY {
        let Assignment::Excluded(exclusion) = entry.assignment else {
            continue;
        };
        match exclusion {
            Exclusion::OptIn { make_target, .. } | Exclusion::GateOnly { make_target, .. }
                if !rules.contains_key(make_target) =>
            {
                findings.push(format!(
                    "{}: its entry point `make {make_target}` is not a Makefile target",
                    entry.target
                ));
            }
            Exclusion::GateOnly { make_target, .. } if !gate_reaches.contains(make_target) => {
                findings.push(format!(
                    "{}: gate-only, and {GATE_SCRIPT} never reaches `make {make_target}`, so \
                     no gate or CI job runs it",
                    entry.target
                ));
            }
            Exclusion::OptIn { .. }
            | Exclusion::GateOnly { .. }
            | Exclusion::NotOnRunner { .. } => {}
        }
    }
    Ok(())
}

/// The make targets a shell script calls. A comment calls nothing: a whole
/// comment line is skipped and a trailing ` # ...` is cut, so commenting out
/// `make x` stops `x` being reached.
fn script_make_calls(script: &str) -> impl Iterator<Item = String> + '_ {
    script
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .map(|line| line.split_once(" #").map_or(line, |(code, _)| code))
        .flat_map(make_targets_named)
}

/// `make <target>` and `$(MAKE) <target>` references in a command line.
static MAKE_CALL: LazyLock<Regex> = LazyLock::new(|| {
    #[expect(
        clippy::expect_used,
        reason = "a literal pattern, checked by the tests"
    )]
    // A recipe line may open with make's own prefixes (`@` silent, `-` ignore
    // errors, `+` always run) right before the call.
    Regex::new(r"(?:^|[\s;&|(@+-])(?:make|\$\(MAKE\))\s+([A-Za-z0-9_][A-Za-z0-9_.-]*)")
        .expect("valid make-call pattern")
});

fn make_targets_named(command: &str) -> Vec<String> {
    MAKE_CALL
        .captures_iter(command)
        .filter_map(|captures| captures.get(1).map(|m| m.as_str().to_owned()))
        .collect()
}

/// One Makefile rule: what running its target also runs.
#[derive(Debug, Default)]
struct Rule {
    /// Targets named after the colon, which make runs first.
    prerequisites: Vec<String>,
    /// The recipe's commands, without their leading tab. Comment lines
    /// (`#`, `@#`) are not commands and are left out, so a commented-out
    /// runner line does not count as run.
    recipe: Vec<String>,
}

impl Rule {
    /// The targets running this one also runs: its prerequisites, and every
    /// `make` or `$(MAKE)` call in its recipe.
    fn reaches(&self) -> impl Iterator<Item = String> + '_ {
        self.prerequisites
            .iter()
            .cloned()
            .chain(self.recipe.iter().flat_map(|line| make_targets_named(line)))
    }
}

/// A Makefile's rules by target name. Assignments (`X := ...`, `X ?= ...`)
/// and special targets (`.PHONY`) are not rules; a trailing `# comment` on a
/// rule line is not a prerequisite.
fn make_rules(makefile: &str) -> BTreeMap<String, Rule> {
    let mut rules: BTreeMap<String, Rule> = BTreeMap::new();
    let mut current: Vec<String> = Vec::new();
    for line in makefile.lines() {
        if let Some(command) = line.strip_prefix('\t') {
            if command
                .trim_start_matches(['@', '-', '+', ' '])
                .starts_with('#')
            {
                continue;
            }
            for target in &current {
                rules
                    .entry(target.clone())
                    .or_default()
                    .recipe
                    .push(command.to_owned());
            }
            continue;
        }
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        current = Vec::new();
        let line = line.split_once('#').map_or(line, |(code, _)| code);
        if let Some((head, rest)) = line.split_once(':')
            && !rest.starts_with('=')
            && !head.contains('=')
            && !head.starts_with('.')
            && !head.trim().is_empty()
        {
            for target in head.split_whitespace() {
                let rule = rules.entry(target.to_owned()).or_default();
                rule.prerequisites
                    .extend(rest.split_whitespace().map(str::to_owned));
                current.push(target.to_owned());
            }
        }
    }
    rules
}

fn check(root: &Path) -> Result<()> {
    let metadata = crate::load_workspace_metadata()?;
    let rules = make_rules(&std::fs::read_to_string(root.join("Makefile"))?);
    let mut findings = Findings::new();
    check_registry_matches_metadata(&metadata, &mut findings);
    check_no_orphan_test_sources(root, &metadata, &mut findings);
    check_jobs_reach_ci(root, &rules, &mut findings)?;
    check_exclusion_entry_points(root, &rules, &mut findings)?;
    if findings.is_empty() {
        println!(
            "test-targets: all {} test-bearing targets are assigned and reached",
            REGISTRY.len()
        );
        Ok(())
    } else {
        Err(format!("test-targets check failed:\n  {}", findings.join("\n  ")).into())
    }
}

/// `xtask test-targets {check | list | run <job>}`.
pub fn main(root: &Path, args: &mut impl Iterator<Item = String>) -> Result<()> {
    let usage = || "usage: xtask test-targets {check | list | run <rust|worker>}".into();
    let command = args.next();
    let operand = args.next();
    if args.next().is_some() {
        return Err(usage());
    }
    match (command.as_deref(), operand.as_deref()) {
        (Some("check"), None) => check(root),
        (Some("list"), None) => {
            list();
            Ok(())
        }
        (Some("run"), Some(word)) => match CiJob::parse(word) {
            Some(job) => run_job(root, job),
            None => Err(usage()),
        },
        _ => Err(usage()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test state module-sources: an in-memory map from path to source text,
    // standing in for the filesystem, so the resolver's rules are observed
    // without creating files.

    fn sources(files: &[(&str, &str)]) -> impl Fn(&Path) -> Option<String> {
        let map: BTreeMap<PathBuf, String> = files
            .iter()
            .map(|(path, text)| (PathBuf::from(path), (*text).to_owned()))
            .collect();
        move |path: &Path| map.get(path).cloned()
    }

    /// Guards: the module-path rules that decide whether a test file is
    ///   compiled: `#[path]` beside a root, a non-`mod.rs` file's children in
    ///   its stem directory, `mod.rs` owning its directory, inline modules
    ///   adding directories, and an undeclared file left unreached, which is
    ///   the orphan the check exists to report.
    /// Kind: policy
    /// Not a type: the input is Rust source text on disk, outside any type
    ///   this crate owns; the rules are the language reference's, applied
    ///   to strings, and only running them on cases shows they are applied.
    /// State: [module-sources]
    /// Concurrency: none
    #[test]
    fn module_tree_follows_the_reference_rules_and_leaves_orphans_unreached() {
        let read = sources(&[
            (
                "t/suite.rs",
                "#[path = \"part.rs\"]\nmod part;\nmod common;\nmod inline_host {\n    mod nested;\n}\n",
            ),
            ("t/part.rs", "mod child;\n"),
            ("t/part/child.rs", "#[test]\nfn x() {}\n"),
            ("t/common/mod.rs", "pub mod helper;\n"),
            ("t/common/helper.rs", ""),
            ("t/inline_host/nested.rs", ""),
            ("t/orphan.rs", "#[test]\nfn never_runs() {}\n"),
        ]);
        let reached = module_tree(&[PathBuf::from("t/suite.rs")], &read).expect("resolves");
        let expected: BTreeSet<PathBuf> = [
            "t/suite.rs",
            "t/part.rs",
            "t/part/child.rs",
            "t/common/mod.rs",
            "t/common/helper.rs",
            "t/inline_host/nested.rs",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        assert_eq!(reached, expected);
    }

    /// Guards: a declaration naming a file that does not exist fails the
    ///   resolution instead of being skipped, so a broken path cannot shrink
    ///   the reached set and pass the check quietly.
    /// Kind: policy
    /// Not a type: the missing file is a fact about the source tree on disk,
    ///   which no type in xtask can hold; the resolver's refusal is the guard.
    /// State: [module-sources]
    /// Concurrency: none
    #[test]
    fn module_tree_refuses_a_declaration_without_its_file() {
        let read = sources(&[("t/suite.rs", "mod gone;\n")]);
        let error = module_tree(&[PathBuf::from("t/suite.rs")], &read).expect_err("refuses");
        assert!(error.contains("mod gone;"), "{error}");
    }

    /// Guards: the Makefile reading that rule 4 walks: variable assignments
    ///   and `.PHONY` are not taken for rules, a target reaches both its
    ///   prerequisites and the `make x` and `$(MAKE) x` calls in its recipe,
    ///   only a real `cargo run` of the runner counts as running a job, so a
    ///   commented-out runner line or an `echo` naming it does not, and a
    ///   commented-out `make` line in the gate script calls nothing.
    /// Kind: policy
    /// Not a type: the Makefile is text another tool interprets; no type in
    ///   xtask constrains what it contains, so the reading is shown on a
    ///   sample with each construct it must handle.
    /// State: none
    /// Concurrency: none
    #[test]
    fn make_rules_reach_prerequisites_and_only_real_runner_lines_count() {
        let rules = make_rules(
            ".PHONY: outer\nFLAGS := -D warnings\nouter: first # why first\n\t@$(MAKE) inner\n\
             inner:\n\t@# cargo run -q -p xtask -- test-targets run worker\n\
             \t@echo \"cargo run -q -p xtask -- test-targets run worker\"\n\
             \tscripts/no-model-downloads.sh cargo run -q -p xtask -- test-targets run rust\n\
             envd:\n\tpy=\"$$(uv run python -c 'import x; print(1)')\" && \
             V=\"$$py\" scripts/no-model-downloads.sh cargo run -q -p xtask -- test-targets run worker\n",
        );
        assert!(!rules.contains_key("FLAGS"));
        assert!(!rules.contains_key(".PHONY"));
        assert_eq!(
            rules["outer"].reaches().collect::<Vec<_>>(),
            vec!["first", "inner"]
        );
        assert_eq!(make_targets_named("cd x && make outer"), vec!["outer"]);
        let inner = &rules["inner"].recipe;
        assert!(inner.iter().any(|line| runs_job(line, CiJob::Rust)));
        assert!(!inner.iter().any(|line| runs_job(line, CiJob::Worker)));
        // The worker job's real shape: assignments before `cargo`, and a `;`
        // inside a quoted subshell earlier on the line.
        assert!(
            rules["envd"]
                .recipe
                .iter()
                .any(|line| runs_job(line, CiJob::Worker))
        );
        // The gate script: a commented-out call reaches nothing, and a
        // trailing comment naming a target does not call it.
        assert_eq!(
            script_make_calls("make a\n# make b\n  # make c\nmake d # not make e\n")
                .collect::<Vec<_>>(),
            vec!["a", "d"]
        );
    }
}
