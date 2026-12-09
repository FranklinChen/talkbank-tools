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
//! - a [`Split`] of one target between two jobs by a test-name substring,
//!   where one substring decides both halves, so they partition the target;
//! - an [`Exclusion`], which carries the reason and, for an opt-in suite, the
//!   make target that does run it.
//!
//! `xtask test-targets check` (run by `make lint`, so in CI and in the gate)
//! then refuses, against `cargo metadata` and the sources:
//!
//! 1. a test-bearing target the registry does not name (the drift above);
//! 2. a registry entry naming no target (a stale row hides nothing, but lies);
//! 3. a `.rs` file under a package's `tests/` directory that no test target's
//!    module tree reaches. `crates/batchalign` sets `autotests = false`, so a
//!    new `tests/foo.rs` is never compiled unless a suite declares it, and a
//!    test in it would never run anywhere;
//! 4. a job the registry assigns work to that its CI workflow job does not run,
//!    followed from the workflow's `make` steps through the Makefile's recipes,
//!    so deleting the runner line from a recipe cannot leave the table a label;
//! 5. an opt-in exclusion whose make target does not exist.
//!
//! ```mermaid
//! flowchart LR
//!     M[cargo metadata] --> C{check}
//!     R[REGISTRY] --> C
//!     S[tests/ sources] --> C
//!     W[workflows + Makefile] --> C
//!     R --> X[run job] --> T[cargo test per target]
//! ```
//!
//! # What it does not prove
//!
//! That a test passes, or that it is not `#[ignore]`d. An ignored test is
//! reported as ignored by the harness, and each one in this workspace carries
//! its reason in the attribute.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use regex::Regex;
use serde::Deserialize;

use crate::Result;
use crate::rust_scan::brace_delta;

// ---------------------------------------------------------------------------
// The registry's vocabulary
// ---------------------------------------------------------------------------

/// A CI job that runs Rust tests, named by the environment it provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

    /// The workflow file and job id that provide this environment.
    fn workflow_job(self) -> (&'static str, &'static str) {
        match self {
            Self::Rust => (".github/workflows/batchalign-rust.yml", "batchalign-rust"),
            Self::Worker => (
                ".github/workflows/batchalign-rust.yml",
                "batchalign-worker-integration",
            ),
        }
    }

    /// Environment variables the job must provide; the runner refuses to start
    /// without them rather than letting a test fall back to another
    /// interpreter.
    fn required_env(self) -> &'static [&'static str] {
        match self {
            Self::Rust => &[],
            Self::Worker => &["BATCHALIGN_PYTHON"],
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

/// One test-bearing target: package, kind and target name as Cargo names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TargetId {
    package: &'static str,
    kind: TargetKind,
    name: &'static str,
}

impl fmt::Display for TargetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} {}", self.package, self.kind.word(), self.name)
    }
}

/// One target split between two jobs by a test-name substring.
///
/// `cargo test` selects by substring and `--skip` deselects by the same rule,
/// so one substring used for both halves partitions the target: every test
/// runs in exactly one of the two jobs, and neither half can be edited apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split {
    substring: &'static str,
    /// Runs the tests whose names do not contain `substring`.
    without: CiJob,
    /// Runs the tests whose names do contain it.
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

/// One row of the registry.
#[derive(Debug, Clone, Copy)]
pub struct Entry {
    target: TargetId,
    assignment: Assignment,
    /// What the target needs from its machine, for the reader of `list`.
    needs: &'static str,
}

const fn entry(
    package: &'static str,
    kind: TargetKind,
    name: &'static str,
    assignment: Assignment,
    needs: &'static str,
) -> Entry {
    Entry {
        target: TargetId {
            package,
            kind,
            name,
        },
        assignment,
        needs,
    }
}

use Assignment::{Excluded, Run};
use CiJob::{Rust, Worker};
use TargetKind::{Bin, Lib, Test};

/// The substring naming the `batchalign` library tests that spawn a real
/// Python worker (`worker_roundtrip_*`).
const WORKER_ROUNDTRIP: &str = "worker_roundtrip_";

/// Every test-bearing target in the workspace. `check` keeps it complete.
pub const REGISTRY: &[Entry] = &[
    // -- batchalign-types ---------------------------------------------------
    entry(
        "batchalign-types",
        Lib,
        "batchalign_types",
        Run(Rust),
        "nothing",
    ),
    entry(
        "batchalign-types",
        Test,
        "envelope_null_extras",
        Run(Rust),
        "nothing",
    ),
    entry(
        "batchalign-types",
        Test,
        "rev_ai_job_id",
        Run(Rust),
        "nothing",
    ),
    // -- batchalign-core ----------------------------------------------------
    entry(
        "batchalign-core",
        Lib,
        "batchalign_core",
        Run(Rust),
        "nothing",
    ),
    // -- batchalign-fa-core -------------------------------------------------
    entry(
        "batchalign-fa-core",
        Lib,
        "batchalign_fa_core",
        Run(Rust),
        "nothing",
    ),
    // -- batchalign-transform -----------------------------------------------
    entry(
        "batchalign-transform",
        Lib,
        "batchalign_transform",
        Run(Rust),
        "nothing",
    ),
    entry(
        "batchalign-transform",
        Test,
        "morphotag_bug_red_tests",
        Run(Rust),
        "nothing",
    ),
    // -- batchalign-pyo3 ----------------------------------------------------
    entry(
        "batchalign-pyo3",
        Lib,
        "batchalign_core",
        Run(Rust),
        "libpython to link (PYO3_PYTHON)",
    ),
    // -- batchalign ---------------------------------------------------------
    entry(
        "batchalign",
        Lib,
        "batchalign",
        Assignment::Split(Split {
            substring: WORKER_ROUNDTRIP,
            without: Rust,
            with: Worker,
        }),
        "pinned ffmpeg; the worker_roundtrip_ tests also the Python worker environment",
    ),
    entry("batchalign", Bin, "batchalign3", Run(Rust), "nothing"),
    entry(
        "batchalign",
        Test,
        "contract_suite",
        Run(Rust),
        "the batchalign3 binary; pinned ffmpeg",
    ),
    entry(
        "batchalign",
        Test,
        "relative_output_dir",
        Run(Rust),
        "nothing",
    ),
    entry(
        "batchalign",
        Test,
        "cli_integration_suite",
        Run(Worker),
        "Python worker environment; the batchalign3 binary; pinned ffmpeg",
    ),
    entry(
        "batchalign",
        Test,
        "worker_integration_suite",
        Run(Worker),
        "Python worker environment; pinned ffmpeg",
    ),
    entry(
        "batchalign",
        Test,
        "stress",
        Run(Worker),
        "Python worker environment",
    ),
    entry(
        "batchalign",
        Test,
        "turmoil_net",
        Run(Worker),
        "Python worker environment",
    ),
    entry(
        "batchalign",
        Test,
        "gpu_concurrent_dispatch",
        Run(Worker),
        "Python worker environment",
    ),
    entry(
        "batchalign",
        Test,
        "ml_golden",
        Excluded(Exclusion::OptIn {
            make_target: "batchalign-test-ml-golden",
            reason: "real engines, multi-GB model weights and hosted-ASR credentials; \
                     behind the ml-golden feature",
        }),
        "model weights; credentials; network",
    ),
    // -- xtask --------------------------------------------------------------
    entry("xtask", Bin, "xtask", Run(Rust), "nothing"),
    // -- batchalign-dashboard-desktop ---------------------------------------
    entry(
        "batchalign-dashboard-desktop",
        Bin,
        "batchalign-dashboard-desktop",
        Excluded(Exclusion::NotOnRunner {
            reason: "the experimental Tauri shell links GTK and WebKit, which the \
                     ubuntu runner does not provide; outside CI's supported package set",
        }),
        "GTK and WebKit system libraries",
    ),
];

// ---------------------------------------------------------------------------
// Running a job
// ---------------------------------------------------------------------------

/// One `cargo test` invocation derived from the registry.
struct Invocation {
    target: TargetId,
    harness_args: Vec<&'static str>,
}

impl Invocation {
    fn cargo_args(&self) -> Vec<String> {
        let mut args = vec![
            "test".to_owned(),
            "--locked".to_owned(),
            "-q".to_owned(),
            "-p".to_owned(),
            self.target.package.to_owned(),
        ];
        match self.target.kind {
            TargetKind::Lib => args.push("--lib".to_owned()),
            TargetKind::Bin => {
                args.push("--bin".to_owned());
                args.push(self.target.name.to_owned());
            }
            TargetKind::Test => {
                args.push("--test".to_owned());
                args.push(self.target.name.to_owned());
            }
        }
        if !self.harness_args.is_empty() {
            args.push("--".to_owned());
            args.extend(self.harness_args.iter().map(|arg| (*arg).to_owned()));
        }
        args
    }
}

/// The invocations one job runs, in registry order.
fn invocations(job: CiJob) -> Vec<Invocation> {
    REGISTRY
        .iter()
        .filter_map(|entry| {
            let harness_args = match entry.assignment {
                Assignment::Run(assigned) if assigned == job => Vec::new(),
                Assignment::Split(split) if split.without == job => {
                    vec!["--skip", split.substring]
                }
                Assignment::Split(split) if split.with == job => vec![split.substring],
                Assignment::Run(..) | Assignment::Split(_) | Assignment::Excluded(_) => {
                    return None;
                }
            };
            Some(Invocation {
                target: entry.target,
                harness_args,
            })
        })
        .collect()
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

    let mut results: Vec<(TargetId, Duration, bool)> = Vec::new();
    for invocation in invocations(job) {
        let args = invocation.cargo_args();
        println!(
            "==> [{job}] {}: cargo {}",
            invocation.target,
            args.join(" ")
        );
        let started = Instant::now();
        let status = Command::new("cargo")
            .args(&args)
            .current_dir(root)
            .status()?;
        results.push((invocation.target, started.elapsed(), status.success()));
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

/// Print the registry as a table: target, assignment, needs.
fn list() {
    for entry in REGISTRY {
        let assignment = match entry.assignment {
            Assignment::Run(job) => format!("job {job}"),
            Assignment::Split(split) => format!(
                "jobs {} (without `{}`) and {} (with it)",
                split.without, split.substring, split.with
            ),
            Assignment::Excluded(Exclusion::OptIn {
                make_target,
                reason,
            }) => format!("opt-in, make {make_target} ({reason})"),
            Assignment::Excluded(Exclusion::NotOnRunner { reason }) => {
                format!("not in CI ({reason})")
            }
        };
        println!("{}\t{assignment}\tneeds: {}", entry.target, entry.needs);
    }
}

// ---------------------------------------------------------------------------
// The check
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct Metadata {
    packages: Vec<MetadataPackage>,
}

#[derive(Debug, Deserialize)]
struct MetadataPackage {
    name: String,
    manifest_path: PathBuf,
    targets: Vec<MetadataTarget>,
}

#[derive(Debug, Deserialize)]
struct MetadataTarget {
    name: String,
    kind: Vec<String>,
    src_path: PathBuf,
    /// Whether `cargo test` runs this target by default. Examples and benches
    /// say false unless their manifest opts in.
    test: bool,
}

fn load_metadata(root: &Path) -> Result<Metadata> {
    let output = Command::new("cargo")
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .current_dir(root)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

/// A finding of the check, printed one per line.
type Findings = Vec<String>;

/// Rules 1 and 2: the registry and the workspace name the same targets.
fn check_registry_matches_metadata(metadata: &Metadata, findings: &mut Findings) {
    let mut registry: BTreeMap<(String, TargetKind, String), usize> = BTreeMap::new();
    for entry in REGISTRY {
        let key = (
            entry.target.package.to_owned(),
            entry.target.kind,
            entry.target.name.to_owned(),
        );
        *registry.entry(key).or_default() += 1;
    }
    for ((package, kind, name), count) in &registry {
        if *count > 1 {
            findings.push(format!(
                "{package} {} {name}: listed {count} times in the registry; one row per target",
                kind.word()
            ));
        }
    }

    let mut workspace: BTreeSet<(String, TargetKind, String)> = BTreeSet::new();
    for package in &metadata.packages {
        for target in package.targets.iter().filter(|target| target.test) {
            match TargetKind::from_metadata(&target.kind) {
                Some(kind) => {
                    workspace.insert((package.name.clone(), kind, target.name.clone()));
                }
                None => findings.push(format!(
                    "{} target {} (kind {:?}) runs under `cargo test`, and the registry \
                     models no such kind; extend TargetKind",
                    package.name, target.name, target.kind
                )),
            }
        }
    }

    for (package, kind, name) in &workspace {
        if !registry.contains_key(&(package.clone(), *kind, name.clone())) {
            findings.push(format!(
                "{package} {} {name}: a test target no CI job runs; add it to REGISTRY in \
                 xtask/src/test_targets.rs with the job whose environment it needs",
                kind.word()
            ));
        }
    }
    for key in registry.keys() {
        if !workspace.contains(key) {
            findings.push(format!(
                "{} {} {}: in REGISTRY but not a test target of the workspace; remove the row",
                key.0,
                key.1.word(),
                key.2
            ));
        }
    }
}

/// Rule 3: every `.rs` file under a package's `tests/` is compiled by a test
/// target.
fn check_no_orphan_test_sources(root: &Path, metadata: &Metadata, findings: &mut Findings) {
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

/// The source files reached from `roots` (crate root files) by following
/// out-of-line module declarations, by the reference's rules for module
/// source paths:
///
/// - a crate root or `mod.rs` file owns its directory: `mod x;` is `x.rs` or
///   `x/mod.rs` beside it; any other file `foo.rs` places its children in
///   `foo/`;
/// - `#[path = "p"]` outside an inline module is relative to the declaring
///   file's directory; inside inline modules it is relative to that directory
///   (plus the file's stem for a non-`mod.rs` file) and the inline modules'
///   names.
///
/// Line-based, like the other xtask scans: a declaration must start its line.
/// A declaration whose file does not exist is an error, never a silent skip.
fn module_tree(
    roots: &[PathBuf],
    read: &dyn Fn(&Path) -> Option<String>,
) -> std::result::Result<BTreeSet<PathBuf>, String> {
    let mut reached: BTreeSet<PathBuf> = BTreeSet::new();
    // (file, owns its directory)
    let mut queue: VecDeque<(PathBuf, bool)> =
        roots.iter().map(|root| (root.clone(), true)).collect();
    while let Some((file, owns_dir)) = queue.pop_front() {
        if !reached.insert(file.clone()) {
            continue;
        }
        let text = read(&file).ok_or_else(|| format!("cannot read {}", file.display()))?;
        let file_dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
        // Where `mod x;` children of this file live, before inline modules.
        let child_base = if owns_dir {
            file_dir.clone()
        } else {
            let stem = file
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .unwrap_or_default();
            file_dir.join(stem)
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
                let opens_inline = captures.get(2).is_some_and(|m| m.as_str() == "{");
                let inline_dirs: PathBuf = inline.iter().map(|(name, _)| name.as_str()).collect();
                if opens_inline {
                    // An inline module's body is in this file; only its
                    // name matters, for the declarations inside it.
                    pending_path = None;
                    inline.push((name, depth + 1));
                } else {
                    let child = match pending_path.take() {
                        Some(path) if inline.is_empty() => file_dir.join(path),
                        Some(path) => child_base.join(&inline_dirs).join(path),
                        None => {
                            let dir = child_base.join(&inline_dirs);
                            let flat = dir.join(format!("{name}.rs"));
                            if read(&flat).is_some() {
                                flat
                            } else {
                                dir.join(&name).join("mod.rs")
                            }
                        }
                    };
                    let child = normalize(&child);
                    if read(&child).is_none() {
                        return Err(format!(
                            "{} declares `mod {name};`, and {} does not exist",
                            file.display(),
                            child.display()
                        ));
                    }
                    let child_owns_dir = child.file_name().is_some_and(|name| name == "mod.rs");
                    queue.push_back((child, child_owns_dir));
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
fn check_jobs_reach_ci(root: &Path, findings: &mut Findings) -> Result<()> {
    let makefile = std::fs::read_to_string(root.join("Makefile"))?;
    let rules = make_rules(&makefile);
    for job in CiJob::ALL {
        if invocations(job).is_empty() {
            continue;
        }
        let (workflow_file, job_id) = job.workflow_job();
        let text = std::fs::read_to_string(root.join(workflow_file))?;
        let workflow: Workflow = yaml_serde::from_str(&text)
            .map_err(|error| format!("{workflow_file}: cannot parse: {error}"))?;
        let Some(workflow_job) = workflow.jobs.get(job_id) else {
            findings.push(format!(
                "{workflow_file}: has no job `{job_id}`, which runs the `{job}` test targets"
            ));
            continue;
        };
        let mut queue: VecDeque<String> = workflow_job
            .steps
            .iter()
            .filter_map(|step| step.run.as_deref())
            .flat_map(make_targets_named)
            .collect();
        let needle = format!("test-targets run {job}");
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut found = false;
        while let Some(target) = queue.pop_front() {
            if !seen.insert(target.clone()) {
                continue;
            }
            let Some(rule) = rules.get(&target) else {
                continue;
            };
            found |= rule.recipe.iter().any(|line| line.contains(&needle));
            queue.extend(rule.reaches());
        }
        if !found {
            findings.push(format!(
                "{workflow_file} job `{job_id}` never reaches `{needle}` through its make \
                 steps, so the targets REGISTRY assigns to `{job}` run in no CI job"
            ));
        }
    }
    Ok(())
}

/// Rule 5: an opt-in exclusion names a make target that exists.
fn check_opt_in_targets_exist(root: &Path, findings: &mut Findings) -> Result<()> {
    let makefile = std::fs::read_to_string(root.join("Makefile"))?;
    let rules = make_rules(&makefile);
    for entry in REGISTRY {
        if let Assignment::Excluded(Exclusion::OptIn { make_target, .. }) = entry.assignment
            && !rules.contains_key(make_target)
        {
            findings.push(format!(
                "{}: its opt-in entry point `make {make_target}` is not a Makefile target",
                entry.target
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct Workflow {
    #[serde(default)]
    jobs: BTreeMap<String, WorkflowJob>,
}

#[derive(Debug, Deserialize)]
struct WorkflowJob {
    #[serde(default)]
    steps: Vec<WorkflowStep>,
}

#[derive(Debug, Deserialize)]
struct WorkflowStep {
    #[serde(default)]
    run: Option<String>,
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
    /// The recipe's command lines, without their leading tab.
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
/// and special targets (`.PHONY`) are not rules.
fn make_rules(makefile: &str) -> BTreeMap<String, Rule> {
    let mut rules: BTreeMap<String, Rule> = BTreeMap::new();
    let mut current: Vec<String> = Vec::new();
    for line in makefile.lines() {
        if let Some(command) = line.strip_prefix('\t') {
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
    let metadata = load_metadata(root)?;
    let mut findings = Findings::new();
    check_registry_matches_metadata(&metadata, &mut findings);
    check_no_orphan_test_sources(root, &metadata, &mut findings);
    check_jobs_reach_ci(root, &mut findings)?;
    check_opt_in_targets_exist(root, &mut findings)?;
    if findings.is_empty() {
        let counted = REGISTRY.len();
        println!("test-targets: all {counted} test-bearing targets are assigned and reached");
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
    ///   and `.PHONY` are not taken for rules, and a target reaches both its
    ///   prerequisites and the `make x` and `$(MAKE) x` calls in its recipe,
    ///   so the walk from a workflow step finds the runner line however the
    ///   targets are nested.
    /// Kind: policy
    /// Not a type: the Makefile is text another tool interprets; no type in
    ///   xtask constrains what it contains, so the reading is shown on a
    ///   sample with each construct it must handle.
    /// State: none
    /// Concurrency: none
    #[test]
    fn make_rules_reach_prerequisites_and_recipe_calls() {
        let rules = make_rules(
            ".PHONY: outer\nFLAGS := -D warnings\nouter: first\n\t@$(MAKE) inner\n\
             inner:\n\tcargo run -p xtask -- test-targets run rust\n",
        );
        assert!(!rules.contains_key("FLAGS"));
        assert!(!rules.contains_key(".PHONY"));
        assert_eq!(
            rules["outer"].reaches().collect::<Vec<_>>(),
            vec!["first", "inner"]
        );
        assert_eq!(make_targets_named("cd x && make outer"), vec!["outer"]);
        assert!(rules["inner"].recipe[0].contains("test-targets run rust"));
    }
}
