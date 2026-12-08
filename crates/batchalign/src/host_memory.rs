//! Host-wide memory coordination across local batchalign3 processes.
//!
//! The Rust server can be only one memory consumer on a machine that also runs
//! other batchalign3 ports, CLI daemons, tests, or unrelated inference tools.
//! This module provides a small machine-local coordination ledger so
//! participating batchalign3 processes can serialize worker startups, reserve
//! each model a worker loads, and conservatively reserve job execution memory
//! on shared hosts.
//!
//! # What a lease counts
//!
//! Admission compares the reservations with the memory the operating system
//! reports AVAILABLE now. Memory a worker has already taken is gone from that
//! reading, so a lease counts only what its holder has not yet taken: a
//! worker-startup lease counts the process baseline until the worker is ready
//! and is then dropped; a model-load lease counts the model while it loads and,
//! once the worker confirms the load, only the activation margin the model
//! has yet to use (`HostMemoryLease::settler`). Counting a resident model in
//! full would count it twice, once in the reading and once in the ledger, and
//! a load waiting with no deadline behind that phantom would wait for memory
//! the host has.
//!
//! # Queued waits
//!
//! A worker startup or a model load that the host cannot fit now queues
//! ([`HostMemoryCoordinator::queue_for_lease`]): it has no deadline, says it is
//! waiting (a log line when it queues, a warning every
//! [`QUEUED_LEASE_REPORT_INTERVAL`], and its [`QueuedLeaseObserver`]), and ends
//! when the lease is granted, when the request is refused for good (one larger
//! than the machine, an unreadable host or ledger), or when its future is
//! dropped (a cancelled job). Real-model test locks and job execution plans
//! keep a bounded wait ([`BoundedWait`]); a job that cannot fit is
//! re-queued by the runner rather than waiting inside it.

use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sysinfo::{Pid, ProcessesToUpdate, System};
use uuid::Uuid;

use crate::api::{MachineTime, MemoryMb, NumWorkers, ReleasedCommand, WorkerLanguage};
use crate::config::{ServerConfig, WorkerStartupLimit};
use crate::runtime;
use crate::worker::WorkerPid;
use crate::worker::WorkerProfile;

const DEFAULT_LOCK_POLL: Duration = Duration::from_secs(1);
const DEFAULT_TEST_LOCK_TIMEOUT: Duration = Duration::from_secs(15 * 60);

/// How often a queued lease wait retries the ledger.
const QUEUED_LEASE_POLL: Duration = Duration::from_secs(1);

/// How often a queued lease wait warns that it is still waiting.
///
/// Shorter than the saturated-pool checkout report (300 s): a pool queue
/// behind long requests is ordinary, while a host that cannot fit a model
/// is worth an operator's attention within a minute.
pub const QUEUED_LEASE_REPORT_INTERVAL: Duration = Duration::from_secs(60);

pub use crate::types::response::HostMemoryPressureLevel;

/// Where the memory and load figures behind a spawn decision come from.
///
/// Every admission, spawn, ledger and eviction decision reads the host
/// through this value, never through [`read_system_memory`] directly. It is
/// fixed where the host is composed ([`HostSnapshot`]): `read` takes the live
/// machine, `for_tests` declares one. A test that read the real machine had
/// an outcome that depended on it: a fixture that fit a 256 GB workstation
/// was refused on a 16 GB CI runner, and the gates that guarded against that
/// were switched off in tests rather than made deterministic.
///
/// [`HostSnapshot`]: crate::host_facts::HostSnapshot
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostReadings {
    /// The machine this process runs on, read at each decision.
    Live,
    /// A fixed machine, so the same decisions are made on every machine that
    /// runs them.
    Declared(DeclaredHost),
}

/// The most memory this host can ever offer a reservation, before its
/// reserve is kept free: the one bound that both "could this request ever
/// fit" decisions read (worker lease admission and FA request feasibility),
/// so they cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostCeiling(MemoryMb);

impl HostCeiling {
    /// A stated ceiling, for tests of the decisions that read one.
    #[cfg(test)]
    pub(crate) const fn for_tests(mb: u64) -> Self {
        Self(MemoryMb(mb))
    }

    /// The bound in MB.
    #[must_use]
    pub const fn mb(self) -> MemoryMb {
        self.0
    }

    /// Whether `needed` can ever be granted here with `reserve` kept free.
    #[must_use]
    pub const fn admits(self, needed: MemoryMb, reserve: MemoryMb) -> bool {
        needed.0.saturating_add(reserve.0) <= self.0.0
    }
}

impl HostReadings {
    /// The most this host can ever offer: a live machine's total RAM, since
    /// other processes can free what they hold, and a declared machine's
    /// available RAM, since an idle declared host never frees more.
    ///
    /// Taken from the same reading the decision uses, so the ceiling and the
    /// available figure beside it describe one moment.
    #[must_use]
    pub const fn ceiling_of(&self, memory: SystemMemory) -> HostCeiling {
        HostCeiling(match self {
            Self::Live => memory.total_mb,
            Self::Declared(_) => memory.available_mb,
        })
    }

    /// Total and available RAM, as this source reports them now.
    pub fn memory(&self) -> Result<SystemMemory, HostUnreadable> {
        match self {
            Self::Live => read_system_memory(),
            Self::Declared(host) => Ok(host.memory),
        }
    }

    /// The 1-minute load average. A declared host is idle.
    pub fn load_average_1m(&self) -> Result<f64, sysinfo::Error> {
        match self {
            Self::Live => Ok(System::load_average()?.one),
            Self::Declared(_) => Ok(0.0),
        }
    }

    /// Logical CPUs: the CPU gate's saturation threshold.
    #[must_use]
    pub fn logical_cpus(&self) -> u32 {
        match self {
            // One CPU when the count is unreadable: a daemon that cannot
            // read it has larger problems, and one keeps the gate meaningful.
            Self::Live => std::thread::available_parallelism()
                .map(|count| u32::try_from(count.get()).unwrap_or(u32::MAX))
                .unwrap_or(1),
            Self::Declared(host) => host.logical_cpus,
        }
    }
}

/// A machine stated rather than measured: the memory and CPU count of a
/// declared [`HostFacts`], idle.
///
/// [`HostFacts`]: crate::host_facts::HostFacts
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredHost {
    memory: SystemMemory,
    logical_cpus: u32,
}

impl DeclaredHost {
    /// The host the facts describe.
    #[must_use]
    pub(crate) const fn from_facts(facts: &crate::host_facts::HostFacts) -> Self {
        Self {
            memory: SystemMemory {
                total_mb: MemoryMb(facts.ram_total_mb),
                available_mb: MemoryMb(facts.ram_available_mb),
            },
            logical_cpus: facts.cpu_logical_count,
        }
    }
}

/// Runtime-owned configuration for the machine-local memory ledger.
///
/// Which host the ledger's decisions read is not here: it is the
/// [`HostReadings`] the coordinator is built with, from the same host
/// snapshot as everything else a runtime decides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMemoryRuntimeConfig {
    /// Shared ledger path used by local batchalign3 processes on this host.
    pub coordinator_path: PathBuf,
    /// Minimum free memory to preserve after reservations are granted.
    pub reserve_mb: MemoryMb,
    /// Maximum concurrent worker/model startups allowed across the host;
    /// at least one by type.
    pub max_concurrent_worker_startups: WorkerStartupLimit,
}

impl HostMemoryRuntimeConfig {
    /// Build runtime config from explicit sources.
    #[must_use]
    pub const fn from_sources(
        coordinator_path: PathBuf,
        reserve_mb: MemoryMb,
        max_concurrent_worker_startups: WorkerStartupLimit,
    ) -> Self {
        Self {
            coordinator_path,
            reserve_mb,
            max_concurrent_worker_startups,
        }
    }
}

/// The environment variable naming a process's host-memory ledger file.
///
/// Read once, by [`default_host_memory_ledger_path`]. A test harness that
/// starts `batchalign3` as a child hands it a private ledger by setting this
/// on that child's `Command`; nothing sets it on its own process.
pub const HOST_MEMORY_LEDGER_ENV: &str = "BATCHALIGN_HOST_MEMORY_LEDGER";

/// Default machine-local ledger path for host memory coordination: the
/// file every batchalign3 process on this machine shares, unless
/// [`HOST_MEMORY_LEDGER_ENV`] names another.
#[must_use]
pub fn default_host_memory_ledger_path() -> PathBuf {
    if let Some(explicit) = std::env::var_os(HOST_MEMORY_LEDGER_ENV) {
        return PathBuf::from(explicit);
    }
    let suffix = host_ledger_suffix();
    std::env::temp_dir().join(format!("batchalign3-host-memory-{suffix}.json"))
}

/// Which process-private ledger a test process uses.
///
/// Two, never one: an in-process declared host decides on declared memory,
/// and child `batchalign3` processes decide on the live machine, so leases
/// taken against one must never be counted against the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrivateLedger {
    /// The declared test host's ledger (`HostSnapshot::for_tests`).
    DeclaredHost,
    /// The ledger a test harness hands its child `batchalign3` processes.
    ChildProcesses,
}

/// This process's private ledger file for `which`, emptied the first time
/// it is named in this process.
///
/// Private to the process because concurrent test binaries must not see
/// each other's leases, and emptied once because a file left by an earlier
/// process with the same PID would carry leases that look like ours.
///
/// This replaced a `Once`-guarded `set_var` of [`HOST_MEMORY_LEDGER_ENV`]
/// on the test process itself, which every test entry point had to call
/// before anything built a ledger (about twenty call sites, one forgotten
/// call away from sharing the machine's ledger). The declared host now
/// names its own ledger, and a child is handed its ledger explicitly.
#[doc(hidden)]
pub fn private_test_ledger_path(which: PrivateLedger) -> PathBuf {
    static DECLARED_HOST: LazyLock<PathBuf> =
        LazyLock::new(|| fresh_private_ledger("declared-host"));
    static CHILD_PROCESSES: LazyLock<PathBuf> =
        LazyLock::new(|| fresh_private_ledger("child-processes"));
    match which {
        PrivateLedger::DeclaredHost => DECLARED_HOST.clone(),
        PrivateLedger::ChildProcesses => CHILD_PROCESSES.clone(),
    }
}

/// A ledger path private to this process, with any earlier file removed.
fn fresh_private_ledger(purpose: &str) -> PathBuf {
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("batchalign3-host-memory-{purpose}-{pid}.json"));
    // Absent is the expected case; any other failure leaves a stale file
    // whose leases the ledger's own pruning will still reclaim.
    if let Err(error) = std::fs::remove_file(&path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(%error, path = %path.display(), "could not empty a private test ledger");
    }
    path
}

/// Summary of the current host-memory coordination state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    /// Total physical memory observed by the OS.
    pub total_mb: MemoryMb,
    /// The most this host can ever offer ([`HostCeiling`]): what physical
    /// feasibility is judged against.
    pub ceiling: HostCeiling,
    /// Currently available memory observed by the OS.
    pub available_mb: MemoryMb,
    /// Reserved low-water-mark that the coordinator keeps free.
    pub reserve_mb: MemoryMb,
    /// Sum of active reservation amounts recorded in the ledger.
    pub active_reserved_mb: MemoryMb,
    /// Number of active startup leases.
    pub startup_leases: usize,
    /// Number of active job-execution leases.
    pub job_execution_leases: usize,
    /// Number of active machine-wide ML test locks.
    pub ml_test_locks: usize,
    /// Human-readable lease labels for operator debugging.
    pub active_lease_labels: Vec<String>,
    /// Pressure level derived from the snapshot.
    pub pressure_level: HostMemoryPressureLevel,
}

/// One acquired host-memory lease. Releasing the lease removes it from the
/// machine-local ledger.
#[derive(Debug)]
pub struct HostMemoryLease {
    ledger_path: PathBuf,
    lease_id: String,
    released: bool,
}

impl HostMemoryLease {
    const fn new(ledger_path: PathBuf, lease_id: String) -> Self {
        Self {
            ledger_path,
            lease_id,
            released: false,
        }
    }

    /// Release the lease immediately.
    pub fn release(mut self) {
        self.release_internal();
    }

    /// Tag this lease with the worker subprocess PID it represents.
    ///
    /// Why this exists: when the daemon acquires a worker-startup lease,
    /// it doesn't yet have the worker's PID, the spawn happens after
    /// the reservation is granted. Once `Child::id()` is available, the
    /// caller calls `set_worker_pid(child_pid)` so the lease record
    /// records the worker, not the daemon. From that point on,
    /// `prune_stale_leases` uses the worker's liveness to decide whether
    /// to retain the lease, closing the Bug 2 (ghost-slot) accounting
    /// drift that wedged a development host (the historical "Bug 2" incident).
    ///
    /// Returns `Ok(())` on successful update, or `HostMemoryError` if
    /// the ledger could not be locked or rewritten. The lease's
    /// `released` state is unchanged.
    pub fn set_worker_pid(&self, worker_pid: WorkerPid) -> Result<(), HostMemoryError> {
        let path = self.ledger_path.clone();
        let lease_id = self.lease_id.clone();
        with_locked_ledger(&path, move |ledger: &mut MemoryLedger| {
            for lease in ledger.leases.iter_mut() {
                if lease.id == lease_id {
                    lease.worker_pid = Some(worker_pid);
                    return Ok(());
                }
            }
            // Lease was already pruned (e.g., daemon-side bookkeeping
            // already dropped it). Treat as a no-op rather than an
            // error: the caller's intent (associate this lease with a
            // worker PID) is satisfied vacuously.
            Ok(())
        })
    }

    /// What changing this lease's reservation in place needs, detached from
    /// the lease ([`LeaseSettler::settle`]): the transition from a model
    /// loading (counted in full) to a model resident (counted at what it has
    /// yet to use), see the module docs. Detached so the blocking pool can
    /// run it while the lease stays with its owner, and a settle that never
    /// runs cannot take the lease with it.
    #[must_use]
    pub fn settler(&self) -> LeaseSettler {
        LeaseSettler {
            ledger_path: self.ledger_path.clone(),
            lease_id: self.lease_id.clone(),
        }
    }

    fn release_internal(&mut self) {
        if self.released {
            return;
        }
        let path = self.ledger_path.clone();
        let lease_id = self.lease_id.clone();
        let _ = with_locked_ledger(&path, |ledger| {
            ledger.leases.retain(|lease| lease.id != lease_id);
            Ok::<(), UnusableHost>(())
        });
        self.released = true;
    }
}

impl Drop for HostMemoryLease {
    fn drop(&mut self) {
        self.release_internal();
    }
}

/// Settles one lease's reservation ([`HostMemoryLease::settler`]) from a
/// thread other than its owner's. Best effort, like
/// [`HostMemoryLease::set_worker_pid`]: a ledger that cannot be rewritten
/// keeps the larger reservation, which over-reserves and never
/// under-reserves. Blocking file I/O.
#[derive(Debug)]
pub struct LeaseSettler {
    ledger_path: PathBuf,
    lease_id: String,
}

impl LeaseSettler {
    /// Rewrite the lease's reservation to `reserved`. A lease already gone
    /// (released, or pruned with its dead worker) has nothing to settle.
    pub fn settle(self, reserved: MemoryMb) -> Result<(), HostMemoryError> {
        let Self {
            ledger_path,
            lease_id,
        } = self;
        with_locked_ledger(&ledger_path, move |ledger: &mut MemoryLedger| {
            if let Some(lease) = ledger.leases.iter_mut().find(|lease| lease.id == lease_id) {
                lease.reserved_mb = reserved;
            }
            Ok(())
        })
    }
}

/// A machine-local exclusive lock for real-model ML tests.
pub struct MachineMlTestLock {
    _lease: HostMemoryLease,
}

impl MachineMlTestLock {
    /// Acquire the machine-wide ML test lock, waiting until other local test
    /// binaries release it.
    pub fn acquire(label: &str) -> Result<Self, BoundedRefusal> {
        // Live: ML tests load real models, so the lock is taken on the
        // machine that has to hold them.
        let coordinator = crate::host_facts::HostSnapshot::read(&ServerConfig::default())
            .map_err(|unreadable| BoundedRefusal::Final(FinalRefusal::Unusable(unreadable.into())))?
            .memory_coordinator();
        let lease = coordinator.acquire_ml_test_lock(
            label,
            DEFAULT_TEST_LOCK_TIMEOUT,
            DEFAULT_LOCK_POLL,
        )?;
        Ok(Self { _lease: lease })
    }
}

/// Result of planning one job's host-memory execution reservation.
pub struct JobExecutionPlan {
    /// File-level worker count granted for this job under current host pressure.
    pub granted_workers: NumWorkers,
    /// Original requested worker count before host-memory clamping.
    pub requested_workers: NumWorkers,
    /// Reservation held for the duration of the job.
    pub lease: HostMemoryLease,
    /// Total reserved memory for the job execution window.
    pub reserved_mb: MemoryMb,
}

/// Errors raised by the host-memory coordinator.
#[derive(Debug, thiserror::Error)]
pub enum HostMemoryError {
    /// The host or the ledger cannot be used for any decision.
    #[error(transparent)]
    Unusable(#[from] UnusableHost),
    /// The host reserve would be exceeded by the requested reservation.
    #[error(
        "host-memory reserve would be exceeded for {label}: {available_mb} MB available, \
         {pending_reserved_mb} MB already reserved, {requested_mb} MB requested, \
         {reserve_mb} MB reserved for host headroom (total RAM: {total_mb} MB)"
    )]
    CapacityRejected {
        /// Human-readable request label.
        label: String,
        /// Current available memory from the OS snapshot.
        available_mb: u64,
        /// Sum of active reservation amounts in the ledger.
        pending_reserved_mb: u64,
        /// Requested additional reservation.
        requested_mb: u64,
        /// Configured reserve that must remain free.
        reserve_mb: u64,
        /// Total physical RAM observed on this machine.
        total_mb: u64,
    },
    /// Another local process is already using the exclusive ML test lock.
    #[error("machine-wide ML test lock is already held by {holders:?}")]
    MlTestLockBusy {
        /// Labels of active lock holders.
        holders: Vec<String>,
    },
    /// The host-wide startup limit is currently saturated.
    #[error(
        "worker startup slots busy for {label}: {active_slots}/{max_slots} local startup slots in use"
    )]
    StartupSlotsBusy {
        /// Human-readable request label.
        label: String,
        /// Number of active startup slots.
        active_slots: usize,
        /// Configured host-wide startup slot limit.
        max_slots: usize,
    },
    /// The request can never fit this host ([`NeverFits`]).
    #[error(transparent)]
    NeverFits(NeverFits),
}

/// A request that, with the models its own worker keeps resident, is more
/// than this host can ever offer with its reserve kept free. Those models
/// cannot be freed while it waits, so no wait fits it. One record, carried
/// by every type that reports it, so the numbers and their sentence exist
/// once.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "{label} needs {needed_mb} MB of host memory; this host can ever offer {ceiling_mb} MB \
     with {reserve_mb} MB kept free"
)]
pub struct NeverFits {
    /// Human-readable request label.
    pub label: String,
    /// The request plus the models its own worker keeps resident.
    pub needed_mb: u64,
    /// The host's ceiling ([`HostCeiling`]).
    pub ceiling_mb: u64,
    /// The reserve kept free.
    pub reserve_mb: u64,
}

/// Why a queued wait stopped without a grant: no waiting could change it.
/// A closed type of its own, so a congestion (a full host, a busy startup
/// slot, a held test lock) cannot be reported as a stop, and a queued wait,
/// which has no deadline, cannot report a timeout.
#[derive(Debug, thiserror::Error)]
pub enum FinalRefusal {
    /// The request can never fit this host.
    #[error(transparent)]
    NeverFits(NeverFits),
    /// The host or the ledger cannot be read or written.
    #[error(transparent)]
    Unusable(UnusableHost),
}

/// A bounded wait (a real-model test lock, a job execution plan) that ran out
/// of time while its refusal could still have cleared.
#[derive(Debug, thiserror::Error)]
#[error("timed out waiting for host-memory capacity for {label} after {waited_s}s: {last_reason}")]
pub struct WaitExpired {
    /// Human-readable request label.
    pub label: String,
    /// Timeout window in seconds.
    pub waited_s: u64,
    /// Last congestion observed while waiting.
    pub last_reason: String,
}

/// Why a bounded wait stopped without a grant.
#[derive(Debug, thiserror::Error)]
pub enum BoundedRefusal {
    /// A refusal no waiting could change.
    #[error(transparent)]
    Final(FinalRefusal),
    /// The wait's deadline passed while it was congested.
    #[error(transparent)]
    TimedOut(WaitExpired),
}

impl From<HostUnreadable> for HostMemoryError {
    fn from(unreadable: HostUnreadable) -> Self {
        Self::Unusable(UnusableHost::Unreadable(unreadable))
    }
}

/// A host or ledger the coordinator cannot use for any decision.
#[derive(Debug, thiserror::Error)]
pub enum UnusableHost {
    /// The operating system would not report the host's memory.
    #[error(transparent)]
    Unreadable(#[from] HostUnreadable),
    /// The ledger could not be read or written.
    #[error("host-memory ledger I/O failed at {path}: {source}")]
    Io {
        /// Path to the shared ledger file.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: std::io::Error,
    },
    /// The ledger exists but cannot be parsed.
    #[error("host-memory ledger is corrupt at {path}: {message}")]
    CorruptLedger {
        /// Path to the shared ledger file.
        path: PathBuf,
        /// Human-readable parse failure.
        message: String,
    },
}

/// What a lease reserves memory for.
///
/// A new kind breaks every exhaustive match below until its author says
/// whether it holds a startup slot and which side of an owner's demand it
/// counts on.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum MemoryLeaseKind {
    /// A worker process starting: its baseline, until it reports ready.
    WorkerStartup,
    /// A job's file parallelism, for the job's life.
    JobExecution,
    /// The machine-wide real-model test lock (no memory of its own).
    MlTestExclusive,
    /// One model a worker loads on demand (`ensure_task`), for as long as
    /// the worker holds it: in full while it loads, then the activation
    /// margin it has yet to use.
    ModelLoad,
    /// One batch of a model a worker builds per batch (coreference), for the
    /// batch.
    ModelBatch,
    /// Request-shaped workspace of an already loaded model, for the request.
    ModelRequest,
}

impl MemoryLeaseKind {
    /// Whether a lease of this kind occupies one of the host's worker-startup
    /// slots. Only a worker startup does; it is a fact about the kind, not a
    /// second field to keep in agreement with it. A model load does not: its
    /// memory is reserved by its own lease, and a slot held through a first
    /// download would stall every other startup on the host for its length.
    const fn holds_startup_slot(self) -> bool {
        match self {
            Self::WorkerStartup => true,
            Self::JobExecution
            | Self::MlTestExclusive
            | Self::ModelLoad
            | Self::ModelBatch
            | Self::ModelRequest => false,
        }
    }

    /// Whether a lease of this kind stays held for as long as its worker
    /// waits for more: a loaded model is resident until the worker lets it
    /// go, while a startup ends at ready and a batch or request lease ends
    /// with its own work. Only these count against a request as memory that
    /// can never be freed for it ([`HostMemoryError::NeverFits`]).
    const fn held_while_worker_waits(self) -> bool {
        match self {
            Self::ModelLoad => true,
            Self::WorkerStartup
            | Self::JobExecution
            | Self::MlTestExclusive
            | Self::ModelBatch
            | Self::ModelRequest => false,
        }
    }

    /// Which half of an owner's demand a lease of this kind counts on
    /// ([`effective_reserved_mb`]).
    const fn demand_side(self) -> DemandSide {
        match self {
            Self::JobExecution | Self::MlTestExclusive => DemandSide::Job,
            Self::WorkerStartup | Self::ModelLoad | Self::ModelBatch | Self::ModelRequest => {
                DemandSide::Worker
            }
        }
    }
}

/// The two halves of one owner's demand: what its jobs reserved, and what its
/// workers reserved for themselves (their startups and the models they load).
/// A job's reservation covers the workers serving it, so a worker's own
/// leases are sub-allocations of it (Contract D) and the owner's demand is
/// the larger half, never the sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemandSide {
    Job,
    Worker,
}

/// The ledger's time source: the host wall clock, read here and nowhere else
/// in this module.
///
/// DECISION (2026-10-01), deliberately NOT the store's injected `Clock`: the
/// ledger is one file shared by every batchalign3 process on the host
/// (daemons, test servers, `--no-server` runs), and a lease's age is judged
/// by whichever process next opens it. Each process has its own store clock,
/// so an injected clock would let one process's test clock decide whether
/// another process's lease is stale. Wall time is the one clock they share.
fn ledger_now() -> MachineTime {
    MachineTime::now()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "MemoryLeaseRecordWire", into = "MemoryLeaseRecordWire")]
struct MemoryLeaseRecord {
    id: String,
    kind: MemoryLeaseKind,
    /// The process that requested this lease (the daemon, in production).
    /// Liveness-checked when `worker_pid` is `None`.
    owner_pid: WorkerPid,
    /// Optional PID of the worker subprocess whose memory the lease
    /// represents. When `Some`, `prune_stale_leases` checks THIS PID's
    /// liveness instead of `owner_pid`. The daemon spawns workers in
    /// their own process group, so a worker can die independently of
    /// the daemon: Bug 2 (ghost slots) was the daemon's reservation
    /// surviving the worker's death because the lease was tagged with
    /// the (always-alive) daemon PID. Tagging with the worker's PID
    /// instead lets the reaper detect the dead worker and reclaim the
    /// slot. `#[serde(default)]` keeps backward compatibility with
    /// older ledger files that predate this field.
    worker_pid: Option<WorkerPid>,
    reserved_mb: MemoryMb,
    label: String,
    /// When the lease was taken, by [`ledger_now`].
    created_at: MachineTime,
}

/// The ledger's file form of one lease, unchanged across builds so daemons of
/// different builds on one host keep reading each other's ledger.
///
/// `startup_slot` is still WRITTEN, from the kind, because an older build
/// counts slots by reading it; on read it is ignored, since the kind already
/// says it (every build has written exactly `kind == worker_startup`). It
/// used to be a field of the record as well, so a job-execution lease holding
/// a startup slot was representable. `worker_pid` defaults for ledgers that
/// predate it; times are whole Unix seconds under `created_at_epoch_s`.
#[derive(Serialize, Deserialize)]
struct MemoryLeaseRecordWire {
    id: String,
    kind: MemoryLeaseKind,
    owner_pid: WorkerPid,
    #[serde(default)]
    worker_pid: Option<WorkerPid>,
    reserved_mb: MemoryMb,
    startup_slot: bool,
    label: String,
    #[serde(rename = "created_at_epoch_s", with = "ledger_seconds")]
    created_at: MachineTime,
}

impl From<MemoryLeaseRecordWire> for MemoryLeaseRecord {
    fn from(wire: MemoryLeaseRecordWire) -> Self {
        Self {
            id: wire.id,
            kind: wire.kind,
            owner_pid: wire.owner_pid,
            worker_pid: wire.worker_pid,
            reserved_mb: wire.reserved_mb,
            label: wire.label,
            created_at: wire.created_at,
        }
    }
}

impl From<MemoryLeaseRecord> for MemoryLeaseRecordWire {
    fn from(record: MemoryLeaseRecord) -> Self {
        Self {
            startup_slot: record.kind.holds_startup_slot(),
            id: record.id,
            kind: record.kind,
            owner_pid: record.owner_pid,
            worker_pid: record.worker_pid,
            reserved_mb: record.reserved_mb,
            label: record.label,
            created_at: record.created_at,
        }
    }
}

/// One lease's contribution to the reservation arithmetic.
#[derive(Debug, Clone, Copy)]
struct Reservation {
    owner: WorkerPid,
    kind: MemoryLeaseKind,
    reserved: MemoryMb,
}

impl MemoryLeaseRecord {
    const fn reservation(&self) -> Reservation {
        Reservation {
            owner: self.owner_pid,
            kind: self.kind,
            reserved: self.reserved_mb,
        }
    }
}

/// The ledger's time form: whole Unix seconds, as every build has written
/// it. A value that names no instant fails the read, which reports the
/// ledger corrupt rather than inventing a time.
mod ledger_seconds {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::api::MachineTime;

    pub(super) fn serialize<S: Serializer>(
        at: &MachineTime,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        at.timestamp().as_second().serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<MachineTime, D::Error> {
        let seconds = i64::deserialize(deserializer)?;
        jiff::Timestamp::from_second(seconds)
            .map(MachineTime::from_timestamp)
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct MemoryLedger {
    leases: Vec<MemoryLeaseRecord>,
}

/// Per-owner `max(sum(job side), sum(worker side))`, summed over owners
/// ([`DemandSide`]). A worker's startup and model leases are sub-allocations
/// of its owner's job execution leases (Contract D), so the larger of the
/// two surfaces the owner's actual pending demand. `MlTestExclusive`
/// carries 0 MB and folds into the job half.
///
/// Takes the reservations rather than the records, so admission can project
/// the total WITH a requested lease by chaining it on, instead of building a
/// placeholder record with an empty id and label to push onto a copy.
fn effective_reserved_mb(reservations: impl IntoIterator<Item = Reservation>) -> u64 {
    use std::collections::HashMap;
    #[derive(Default)]
    struct OwnerDemand {
        job: u64,
        worker: u64,
    }
    let mut by_owner: HashMap<WorkerPid, OwnerDemand> = HashMap::new();
    for reservation in reservations {
        let demand = by_owner.entry(reservation.owner).or_default();
        let side = match reservation.kind.demand_side() {
            DemandSide::Job => &mut demand.job,
            DemandSide::Worker => &mut demand.worker,
        };
        *side = side.saturating_add(reservation.reserved.0);
    }
    by_owner
        .values()
        .map(|demand| demand.job.max(demand.worker))
        .sum()
}

#[derive(Debug, Clone)]
struct MemoryLeaseRequest {
    kind: MemoryLeaseKind,
    reserved_mb: MemoryMb,
    label: String,
    /// The worker process the reservation is for, when it already exists (a
    /// model lease names its worker from the start, so it is reclaimed when
    /// that worker dies and is never mistaken for a pre-spawn intent).
    worker_pid: Option<WorkerPid>,
}

/// One reservation a worker asks the host for, ready to queue
/// ([`HostMemoryCoordinator::queue_for_lease`]).
///
/// Built only by the constructors below, one per kind of worker reservation,
/// so a queued wait cannot be handed a job's or a test lock's request.
#[derive(Debug, Clone)]
pub struct WorkerLeaseRequest(MemoryLeaseRequest);

impl WorkerLeaseRequest {
    /// A worker process starting, before it exists: its baseline
    /// ([`crate::worker::residency::WORKER_BASELINE`]), the same for every
    /// worker since none loads a model at startup.
    #[must_use]
    pub fn worker_startup(
        profile: WorkerProfile,
        lang: &WorkerLanguage,
        engine_overrides: &str,
    ) -> Self {
        Self(MemoryLeaseRequest {
            kind: MemoryLeaseKind::WorkerStartup,
            reserved_mb: crate::worker::residency::WORKER_BASELINE.reserved(),
            label: format!(
                "worker-startup:{}:{}:{}",
                profile.label(),
                lang,
                engine_overrides
            ),
            worker_pid: None,
        })
    }

    /// One model `worker` is about to load, `what` naming it (task and model).
    #[must_use]
    pub fn model_load(worker: WorkerPid, what: &str, reserved: MemoryMb) -> Self {
        Self(MemoryLeaseRequest {
            kind: MemoryLeaseKind::ModelLoad,
            reserved_mb: reserved,
            label: format!("model-load:{what}:pid {worker}"),
            worker_pid: Some(worker),
        })
    }

    /// One batch of a per-batch model `worker` is about to build.
    #[must_use]
    pub fn model_batch(worker: WorkerPid, what: &str, reserved: MemoryMb) -> Self {
        Self(MemoryLeaseRequest {
            kind: MemoryLeaseKind::ModelBatch,
            reserved_mb: reserved,
            label: format!("model-batch:{what}:pid {worker}"),
            worker_pid: Some(worker),
        })
    }

    /// Additional workspace of one prepared request on a resident model.
    #[must_use]
    pub fn model_request(worker: WorkerPid, what: &str, reserved: MemoryMb) -> Self {
        Self(MemoryLeaseRequest {
            kind: MemoryLeaseKind::ModelRequest,
            reserved_mb: reserved,
            label: format!("model-request:{what}:pid {worker}"),
            worker_pid: Some(worker),
        })
    }

    /// The ledger label, which names what the lease is for.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.0.label
    }
}

/// Told when a queued lease wait starts and stops waiting, so whoever the
/// wait serves (a file's progress) can say it is waiting for host memory.
pub trait QueuedLeaseObserver: Send + Sync {
    /// The request could not be granted now and is queued.
    fn queued(&self);
    /// The queued request was granted, refused or dropped.
    fn dequeued(&self);
}

/// What one attempt to make room for a queued request did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reclaimed {
    /// An idle worker was retired, releasing its leases and its memory: the
    /// request is tried again at once.
    Retired,
    /// Nothing idle could be retired: the request waits for a lease to be
    /// released some other way.
    NothingIdle,
}

/// Frees host memory a queued request waits for, by retiring an idle worker.
///
/// A queued request asks for room directly rather than waiting for idle
/// workers to leave on their own: the worker pool retires its largest idle
/// worker, and a process with no pool ([`NoIdleWorkers`]) has nothing to
/// retire. Called after each refusal whose [`Relief`] is `Room`, so a
/// request that needs several workers' memory retires them one by one, and
/// stops retiring once granted.
#[async_trait::async_trait]
pub trait MemoryReclaim: Send + Sync {
    /// Retire one idle worker, if there is one.
    async fn reclaim_one(&self) -> Reclaimed;
}

/// The reclaim of a process that owns no worker pool (a one-off command):
/// it has no idle workers to retire.
#[derive(Debug, Clone, Copy)]
pub struct NoIdleWorkers;

#[async_trait::async_trait]
impl MemoryReclaim for NoIdleWorkers {
    async fn reclaim_one(&self) -> Reclaimed {
        Reclaimed::NothingIdle
    }
}

/// An open queued wait: tells its observer it ended, whichever way it ends.
struct QueuedWait<'a> {
    observer: &'a dyn QueuedLeaseObserver,
}

impl<'a> QueuedWait<'a> {
    fn begin(observer: &'a dyn QueuedLeaseObserver) -> Self {
        observer.queued();
        Self { observer }
    }
}

impl Drop for QueuedWait<'_> {
    fn drop(&mut self) {
        self.observer.dequeued();
    }
}

/// One reading of this host's RAM: both figures from the same refresh, so a
/// caller that needs both never pairs two readings taken apart.
///
/// "Available" follows the sysinfo definition (`free + reclaimable`), which
/// on macOS undercounts against Activity Monitor's "memory pressure".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemMemory {
    /// Total physical RAM.
    pub total_mb: MemoryMb,
    /// RAM the operating system reports as available now.
    pub available_mb: MemoryMb,
}

impl SystemMemory {
    /// RAM in use: total less available.
    #[must_use]
    pub const fn used_mb(&self) -> MemoryMb {
        MemoryMb(self.total_mb.0.saturating_sub(self.available_mb.0))
    }
}

/// Machine-local coordinator that serializes access to the shared memory ledger.
///
/// It decides with the host's resolved memory tier (the one the operator
/// declared, or the one the RAM sizes to, with any startup overrides), so a
/// job's per-worker budget is clamped to the same per-profile startup
/// reservation the worker-startup gate reserves.
#[derive(Debug, Clone)]
pub struct HostMemoryCoordinator {
    host: crate::host_facts::RuntimeHost,
}

impl HostMemoryCoordinator {
    /// A coordinator for `host`'s ledger, deciding on its readings and its
    /// memory tier. Reached through `RuntimeHost::memory_coordinator` (and
    /// `HostSnapshot::memory_coordinator`, which goes through it): a
    /// [`RuntimeHost`](crate::host_facts::RuntimeHost) is made only from a
    /// resolved host snapshot, so the three describe one machine.
    #[must_use]
    pub(crate) const fn for_host(host: crate::host_facts::RuntimeHost) -> Self {
        Self { host }
    }

    /// Return the shared ledger path backing this coordinator.
    #[must_use]
    pub fn coordinator_path(&self) -> &Path {
        &self.host.ledger().coordinator_path
    }

    /// Return the current host-memory snapshot for health/status reporting.
    pub fn snapshot(&self) -> Result<HostMemorySnapshot, UnusableHost> {
        with_locked_ledger(&self.host.ledger().coordinator_path, |ledger| {
            let system = self.host.readings().memory()?;
            let active_reserved_mb =
                effective_reserved_mb(ledger.leases.iter().map(MemoryLeaseRecord::reservation));
            let startup_leases = ledger
                .leases
                .iter()
                .filter(|lease| lease.kind == MemoryLeaseKind::WorkerStartup)
                .count();
            let job_execution_leases = ledger
                .leases
                .iter()
                .filter(|lease| lease.kind == MemoryLeaseKind::JobExecution)
                .count();
            let ml_test_locks = ledger
                .leases
                .iter()
                .filter(|lease| lease.kind == MemoryLeaseKind::MlTestExclusive)
                .count();
            let active_lease_labels = ledger
                .leases
                .iter()
                .map(|lease| format!("{:?}:{}:{}MB", lease.kind, lease.label, lease.reserved_mb.0))
                .collect();
            Ok(HostMemorySnapshot {
                total_mb: system.total_mb,
                ceiling: self.host.readings().ceiling_of(system),
                available_mb: system.available_mb,
                reserve_mb: self.host.ledger().reserve_mb,
                active_reserved_mb: MemoryMb(active_reserved_mb),
                startup_leases,
                job_execution_leases,
                ml_test_locks,
                active_lease_labels,
                pressure_level: pressure_level_for(
                    system.available_mb,
                    self.host.ledger().reserve_mb,
                ),
            })
        })
    }

    /// Wait for a worker reservation (a startup or a model), queued behind
    /// the leases the host holds, with no deadline.
    ///
    /// The wait ends when the lease is granted; when the request is refused
    /// for good (larger than the machine, an unreadable host, a ledger that
    /// cannot be used: [`QueuedLeaseFailure::Refused`]); or when the future
    /// is dropped, which is how a cancelled job stops waiting. While queued
    /// it says so: one log line when it queues, a warning every
    /// [`QUEUED_LEASE_REPORT_INTERVAL`] naming what it waits for, how long it
    /// has waited and the host's last refusal, and `observer` told when it
    /// starts and stops waiting. After a refusal whose [`Relief`] is `Room`
    /// it asks `reclaim` to retire one idle worker, and tries again at once
    /// when one was; after any other refusal it polls.
    ///
    /// Each attempt (which takes the ledger's file lock) runs alone on the
    /// blocking pool and the wait between attempts is a `tokio` sleep, so a
    /// dropped future ends the wait at once and never takes a lease nobody
    /// will use.
    pub async fn queue_for_lease(
        &self,
        request: WorkerLeaseRequest,
        observer: &dyn QueuedLeaseObserver,
        reclaim: &dyn MemoryReclaim,
    ) -> Result<HostMemoryLease, QueuedLeaseFailure> {
        self.queue_for_lease_every(
            request,
            observer,
            reclaim,
            QUEUED_LEASE_POLL,
            QUEUED_LEASE_REPORT_INTERVAL,
        )
        .await
    }

    /// [`Self::queue_for_lease`] with its poll and report intervals named, so
    /// a test can drive the wait in milliseconds.
    async fn queue_for_lease_every(
        &self,
        WorkerLeaseRequest(request): WorkerLeaseRequest,
        observer: &dyn QueuedLeaseObserver,
        reclaim: &dyn MemoryReclaim,
        poll: Duration,
        report_every: Duration,
    ) -> Result<HostMemoryLease, QueuedLeaseFailure> {
        let started = Instant::now();
        let mut queued: Option<QueuedWait<'_>> = None;
        let mut next_report = started + report_every;
        let mut last_reason = String::from("no capacity decision yet");
        loop {
            let coordinator = self.clone();
            let attempt = request.clone();
            let outcome =
                crate::blocking::spawn_in_span(move || coordinator.try_acquire_lease(attempt))
                    .await
                    .map_err(QueuedLeaseFailure::AttemptDidNotFinish)?;
            let error = match outcome {
                Ok(lease) => {
                    if queued.is_some() {
                        tracing::info!(
                            lease = %request.label,
                            waited_s = started.elapsed().as_secs(),
                            "Host memory granted to a queued request"
                        );
                    }
                    return Ok(lease);
                }
                Err(error) => error,
            };
            match after_queued_attempt(error, &mut last_reason) {
                LeaseStep::Retry(relief) => {
                    if queued.is_none() {
                        tracing::info!(
                            lease = %request.label,
                            reserved_mb = request.reserved_mb.0,
                            reason = %last_reason,
                            "Waiting for host memory: the request keeps its place and is \
                             granted when the host can fit it"
                        );
                        queued = Some(QueuedWait::begin(observer));
                    }
                    if Instant::now() >= next_report {
                        tracing::warn!(
                            lease = %request.label,
                            reserved_mb = request.reserved_mb.0,
                            waited_s = started.elapsed().as_secs(),
                            reason = %last_reason,
                            "Still waiting for host memory. The request keeps its place; it \
                             fails only if it can never fit or its job is cancelled"
                        );
                        next_report += report_every;
                    }
                    match relief {
                        // A retired worker (the reclaim logs which) frees its
                        // leases at once, so the request is tried again
                        // without waiting out the poll.
                        Relief::Room => match reclaim.reclaim_one().await {
                            Reclaimed::Retired => {}
                            Reclaimed::NothingIdle => tokio::time::sleep(poll).await,
                        },
                        Relief::Turn => tokio::time::sleep(poll).await,
                    }
                }
                LeaseStep::Stop(error) => return Err(QueuedLeaseFailure::Refused(error)),
            }
        }
    }

    /// Acquire a machine-wide exclusive lock for real-model ML tests.
    pub fn acquire_ml_test_lock(
        &self,
        label: &str,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<HostMemoryLease, BoundedRefusal> {
        let request = MemoryLeaseRequest {
            kind: MemoryLeaseKind::MlTestExclusive,
            reserved_mb: MemoryMb(0),
            label: label.to_owned(),
            worker_pid: None,
        };
        self.wait_for_lease(request, timeout, poll_interval)
    }

    /// Plan and reserve one job's execution memory window.
    ///
    /// The coordinator may reduce the requested worker count when host pressure
    /// is high. The returned lease stays alive for the whole job so other local
    /// processes see the reservation and conservatively back off.
    pub async fn wait_for_job_execution_plan(
        &self,
        command: ReleasedCommand,
        requested_workers: NumWorkers,
        label: &str,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<JobExecutionPlan, PlanFailure> {
        let wait = BoundedWait::new(timeout);
        let mut last_reason = String::from("no capacity decision yet");
        loop {
            let coordinator = self.clone();
            let attempt_label = label.to_owned();
            let attempt = crate::blocking::spawn_in_span(move || {
                coordinator.try_plan_job_execution(command, requested_workers, &attempt_label)
            })
            .await
            .map_err(LeaseFailure::AttemptDidNotFinish)?;
            match attempt {
                Ok(plan) => return Ok(plan),
                Err(error) => match after_bounded_attempt(error, label, &wait, &mut last_reason) {
                    // Dropping the admission future stops polling. At most
                    // one ledger transaction remains; it cannot start a
                    // worker, and an unreceived plan releases its lease.
                    LeaseStep::Retry(()) => tokio::time::sleep(poll_interval).await,
                    LeaseStep::Stop(error) => return Err(LeaseFailure::Refused(error)),
                },
            }
        }
    }

    fn try_plan_job_execution(
        &self,
        command: ReleasedCommand,
        requested_workers: NumWorkers,
        label: &str,
    ) -> Result<JobExecutionPlan, HostMemoryError> {
        with_locked_ledger(&self.host.ledger().coordinator_path, |ledger| {
            let system = self.host.readings().memory()?;
            // Tier-aware envelope: clamp the fleet-conservative
            // worst-case to this host's per-profile startup
            // reservation. Without the clamp, a 16 GB host that
            // asks for one morphotag worker reserves a 12 GB
            // envelope, the worker-startup lease check refuses
            // every spawn, and the pool stays dead-on-arrival.
            // memory_gate.rs admission and memory_guard.rs
            // in-spawn remain the safety net for actual at-spawn
            // OOM. The tier is the host's resolved one, the same the
            // worker-startup gate reserves against. See
            // `batchalign_types::command_spec::CommandSpec` and
            // `batchalign_types::memory::estimate_per_worker_peak_mb_with_profile`.
            let tier = &self.host.tier();
            let spec = batchalign_types::command_spec::command_spec_for(command);
            let worst_case = spec.execution_budget_mb(runtime::python_runtime());
            let per_worker_budget = match spec.profile {
                Some(profile) => {
                    batchalign_types::memory::estimate_per_worker_peak_mb_with_profile(
                        worst_case, profile, tier,
                    )
                }
                // Native encoder slots still reserve host memory, but there
                // is no fictitious model-startup envelope to clamp against.
                None => worst_case,
            };
            // One worker is the least a job can run with. It can never fit
            // exactly when the planner itself would refuse one worker on
            // this host idle at its ceiling: the planner's own reserve
            // policy, not a second formula that could refuse for good a job
            // the planner would grant.
            let ceiling = self.host.readings().ceiling_of(system).mb().0;
            if plan_job_reservation(
                1,
                per_worker_budget.0,
                ceiling,
                self.host.ledger().reserve_mb.0,
                0,
            )
            .is_none()
            {
                return Err(HostMemoryError::NeverFits(NeverFits {
                    label: label.to_owned(),
                    needed_mb: per_worker_budget.0,
                    ceiling_mb: ceiling,
                    reserve_mb: effective_reserve_mb(self.host.ledger().reserve_mb.0, ceiling),
                }));
            }
            let pending_reserved_mb =
                effective_reserved_mb(ledger.leases.iter().map(MemoryLeaseRecord::reservation));
            let Some((granted_workers, reserved_mb)) = plan_job_reservation(
                requested_workers.0,
                per_worker_budget.0,
                system.available_mb.0,
                self.host.ledger().reserve_mb.0,
                pending_reserved_mb,
            ) else {
                return Err(HostMemoryError::CapacityRejected {
                    label: label.to_owned(),
                    available_mb: system.available_mb.0,
                    pending_reserved_mb,
                    requested_mb: per_worker_budget
                        .0
                        .saturating_mul(requested_workers.0 as u64),
                    reserve_mb: self.host.ledger().reserve_mb.0,
                    total_mb: system.total_mb.0,
                });
            };

            let record = MemoryLeaseRecord {
                id: Uuid::new_v4().to_string(),
                kind: MemoryLeaseKind::JobExecution,
                owner_pid: WorkerPid(std::process::id()),
                worker_pid: None,
                reserved_mb: MemoryMb(reserved_mb),
                label: label.to_owned(),
                created_at: ledger_now(),
            };
            let lease = HostMemoryLease::new(
                self.host.ledger().coordinator_path.clone(),
                record.id.clone(),
            );
            ledger.leases.push(record);
            Ok(JobExecutionPlan {
                granted_workers: NumWorkers(granted_workers),
                requested_workers,
                lease,
                reserved_mb: MemoryMb(reserved_mb),
            })
        })
    }

    fn wait_for_lease(
        &self,
        request: MemoryLeaseRequest,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<HostMemoryLease, BoundedRefusal> {
        let wait = BoundedWait::new(timeout);
        let mut last_reason = String::from("no capacity decision yet");
        loop {
            match self.try_acquire_lease(request.clone()) {
                Ok(lease) => return Ok(lease),
                Err(error) => {
                    match after_bounded_attempt(error, &request.label, &wait, &mut last_reason) {
                        LeaseStep::Retry(()) => std::thread::sleep(poll_interval),
                        LeaseStep::Stop(error) => return Err(error),
                    }
                }
            }
        }
    }

    fn try_acquire_lease(
        &self,
        request: MemoryLeaseRequest,
    ) -> Result<HostMemoryLease, HostMemoryError> {
        with_locked_ledger(&self.host.ledger().coordinator_path, |ledger| {
            if request.kind == MemoryLeaseKind::MlTestExclusive {
                let holders: Vec<String> = ledger
                    .leases
                    .iter()
                    .filter(|lease| lease.kind == MemoryLeaseKind::MlTestExclusive)
                    .map(|lease| lease.label.clone())
                    .collect();
                if !holders.is_empty() {
                    return Err(HostMemoryError::MlTestLockBusy { holders });
                }
            }

            if request.kind.holds_startup_slot() {
                let active_slots = ledger
                    .leases
                    .iter()
                    .filter(|lease| lease.kind.holds_startup_slot())
                    .count();
                if active_slots >= self.host.ledger().max_concurrent_worker_startups.get() {
                    return Err(HostMemoryError::StartupSlotsBusy {
                        label: request.label.clone(),
                        active_slots,
                        max_slots: self.host.ledger().max_concurrent_worker_startups.get(),
                    });
                }
            }

            let system = self.host.readings().memory()?;
            // What this request can never be granted without: itself and the
            // models its own worker keeps resident, which cannot be freed
            // while it waits. A wait for more than the host can ever offer
            // would never end, so it is refused here, with the numbers. A
            // request that reserves nothing (the test lock) asks for no
            // memory, so it cannot be too large.
            let needed_mb = request.reserved_mb.0.saturating_add(
                request
                    .worker_pid
                    .map(|worker| {
                        ledger
                            .leases
                            .iter()
                            .filter(|lease| {
                                lease.worker_pid == Some(worker)
                                    && lease.kind.held_while_worker_waits()
                            })
                            .map(|lease| lease.reserved_mb.0)
                            .sum::<u64>()
                    })
                    .unwrap_or(0),
            );
            let ceiling = self.host.readings().ceiling_of(system);
            if request.reserved_mb.0 > 0
                && !ceiling.admits(MemoryMb(needed_mb), self.host.ledger().reserve_mb)
            {
                return Err(HostMemoryError::NeverFits(NeverFits {
                    label: request.label.clone(),
                    needed_mb,
                    ceiling_mb: ceiling.mb().0,
                    reserve_mb: self.host.ledger().reserve_mb.0,
                }));
            }
            let pending_reserved_mb =
                effective_reserved_mb(ledger.leases.iter().map(MemoryLeaseRecord::reservation));
            // What `effective_reserved_mb` would be AFTER admitting the
            // request: its reservation is chained onto the ledger's, so
            // Contract D semantics (sub-allocation) apply to it uniformly.
            let projected_reserved_mb = effective_reserved_mb(
                ledger
                    .leases
                    .iter()
                    .map(MemoryLeaseRecord::reservation)
                    .chain(std::iter::once(Reservation {
                        owner: WorkerPid(std::process::id()),
                        kind: request.kind,
                        reserved: request.reserved_mb,
                    })),
            );
            // A request that adds nothing to the projected total is a
            // sub-allocation of a reservation this owner already holds (a
            // model load inside its job's lease, Contract D): the memory was
            // promised when that lease was granted, so it is admitted even if
            // the host now reads as over-committed. Refusing it would make a
            // job wait on its own reservation, which a queued wait (no
            // deadline) would do for ever.
            let adds_demand = projected_reserved_mb > pending_reserved_mb;
            let projected_available_mb =
                system.available_mb.0.saturating_sub(projected_reserved_mb);
            if adds_demand && projected_available_mb < self.host.ledger().reserve_mb.0 {
                return Err(HostMemoryError::CapacityRejected {
                    label: request.label.clone(),
                    available_mb: system.available_mb.0,
                    pending_reserved_mb,
                    requested_mb: request.reserved_mb.0,
                    reserve_mb: self.host.ledger().reserve_mb.0,
                    total_mb: system.total_mb.0,
                });
            }

            let record = MemoryLeaseRecord {
                id: Uuid::new_v4().to_string(),
                kind: request.kind,
                owner_pid: WorkerPid(std::process::id()),
                worker_pid: request.worker_pid,
                reserved_mb: request.reserved_mb,
                label: request.label,
                created_at: ledger_now(),
            };
            let lease = HostMemoryLease::new(
                self.host.ledger().coordinator_path.clone(),
                record.id.clone(),
            );
            ledger.leases.push(record);
            Ok(lease)
        })
    }
}

fn with_locked_ledger<T, E: From<UnusableHost>>(
    path: &Path,
    action: impl FnOnce(&mut MemoryLedger) -> Result<T, E>,
) -> Result<T, E> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| UnusableHost::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }

    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|source| UnusableHost::Io {
            path: path.to_path_buf(),
            source,
        })?;

    file.lock().map_err(|source| UnusableHost::Io {
        path: path.to_path_buf(),
        source,
    })?;

    let mut raw = String::new();
    file.read_to_string(&mut raw)
        .map_err(|source| UnusableHost::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let mut ledger = if raw.trim().is_empty() {
        MemoryLedger::default()
    } else {
        serde_json::from_str::<MemoryLedger>(&raw).map_err(|error| UnusableHost::CorruptLedger {
            path: path.to_path_buf(),
            message: error.to_string(),
        })?
    };

    let pruned = prune_stale_leases(&mut ledger).map_err(UnusableHost::from)?;

    let result = action(&mut ledger);
    // An action that refuses changes nothing (every refusal returns before
    // its action writes), so a refusal with nothing pruned leaves the file
    // as it was: no rewrite, no sync. A queued wait refused every second
    // would otherwise rewrite the shared ledger every second for as long as
    // it waits.
    if let (Err(_), Pruned::Nothing) = (&result, pruned) {
        return result;
    }

    file.set_len(0).map_err(|source| UnusableHost::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.seek(SeekFrom::Start(0))
        .map_err(|source| UnusableHost::Io {
            path: path.to_path_buf(),
            source,
        })?;
    serde_json::to_writer_pretty(&mut file, &ledger).map_err(|error| {
        UnusableHost::CorruptLedger {
            path: path.to_path_buf(),
            message: error.to_string(),
        }
    })?;
    file.write_all(b"\n").map_err(|source| UnusableHost::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.sync_all().map_err(|source| UnusableHost::Io {
        path: path.to_path_buf(),
        source,
    })?;

    result
}

/// Pre-spawn intent leases (those with `worker_pid: None` whose owner
/// is the live daemon) must auto-expire if the spawn never
/// materialises. Without this, a failed-spawn or daemon-side bookkeeping
/// glitch produces a phantom hold that consumes budget indefinitely.
///
/// 30 minutes is generous: a worker starts with no model (each model's
/// lease names its worker from the start, so none of them is an intent),
/// and a starting worker may go without advancing for
/// `worker_startup_stall_s` (default 300 s) before it is retired. A
/// pre-spawn intent older than this window is by construction stuck.
///
/// Operational evidence (2026-05-01 afternoon wedge): 3 admitted jobs
/// each held ~76 GB `JobExecution` leases with `worker_pid: None`; no
/// workers ever spawned for them; the 228 GB sat as phantom holds for
/// hours. Without a deadline, every "failed admission cycle" leaks
/// budget.
const PRE_SPAWN_INTENT_DEADLINE: Duration = Duration::from_secs(1_800);

/// The operating system would not report this host's memory or processes.
///
/// Until sysinfo 0.40 this was not an error at all: an unsupported platform
/// or a failed read gave zero total memory, zero available memory and no
/// processes, which admission, tiering and lease pruning then read as facts
/// (a "Small" host, no headroom, every lease owner dead). Every memory and
/// process reading now goes through [`open_system`], the one place it can fail.
#[derive(Debug, Clone, thiserror::Error)]
#[error("cannot read this host's memory or processes from the operating system: {0}")]
pub struct HostUnreadable(#[source] std::sync::Arc<sysinfo::Error>);

/// The one way to open a sysinfo handle, so no memory or process reading can
/// mistake an unreadable host for an empty one. (CPU count and GPU detection
/// in `host_facts` do not use sysinfo and report their own failures.)
pub(crate) fn open_system() -> Result<System, HostUnreadable> {
    System::new().map_err(|error| HostUnreadable(std::sync::Arc::new(error)))
}

/// Whether a lease's process still exists, as the operating system reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Liveness {
    Alive,
    Dead,
}

/// Drop leases whose owners are gone or whose pre-spawn intent expired.
///
/// One process table read for the whole pass. If the table cannot be read the
/// pass fails and no lease is reclaimed: "could not tell" is not "dead", and
/// reclaiming a live worker's reservation is how a host gets oversubscribed.
///
/// An empty ledger has nothing to judge and reads nothing. Otherwise only the
/// process each lease is bound to is refreshed (its worker when it names one,
/// else its owner, the same choice the retain below makes), once per PID.
fn prune_stale_leases(ledger: &mut MemoryLedger) -> Result<Pruned, HostUnreadable> {
    if ledger.leases.is_empty() {
        return Ok(Pruned::Nothing);
    }
    let before = ledger.leases.len();
    let mut system = open_system()?;
    let mut pids: Vec<Pid> = ledger
        .leases
        .iter()
        .map(|lease| Pid::from_u32(lease.worker_pid.unwrap_or(lease.owner_pid).0))
        .collect();
    pids.sort_unstable();
    pids.dedup();
    system.refresh_processes(ProcessesToUpdate::Some(&pids), false);
    let liveness = |pid: WorkerPid| match system.process(Pid::from_u32(pid.0)) {
        Some(_) => Liveness::Alive,
        None => Liveness::Dead,
    };
    let now = ledger_now();
    ledger.leases.retain(|lease| {
        // Bug 2 fix (Contract B): when a lease names a specific worker
        // subprocess, its survival is bound to that worker, NOT to
        // the daemon. Workers run in their own process group
        // (`setpgid(0, 0)`) and can die independently, OOM, crash,
        // external kill, without the daemon noticing. Tagging the
        // lease with the worker's PID and checking THAT PID's
        // liveness is what closes the ghost-slot accounting drift
        // that wedged a development host (the historical "Bug 2" incident).
        if let Some(worker_pid) = lease.worker_pid {
            return liveness(worker_pid) == Liveness::Alive;
        }

        // No worker_pid: this is a pre-spawn intent or daemon-side
        // bookkeeping lease. First check the owner's liveness, a dead
        // daemon's leases are reclaimed at first ledger access (Contract
        // F, restart hygiene).
        if liveness(lease.owner_pid) == Liveness::Dead {
            return false;
        }

        // Owner is alive but no worker_pid is bound. Apply the
        // pre-spawn intent deadline (Contract E): if the lease is
        // older than the deadline window, the spawn it was reserving
        // for didn't materialise: reclaim the budget. A live owner
        // that legitimately holds a long-lived bookkeeping lease can
        // refresh `created_at` on its own cadence; this prune
        // protects against the daemon-side leak path, not against
        // healthy long-lived state.
        now.saturating_duration_since(lease.created_at) < PRE_SPAWN_INTENT_DEADLINE
    });
    Ok(if ledger.leases.len() == before {
        Pruned::Nothing
    } else {
        Pruned::Some
    })
}

/// Whether a prune pass removed any lease, so the ledger must be written back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pruned {
    Nothing,
    Some,
}

/// TTL the cached `SystemMemory` is good for. Admission gates
/// and the eviction pre-pass both poll memory; with a 1 s TTL the
/// kernel-side `/proc/meminfo` (Linux) / `host_statistics64` (macOS)
/// is read at most once per second across all callers, regardless
/// of how many spawn admissions or health-check ticks land in
/// between.
const SNAPSHOT_TTL: Duration = Duration::from_millis(1000);

/// What the process-global memory cache holds.
///
/// `Empty` until the first successful read, rather than a reading taken
/// eagerly at first touch: a first read that fails has nothing true to store.
#[derive(Clone, Copy)]
enum CachedSnapshot {
    Empty,
    Read(SystemMemory, Instant),
}

/// Process-global TTL-cached memory reading, served by
/// [`read_system_memory`].
static SNAPSHOT_CACHE: LazyLock<Mutex<CachedSnapshot>> =
    LazyLock::new(|| Mutex::new(CachedSnapshot::Empty));

fn refresh_read_system_memory() -> Result<SystemMemory, HostUnreadable> {
    let mut system = open_system()?;
    system.refresh_memory();
    Ok(SystemMemory {
        total_mb: MemoryMb(system.total_memory() / (1024 * 1024)),
        available_mb: MemoryMb(system.available_memory() / (1024 * 1024)),
    })
}

/// This host's RAM: the one place it is read. The reading is cached
/// process-wide for [`SNAPSHOT_TTL`], so the admission gate, pressure
/// eviction and the spawn guard decide from the same figures rather than
/// each constructing a `sysinfo::System`. A failed refresh is the caller's error: a reading older than the TTL
/// is not served in its place, because admission decides from it.
pub fn read_system_memory() -> Result<SystemMemory, HostUnreadable> {
    // Recover from a poisoned mutex, the snapshot has no invariant
    // that a panicking holder could leave broken; it's just a
    // stale-cache pair.
    let mut state = SNAPSHOT_CACHE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match *state {
        CachedSnapshot::Read(snapshot, read_at) if read_at.elapsed() < SNAPSHOT_TTL => Ok(snapshot),
        CachedSnapshot::Read(..) | CachedSnapshot::Empty => {
            let snapshot = refresh_read_system_memory()?;
            *state = CachedSnapshot::Read(snapshot, Instant::now());
            Ok(snapshot)
        }
    }
}

const fn pressure_level_for(
    available_mb: MemoryMb,
    reserve_mb: MemoryMb,
) -> HostMemoryPressureLevel {
    if available_mb.0 <= reserve_mb.0 {
        return HostMemoryPressureLevel::Critical;
    }
    let extra_headroom = available_mb.0.saturating_sub(reserve_mb.0);
    if extra_headroom <= 2_048 {
        HostMemoryPressureLevel::Constrained
    } else if extra_headroom <= 8_192 {
        HostMemoryPressureLevel::Guarded
    } else {
        HostMemoryPressureLevel::Healthy
    }
}

/// Cap the configured `reserve_mb` headroom at this fraction of the
/// host's available RAM so a static reserve sized for a 64 GB server
/// doesn't lock out admission on a 16 GB laptop.
const RESERVE_HEADROOM_FRACTION_DENOM: u64 = 4;

/// The headroom a job plan keeps free with `available_mb` available: the
/// configured reserve, capped at a quarter of what is available. The one
/// statement of the job reserve policy, for the planner and its never-fits
/// check alike.
fn effective_reserve_mb(reserve_mb: u64, available_mb: u64) -> u64 {
    reserve_mb.min(available_mb / RESERVE_HEADROOM_FRACTION_DENOM)
}

fn plan_job_reservation(
    requested_workers: usize,
    per_worker_budget_mb: u64,
    available_mb: u64,
    reserve_mb: u64,
    pending_reserved_mb: u64,
) -> Option<(usize, u64)> {
    let effective_reserve_mb = effective_reserve_mb(reserve_mb, available_mb);
    for workers in (1..=requested_workers).rev() {
        let requested_mb = per_worker_budget_mb.saturating_mul(workers as u64);
        let projected_available_mb = available_mb
            .saturating_sub(pending_reserved_mb)
            .saturating_sub(requested_mb);
        if projected_available_mb >= effective_reserve_mb {
            return Some((workers, requested_mb));
        }
    }
    None
}

/// What a failed lease attempt leads to: try again with `W`, what the wait
/// that is asking needs to know to wait (a queued wait: the [`Relief`]; a
/// bounded wait, which only polls: nothing), or stop with `R`, its stop type.
enum LeaseStep<R, W> {
    /// The refusal may clear (and a bounded wait is inside its window): wait
    /// and try again.
    Retry(W),
    /// Stop: no further waiting can change the outcome.
    Stop(R),
}

/// A wait with a deadline: real-model test locks and job execution plans. A
/// zero timeout is one attempt.
struct BoundedWait {
    timeout: Duration,
    deadline: Instant,
}

impl BoundedWait {
    /// A bounded wait of `timeout`, starting now.
    fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            deadline: Instant::now() + timeout,
        }
    }
}

/// What frees a congestion, and so what a waiting request may do about it.
#[derive(Debug, Clone, Copy)]
enum Relief {
    /// Room: the ledger's reservations leave none for this request. Released
    /// memory frees it, so a queued wait retires an idle worker.
    Room,
    /// A turn: another holder has the host's only turns (every worker startup
    /// slot, or the ML test lock). Only that holder's release frees it. No
    /// idle worker holds a turn (a startup slot ends at ready), so retiring
    /// one would discard a ready worker and free nothing this request waits
    /// for.
    Turn,
}

/// A refusal that waiting can clear, with what clears it. Made only by
/// [`final_or_congestion`], so the relief is the refusal's own.
struct Congestion {
    relief: Relief,
    refusal: HostMemoryError,
}

/// The one classification of a failed attempt, by the refusal's own type:
/// final (no waiting changes it), or a congestion the caller may wait out,
/// with the relief that clears it.
fn final_or_congestion(error: HostMemoryError) -> Result<FinalRefusal, Congestion> {
    let relief = match error {
        HostMemoryError::NeverFits(never) => return Ok(FinalRefusal::NeverFits(never)),
        HostMemoryError::Unusable(unusable) => return Ok(FinalRefusal::Unusable(unusable)),
        HostMemoryError::CapacityRejected { .. } => Relief::Room,
        HostMemoryError::MlTestLockBusy { .. } | HostMemoryError::StartupSlotsBusy { .. } => {
            Relief::Turn
        }
    };
    Err(Congestion {
        relief,
        refusal: error,
    })
}

/// A queued wait (worker startups and model loads) retries every congestion
/// for as long as it is asked to wait, and stops only on a final refusal.
fn after_queued_attempt(
    error: HostMemoryError,
    last_reason: &mut String,
) -> LeaseStep<FinalRefusal, Relief> {
    match final_or_congestion(error) {
        Ok(refusal) => LeaseStep::Stop(refusal),
        Err(Congestion { relief, refusal }) => {
            *last_reason = refusal.to_string();
            LeaseStep::Retry(relief)
        }
    }
}

/// A bounded wait retries a congestion inside its window and then stops
/// with the last one it saw; a final refusal stops it at once.
fn after_bounded_attempt(
    error: HostMemoryError,
    label: &str,
    wait: &BoundedWait,
    last_reason: &mut String,
) -> LeaseStep<BoundedRefusal, ()> {
    match final_or_congestion(error) {
        Ok(refusal) => LeaseStep::Stop(BoundedRefusal::Final(refusal)),
        Err(Congestion { refusal, .. }) => {
            *last_reason = refusal.to_string();
            if !wait.timeout.is_zero() && Instant::now() < wait.deadline {
                LeaseStep::Retry(())
            } else {
                LeaseStep::Stop(BoundedRefusal::TimedOut(WaitExpired {
                    label: label.to_owned(),
                    waited_s: wait.timeout.as_secs(),
                    last_reason: std::mem::take(last_reason),
                }))
            }
        }
    }
}

/// Why an asynchronous wait returned no lease or plan: its wait's own
/// refusal `R`, or an attempt that never finished.
#[derive(Debug)]
pub enum LeaseFailure<R> {
    /// The host refused for good, as the wait's stop type says.
    Refused(R),
    /// The blocking task taking one attempt panicked or was cancelled.
    AttemptDidNotFinish(tokio::task::JoinError),
}

/// Why [`HostMemoryCoordinator::queue_for_lease`] returned no lease: a
/// queued wait has no deadline, so it never times out.
pub type QueuedLeaseFailure = LeaseFailure<FinalRefusal>;

/// Why a job execution plan was not granted.
pub type PlanFailure = LeaseFailure<BoundedRefusal>;

fn host_ledger_suffix() -> String {
    let raw = std::env::var("USER")
        .ok()
        .or_else(|| std::env::var("USERNAME").ok())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| String::from("default"));
    raw.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        HostMemoryCoordinator, HostMemoryError, HostMemoryLease, HostMemoryPressureLevel,
        HostMemoryRuntimeConfig, MemoryLeaseKind, MemoryLeaseRecord, MemoryLeaseRequest,
        MemoryLedger, NoIdleWorkers, plan_job_reservation, pressure_level_for, with_locked_ledger,
    };
    use crate::api::MachineTime;

    /// The ledger keeps its file form: a lease's time is whole Unix seconds
    /// under `created_at_epoch_s`, so an older daemon on the same host still
    /// reads a ledger this build wrote, and this build reads theirs.
    #[test]
    fn ledger_times_are_whole_unix_seconds_on_disk() {
        let old_form = r#"{"leases":[{"id":"a","kind":"job_execution","owner_pid":1,
            "reserved_mb":10,"startup_slot":false,"label":"x","created_at_epoch_s":1700000000}]}"#;
        let ledger: MemoryLedger = serde_json::from_str(old_form).unwrap();
        assert_eq!(
            ledger.leases[0].created_at,
            MachineTime::from_timestamp(jiff::Timestamp::constant(1_700_000_000, 0))
        );
        let written = serde_json::to_string(&ledger).unwrap();
        assert!(
            written.contains(r#""created_at_epoch_s":1700000000"#),
            "{written}"
        );
    }
    use crate::api::MemoryMb;
    use crate::worker::WorkerPid;
    use std::path::PathBuf;
    use tempfile::TempDir;
    use uuid::Uuid;

    /// `startup_slot` is derived from the kind: it is still written (older
    /// builds count slots by it) and ignored on read, so a job-execution lease
    /// can no longer claim a slot. A ledger file round trips unchanged.
    #[test]
    fn the_startup_slot_on_disk_follows_the_kind() {
        let lying = r#"{"leases":[{"id":"a","kind":"job_execution","owner_pid":1,
            "reserved_mb":10,"startup_slot":true,"label":"x","created_at_epoch_s":1700000000}]}"#;
        let ledger: MemoryLedger = serde_json::from_str(lying).unwrap();
        assert!(!ledger.leases[0].kind.holds_startup_slot());
        let written = serde_json::to_string(&ledger).unwrap();
        assert!(written.contains(r#""startup_slot":false"#), "{written}");

        let startup = r#"{"leases":[{"id":"b","kind":"worker_startup","owner_pid":1,
            "reserved_mb":10,"startup_slot":true,"label":"y","created_at_epoch_s":1700000000}]}"#;
        let ledger: MemoryLedger = serde_json::from_str(startup).unwrap();
        let written = serde_json::to_string(&ledger).unwrap();
        assert!(written.contains(r#""startup_slot":true"#), "{written}");
    }

    /// Records what a queued wait tells its observer, in order.
    #[derive(Default)]
    struct RecordingObserver {
        events: std::sync::Mutex<Vec<&'static str>>,
    }

    impl super::QueuedLeaseObserver for RecordingObserver {
        fn queued(&self) {
            self.events.lock().expect("events").push("queued");
        }
        fn dequeued(&self) {
            self.events.lock().expect("events").push("dequeued");
        }
    }

    impl RecordingObserver {
        fn seen(&self) -> Vec<&'static str> {
            self.events.lock().expect("events").clone()
        }
    }

    /// A model lease for a worker that is this (live) test process.
    fn model_load(reserved_mb: u64) -> super::WorkerLeaseRequest {
        super::WorkerLeaseRequest::model_load(
            WorkerPid(std::process::id()),
            "fa:wav2vec",
            MemoryMb(reserved_mb),
        )
    }

    /// A load for another live worker (this test's parent process, so the
    /// ledger's dead-owner pruning keeps it): memory held by a different
    /// worker is congestion that can clear, unlike the requester's own.
    /// The parent is read through `sysinfo`, the ledger's own process
    /// table, so the helper behaves the same on every platform.
    fn other_worker_load(reserved_mb: u64) -> super::WorkerLeaseRequest {
        let me = sysinfo::get_current_pid().expect("the test process has a PID");
        let mut system = super::open_system().expect("the process table is readable");
        system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[me]), false);
        let parent = system
            .process(me)
            .and_then(sysinfo::Process::parent)
            .expect("the test process has a live parent");
        super::WorkerLeaseRequest::model_load(
            WorkerPid(parent.as_u32()),
            "fa:wav2vec",
            MemoryMb(reserved_mb),
        )
    }

    /// Poll and report intervals short enough for a test.
    const POLL: std::time::Duration = std::time::Duration::from_millis(20);

    // Test state declared-host-ledger: a private temporary ledger file
    // (`test_runtime_config` or the test's own `TempDir`), read and rewritten
    // under its real file lock, behind a coordinator for a declared host (the
    // 16 GB laptop: 14,000 MB available, 8,000 MB reserve unless the test
    // configures another), so every decision uses fixed figures on any
    // machine. The file is real because admission is a locked
    // read-prune-decide-write of it; a pure admission function over a ledger
    // value is owed and would move these decisions off the disk.

    // Test concurrency declared-host-ledger: each test owns its ledger file
    // and its coordinator; no environment variable, global or other test's
    // file is shared, so cargo's parallel test threads never see each other's
    // leases, and every live lease belongs to this test process or its parent.

    /// Stands in for the pool: retiring its one idle worker releases that
    /// worker's lease; after that nothing is idle.
    struct OneIdleWorker(std::sync::Mutex<Option<HostMemoryLease>>);

    #[async_trait::async_trait]
    impl super::MemoryReclaim for OneIdleWorker {
        async fn reclaim_one(&self) -> super::Reclaimed {
            match self.0.lock().expect("lock").take() {
                Some(lease) => {
                    lease.release();
                    super::Reclaimed::Retired
                }
                None => super::Reclaimed::NothingIdle,
            }
        }
    }

    /// Guards: A queued model load refused for room asks the pool to retire
    /// one idle worker and is tried again at once, so it is granted without
    /// waiting out its poll, and its observer hears it queued and dequeued.
    /// The idle worker's 5,000 MB lease is all that keeps 2,000 MB more from
    /// fitting, and nothing else releases anything.
    /// Kind: policy
    /// Not a type: `Relief` and `Reclaimed` are closed and matched
    /// exhaustively, so every arm is written; that a capacity refusal is
    /// relieved by retiring an idle worker, and that a retirement retries
    /// without sleeping, are semantic choices the same types admit reversed.
    /// State: [declared-host-ledger] The idle-worker double holds a real
    /// 5,000 MB lease in that ledger, so its retirement frees memory as the
    /// pool's would; the poll is an hour, so only the immediate retry grants.
    /// Concurrency: [declared-host-ledger] The wait runs on this test's own
    /// tokio runtime under a one-second timeout.
    #[tokio::test]
    async fn a_queued_load_retires_an_idle_worker_to_make_room() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config);
        let idle = OneIdleWorker(std::sync::Mutex::new(Some(
            coordinator
                .try_acquire_lease(other_worker_load(5_000).0)
                .expect("the idle worker's lease fits"),
        )));
        let observer = RecordingObserver::default();
        let hour = std::time::Duration::from_secs(3_600);
        let granted = tokio::time::timeout(
            POLL * 50,
            coordinator.queue_for_lease_every(model_load(2_000), &observer, &idle, hour, hour),
        )
        .await
        .expect("granted at once after the idle worker was retired")
        .expect("granted");
        assert_eq!(observer.seen(), vec!["queued", "dequeued"]);
        assert_eq!(
            coordinator.snapshot().expect("snapshot").active_reserved_mb,
            MemoryMb(2_000)
        );
        granted.release();
    }

    /// Guards: A worker startup queued behind another startup's slot retires
    /// no idle worker while it waits, and is granted when that slot is
    /// released, with the idle worker still held.
    /// Kind: policy
    /// Not a type: `Relief` makes every congestion name what frees it, and
    /// the queued wait matches it exhaustively, but which relief a busy
    /// startup slot gets is a semantic choice the same types would admit
    /// reversed.
    /// State: A private ledger file with a one-slot startup limit on the
    /// declared test host. The idle-worker double holds a real 500 MB lease,
    /// so a retirement would show as its lease gone; memory never refuses.
    /// Concurrency: The test owns its ledger and coordinator and drives the
    /// wait in its own task with a 20 ms poll; no other holder exists.
    #[tokio::test]
    async fn a_startup_waiting_for_a_slot_retires_no_idle_worker() {
        let (_dir, config) = test_runtime_config_with(
            MemoryMb(8_000),
            crate::config::WorkerStartupLimit::literal::<1>(),
        );
        let coordinator = test_coordinator(config);
        let startup = || {
            super::WorkerLeaseRequest::worker_startup(
                crate::worker::WorkerProfile::Io,
                &crate::api::WorkerLanguage::from(crate::api::LanguageCode3::eng()),
                "",
            )
        };
        let starting = coordinator
            .try_acquire_lease(startup().0)
            .expect("the first startup takes the only slot");
        let idle = OneIdleWorker(std::sync::Mutex::new(Some(
            coordinator
                .try_acquire_lease(other_worker_load(500).0)
                .expect("the idle worker's lease fits"),
        )));
        let observer = RecordingObserver::default();
        let waiting = coordinator.queue_for_lease_every(startup(), &observer, &idle, POLL, POLL);
        tokio::pin!(waiting);
        assert!(
            tokio::time::timeout(POLL * 10, &mut waiting).await.is_err(),
            "the startup must wait while the only slot is taken"
        );
        assert!(
            idle.0.lock().expect("lock").is_some(),
            "a busy startup slot retired an idle worker"
        );

        starting.release();
        let granted = waiting.await.expect("granted once the slot is free");
        assert_eq!(observer.seen(), vec!["queued", "dequeued"]);
        assert!(
            idle.0.lock().expect("lock").is_some(),
            "the idle worker survives the whole wait"
        );
        granted.release();
    }

    /// Guards: A queued load larger than the declared host can ever offer
    /// (20,000 MB against a 14,000 MB ceiling) stops at once with a
    /// never-fits refusal carrying both figures, and its observer never hears
    /// it queued. A queued wait has no deadline, so a never-fit request that
    /// queued would wait for ever.
    /// Kind: policy
    /// Not a type: `final_or_congestion` sorts every refusal into final or
    /// congestion by an exhaustive match, but that `NeverFits` lands on the
    /// final side, rather than as a congestion relieved by room, is a
    /// semantic choice the types admit either way.
    /// State: [declared-host-ledger] An empty ledger, so the refusal comes
    /// from the ceiling alone.
    /// Concurrency: [declared-host-ledger] One attempt on this test's tokio
    /// runtime; nothing is released while it runs.
    #[tokio::test]
    async fn an_impossible_load_is_refused_at_once() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config);
        let observer = RecordingObserver::default();
        let outcome = coordinator
            .queue_for_lease_every(model_load(20_000), &observer, &NoIdleWorkers, POLL, POLL)
            .await;
        match outcome {
            Err(super::QueuedLeaseFailure::Refused(super::FinalRefusal::NeverFits(
                super::NeverFits {
                    needed_mb,
                    ceiling_mb,
                    ..
                },
            ))) => assert_eq!((needed_mb, ceiling_mb), (20_000, 14_000)),
            Err(other) => panic!("expected a never-fits refusal, got {other:?}"),
            Ok(_) => panic!("a load larger than the machine was granted"),
        }
        assert!(
            observer.seen().is_empty(),
            "an impossible load never queues"
        );
    }

    /// Guards: A worker's model load inside its own process's job-execution
    /// lease adds nothing to that owner's demand (Contract D), so it is
    /// admitted though the host reads as over-committed, and is counted
    /// inside the job's 13,000 MB rather than on top: a job never waits on
    /// its own reservation. Worker leases once stacked on job leases and
    /// showed hundreds of GB reserved for three jobs.
    /// Kind: policy
    /// Not a type: `DemandSide` gives every lease kind a side by exhaustive
    /// match, but that one owner's demand is the larger side rather than the
    /// sum, and that a request adding no demand skips the capacity check, are
    /// accounting choices no type states.
    /// State: [declared-host-ledger] The 13,000 MB job lease of this live
    /// process is written straight into the ledger, because admission would
    /// refuse it against the reserve.
    /// Concurrency: [declared-host-ledger] Synchronous; the one admitted
    /// load is released on the test thread.
    #[test]
    fn a_load_inside_its_owners_job_lease_is_admitted_on_a_full_host() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config.clone());
        inject_lease(
            &config,
            lease_record(
                MemoryLeaseKind::JobExecution,
                WorkerPid(std::process::id()),
                None,
                MemoryMb(13_000),
                "job",
                MachineTime::now(),
            ),
        );
        // 14,000 available less 13,000 reserved is under the 8,000 reserve.
        let inside = coordinator
            .try_acquire_lease(model_load(4_000).0)
            .expect("a sub-allocation of the job's lease is admitted");
        assert_eq!(
            coordinator.snapshot().expect("snapshot").active_reserved_mb,
            MemoryMb(13_000),
            "the load is counted inside the job's reservation, not on top"
        );
        inside.release();
    }

    /// Guards: Settling a loaded model's lease through its detached settler
    /// rewrites that lease in the shared ledger, so the host counts the
    /// resident model at the 1,000 MB it has yet to use, not the 4,000 MB it
    /// reserved to load.
    /// Kind: measurement
    /// Not a type: `LeaseSettler` is made only from its own lease and
    /// consumes itself, so it cannot name another lease; that its rewrite
    /// lands in the file every other process reads is a durable effect no
    /// type observes.
    /// State: [declared-host-ledger] One model lease of this live process;
    /// the settle is a second locked rewrite of the same file.
    /// Concurrency: [declared-host-ledger] The settle runs on the test thread
    /// rather than the blocking pool production uses, under the same lock.
    #[test]
    fn a_settled_lease_counts_its_new_reservation() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config);
        let lease = coordinator
            .try_acquire_lease(model_load(4_000).0)
            .expect("fits");
        lease.settler().settle(MemoryMb(1_000)).expect("settle");
        assert_eq!(
            coordinator.snapshot().expect("snapshot").active_reserved_mb,
            MemoryMb(1_000)
        );
        lease.release();
    }

    /// A coordinator for a declared host (`facts` under `server`, so its
    /// readings and its resolved tier), keeping its leases in `ledger`.
    fn declared_coordinator(
        server: &crate::config::ServerConfig,
        facts: crate::host_facts::HostFacts,
        ledger: HostMemoryRuntimeConfig,
    ) -> HostMemoryCoordinator {
        crate::host_facts::HostSnapshot::declared_in(server, facts, ledger.coordinator_path.clone())
            .runtime_host()
            .with_ledger(ledger)
            .memory_coordinator()
    }

    /// A coordinator for the default declared test host, keeping its leases
    /// in `ledger`.
    fn test_coordinator(ledger: HostMemoryRuntimeConfig) -> HostMemoryCoordinator {
        declared_coordinator(
            &crate::config::ServerConfig::default(),
            crate::host_facts::test_helpers::laptop_16gb(),
            ledger,
        )
    }

    fn test_runtime_config() -> (TempDir, HostMemoryRuntimeConfig) {
        test_runtime_config_with(
            MemoryMb(8_000),
            crate::config::WorkerStartupLimit::literal::<4>(),
        )
    }

    /// A private ledger that keeps `reserve` free, with `startups` worker
    /// startup slots; [`test_runtime_config`] is the common case.
    fn test_runtime_config_with(
        reserve: MemoryMb,
        startups: crate::config::WorkerStartupLimit,
    ) -> (TempDir, HostMemoryRuntimeConfig) {
        let dir = TempDir::new().expect("tmp dir for host-memory test");
        let coordinator_path: PathBuf = dir.path().join("ledger.json");
        let config = HostMemoryRuntimeConfig::from_sources(coordinator_path, reserve, startups);
        (dir, config)
    }

    /// A ledger record, for a test that writes leases directly.
    fn lease_record(
        kind: MemoryLeaseKind,
        owner_pid: WorkerPid,
        worker_pid: Option<WorkerPid>,
        reserved_mb: MemoryMb,
        label: &str,
        created_at: MachineTime,
    ) -> MemoryLeaseRecord {
        MemoryLeaseRecord {
            id: Uuid::new_v4().to_string(),
            kind,
            owner_pid,
            worker_pid,
            reserved_mb,
            label: label.to_owned(),
            created_at,
        }
    }

    /// Write a lease straight into the ledger, for a state admission would
    /// refuse to create (a job lease larger than the reserve allows).
    fn inject_lease(config: &HostMemoryRuntimeConfig, record: MemoryLeaseRecord) {
        with_locked_ledger(&config.coordinator_path, |ledger: &mut MemoryLedger| {
            ledger.leases.push(record);
            Ok::<(), super::UnusableHost>(())
        })
        .expect("inject lease");
    }

    /// Guards: One ledger access reclaims exactly the leases nothing live can
    /// still release, and keeps the rest. Reclaimed: a lease bound to a dead
    /// worker though its owner lives (Bug 2, ghost slots), including a model
    /// lease admitted for that worker and a startup lease rebound to it by
    /// `set_worker_pid`; an unbound lease of a dead owner (a crashed daemon,
    /// Contract F); and an unbound intent past the 30-minute pre-spawn
    /// deadline (Contract E). Kept: a live worker's lease and a fresh intent.
    /// Kind: policy
    /// Not a type: Liveness is the operating system's process table at the
    /// moment of pruning and age is wall-clock time, neither known when a
    /// lease is written. The owed lease-binding type (worker-bound, or an
    /// owner-bound intent, fixed by kind) would remove the admission and
    /// rebinding cases here, not this decision.
    /// State: [declared-host-ledger] The real process table: this test
    /// process is the live owner and worker, and PIDs 4,000,000 and
    /// 4,000,001 are taken as dead. Pruning reads liveness itself, with no
    /// seam to hand it an observed table (owed); the aged intent is dated
    /// 1970.
    /// Concurrency: [declared-host-ledger] Every lease names this process or
    /// a PID no test starts, so parallel tests cannot change any liveness it
    /// reads.
    #[test]
    fn each_ledger_access_reclaims_dead_bindings_and_expired_intents_only() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config.clone());
        let live = WorkerPid(std::process::id());
        // Known-dead PIDs, the reaper tests' convention.
        let dead_worker = WorkerPid(4_000_000);
        let dead_owner = WorkerPid(4_000_001);
        let now = MachineTime::now();
        let long_ago = MachineTime::from_timestamp(jiff::Timestamp::constant(1, 0));
        let lease = |kind: MemoryLeaseKind,
                     owner_pid: WorkerPid,
                     worker_pid: Option<WorkerPid>,
                     label: &str,
                     created_at: MachineTime| {
            lease_record(
                kind,
                owner_pid,
                worker_pid,
                MemoryMb(1_000),
                label,
                created_at,
            )
        };
        // Written in one locked access, so none is judged before the next.
        with_locked_ledger(&config.coordinator_path, |ledger: &mut MemoryLedger| {
            ledger.leases.extend([
                lease(
                    MemoryLeaseKind::JobExecution,
                    live,
                    Some(dead_worker),
                    "dead-worker",
                    now,
                ),
                lease(
                    MemoryLeaseKind::JobExecution,
                    dead_owner,
                    None,
                    "dead-owner",
                    now,
                ),
                lease(
                    MemoryLeaseKind::WorkerStartup,
                    live,
                    None,
                    "expired-intent",
                    long_ago,
                ),
                lease(
                    MemoryLeaseKind::ModelLoad,
                    live,
                    Some(live),
                    "live-worker",
                    now,
                ),
                lease(
                    MemoryLeaseKind::WorkerStartup,
                    live,
                    None,
                    "fresh-intent",
                    now,
                ),
            ]);
            Ok::<(), super::UnusableHost>(())
        })
        .expect("write the ledger");

        // Taken through admission: a model lease names its worker from the
        // start, and a startup lease is rebound to its worker once spawned.
        let model = coordinator
            .try_acquire_lease(
                super::WorkerLeaseRequest::model_load(dead_worker, "coref", MemoryMb(500)).0,
            )
            .expect("the model lease fits");
        let startup = coordinator
            .try_acquire_lease(
                super::WorkerLeaseRequest::worker_startup(
                    crate::worker::WorkerProfile::Io,
                    &crate::api::WorkerLanguage::from(crate::api::LanguageCode3::eng()),
                    "",
                )
                .0,
            )
            .expect("the startup lease fits");
        startup
            .set_worker_pid(dead_worker)
            .expect("rebind the startup lease to its worker");
        // Forgotten, not dropped: a drop releases the lease and would hide
        // whether pruning reclaimed it.
        std::mem::forget(model);
        std::mem::forget(startup);

        let snapshot = coordinator.snapshot().expect("snapshot");
        assert_eq!(
            snapshot.active_lease_labels,
            vec![
                "ModelLoad:live-worker:1000MB".to_owned(),
                "WorkerStartup:fresh-intent:1000MB".to_owned(),
            ]
        );
        assert_eq!(snapshot.active_reserved_mb, MemoryMb(2_000));
    }

    // ============================================================
    // Memory-accounting contract tests (2026-05-01 Feynman-discipline
    // pass). These tests are written from FIRST PRINCIPLES about what
    // a memory-reservation subsystem should do, not from inspection of
    // the implementation. Tests that fail are evidence that either the
    // contract is wrong (correct it) or the system violates it (bug).
    // ============================================================

    /// Guards: On a declared host the coordinator's capacity edge is exact
    /// and the same on every machine: 6,000 MB is admitted and 6,001 MB is
    /// refused for good against 14,000 MB available and an 8,000 MB reserve,
    /// with those three figures in the refusal. The ceiling once came from
    /// the RAM of whichever machine ran the decision.
    /// Kind: policy
    /// Not a type: `HostCeiling::admits` is the one comparison both
    /// feasibility decisions read, but whether the reserve edge is inclusive,
    /// and whether a declared host's ceiling is its available or its total
    /// RAM, are choices the arithmetic types leave open.
    /// State: [declared-host-ledger] An empty ledger; the request is built
    /// raw because the public constructors fix their sizes, and the refused
    /// attempt leaves the file as it was.
    /// Concurrency: [declared-host-ledger] Two synchronous attempts in
    /// order on the test thread.
    #[test]
    fn a_lease_is_admitted_exactly_up_to_the_reserve_on_a_declared_host() {
        let (_dir, config) = test_runtime_config();
        let coordinator = test_coordinator(config);
        let request = |reserved_mb| MemoryLeaseRequest {
            kind: MemoryLeaseKind::WorkerStartup,
            reserved_mb: MemoryMb(reserved_mb),
            label: "boundary".to_owned(),
            worker_pid: None,
        };

        let refused = coordinator
            .try_acquire_lease(request(6_001))
            .expect_err("one megabyte past the reserve was admitted");
        let HostMemoryError::NeverFits(super::NeverFits {
            needed_mb,
            ceiling_mb,
            reserve_mb,
            ..
        }) = refused
        else {
            panic!("expected a never-fits refusal, got {refused:?}");
        };
        assert_eq!((needed_mb, ceiling_mb, reserve_mb), (6_001, 14_000, 8_000));

        let admitted = coordinator
            .try_acquire_lease(request(6_000))
            .expect("exactly at the reserve");
        admitted.release();
    }

    /// Contract A: Conservation:
    /// Σ(reserved across leases) must never exceed (total − headroom).
    /// The coordinator should refuse a request that would push the
    /// total over capacity, not allocate beyond capacity.
    ///
    /// Test: simulate a finite-capacity host. Acquire reservations
    /// that fit. The next request that would exceed capacity must be
    /// rejected with `CapacityRejected`. The ledger sum must never
    /// transiently exceed (total − headroom).
    #[test]
    fn contract_a_capacity_rejection_when_sum_would_exceed_budget() {
        // The planner's arithmetic, directly; the coordinator's own
        // boundary on a declared host is
        // `a_lease_is_admitted_exactly_up_to_the_reserve_on_a_declared_host`.
        //
        // The contract statement is enforced by `plan_job_reservation`:
        // when the worst-case requested allocation would push beyond
        // (available - reserve_mb), it must return None (rejection).
        //
        // For a worst-case-rejecting-correctly test:
        //   available = 32 GB
        //   pending = 20 GB already reserved
        //   reserve_mb = 8 GB headroom
        //   per_worker = 8 GB; requesting 1 worker
        //
        // Math:  remaining = 32 - 20 - 8 = 4 GB; 1 worker needs 8 GB.
        // Expected: rejection (None).
        let result = plan_job_reservation(1, 8_000, 32_000, 8_000, 20_000);
        assert!(
            result.is_none(),
            "Contract A violated: planner allowed 1 worker × 8 GB when only 4 GB free above headroom (got {result:?})"
        );

        // Allowed case: reduce pending to leave room for 1 worker.
        let allowed = plan_job_reservation(1, 8_000, 32_000, 8_000, 16_000);
        assert!(
            allowed.is_some(),
            "Contract A: planner refused a request that should fit (32 - 16 - 8 - 8 = 0, equal to threshold)"
        );
    }

    /// Contract C: A 64 GB host with clean state must admit at least
    /// a 1-worker morphotag job. Per-worker budget for morphotag is
    /// 12 GB (8000 base × 1.5 `loading_overhead`, process mode); reserve
    /// headroom is 8 GB. With 64 GB available and 0 pending, the
    /// projected leftover after granting 1 worker is 64 − 0 − 12 = 52
    /// GB ≥ 8 GB reserve. The planner MUST grant at least 1 worker.
    ///
    /// This is the "tragicomic" case from a historical incident:
    /// several 64 GB fleet hosts reportedly couldn't run morphotag
    /// with default config, even though "they sure as hell can."
    /// This test pins what the planner is supposed to do.
    #[test]
    fn contract_c_64gb_host_with_clean_state_admits_1_worker_morphotag() {
        // morphotag per-worker = 8000 × 1.5 = 12000 MB (process mode)
        let result = plan_job_reservation(
            1,      // requested_workers
            12_000, // per_worker_budget
            64_000, // available_mb (clean 64 GB host, no other load)
            8_000,  // reserve_mb (host headroom)
            0,      // pending_reserved_mb
        );
        assert!(
            result.is_some(),
            "Contract C violated: 64 GB host with clean state cannot admit 1-worker morphotag (per-worker=12 GB, reserve=8 GB). Math: 64 - 0 - 12 = 52 ≥ 8."
        );
        let (granted, reserved_mb) = result.unwrap();
        assert_eq!(granted, 1);
        assert_eq!(reserved_mb, 12_000);
    }

    /// Guards: A configured reserve larger than a small host can spare is
    /// capped at a quarter of what is available, so a 16 GB host still
    /// admits one 12 GB worker: the 8 GB reserve is capped to 4 GB, and
    /// 16 - 12 = 4 meets it exactly.
    /// Kind: policy
    /// Not a type: The cap is arithmetic over three measured quantities
    /// (available RAM, the per-worker budget and the configured reserve);
    /// that a quarter of what is available is the most a reserve may hold
    /// back is the chosen policy, and the equality edge is visible only by
    /// planning.
    /// State: None. A pure planning function over literal megabytes.
    /// Concurrency: None. No ledger, file or process is read.
    #[test]
    fn contract_c_16gb_laptop_with_clean_state_admits_1_worker_morphotag() {
        let result = plan_job_reservation(1, 12_000, 16_000, 8_000, 0);
        assert!(
            result.is_some(),
            "Contract C violated: 16 GB laptop with clean state cannot admit 1-worker morphotag. Math: 16 - 0 - 12 = 4, reserve=8. Either the per-worker budget is too high or the reserve is too high for small hosts. Design intent (runtime.rs:218): 'batchalign3 runs on 16 GB laptops through 256 GB servers without manual tuning', that's not happening with current constants."
        );
    }

    #[test]
    fn pressure_levels_follow_available_headroom() {
        assert_eq!(
            pressure_level_for(MemoryMb(64_000), MemoryMb(8_192)),
            HostMemoryPressureLevel::Healthy
        );
        assert_eq!(
            pressure_level_for(MemoryMb(12_000), MemoryMb(8_192)),
            HostMemoryPressureLevel::Guarded
        );
        assert_eq!(
            pressure_level_for(MemoryMb(9_000), MemoryMb(8_192)),
            HostMemoryPressureLevel::Constrained
        );
        assert_eq!(
            pressure_level_for(MemoryMb(8_192), MemoryMb(8_192)),
            HostMemoryPressureLevel::Critical
        );
    }

    /// On 32 GB available the 8192 MB reserve caps at 8000 MB; the
    /// planner clamps 8 requested workers down to 4.
    #[test]
    fn job_planner_reduces_worker_count_to_fit_headroom() {
        let planned =
            plan_job_reservation(8, 6_000, 32_000, 8_192, 0).expect("some worker count should fit");
        assert_eq!(planned, (4, 24_000));
    }

    /// Pending reservations are subtracted before the headroom check.
    #[test]
    fn job_planner_accounts_for_pending_reservations() {
        let planned = plan_job_reservation(4, 4_000, 24_000, 8_192, 6_000)
            .expect("some worker count should fit");
        assert_eq!(planned, (3, 12_000));
    }

    /// On a host where even one worker would overflow the headroom
    /// after pending demand, the planner rejects.
    #[test]
    fn job_planner_rejects_when_even_one_worker_breaks_reserve() {
        assert!(plan_job_reservation(2, 8_000, 6_000, 8_192, 1_000).is_none());
    }

    /// Guards: A worker's request is refused for good only when it, plus the
    /// models that same worker keeps resident, exceeds what the host can ever
    /// offer: 3,000 MB beside its own 4,000 MB model needs 7,000 MB against a
    /// 14,000 MB ceiling and an 8,000 MB reserve. The same 4,000 MB held by
    /// another worker, or by a sibling request on the same worker, is
    /// congestion that can clear. Before, the request alone was judged
    /// against total RAM and it waited for ever on its own worker.
    /// Kind: policy
    /// Not a type: `held_while_worker_waits` is an exhaustive per-kind match,
    /// so a new kind must choose; which kinds stay resident while their
    /// worker waits, and that only the requester's own worker counts, are
    /// semantic choices the types admit either way.
    /// State: [declared-host-ledger] Each case takes its held 4,000 MB lease
    /// through admission in a fresh ledger; the other worker is this test's
    /// parent process, so pruning keeps its lease.
    /// Concurrency: [declared-host-ledger] The three cases run in sequence
    /// on the test thread, and each case's lease is released with its ledger.
    #[test]
    fn a_request_never_fits_only_on_its_own_workers_resident_models() {
        let own = WorkerPid(std::process::id());
        // How the host answers a 3,000 MB request from this process's worker
        // while `held` is granted beside it.
        let answer = |held: super::WorkerLeaseRequest| {
            let (_dir, config) = test_runtime_config();
            let coordinator = test_coordinator(config);
            let _held = coordinator
                .try_acquire_lease(held.0)
                .expect("the held lease fits on its own");
            coordinator
                .try_acquire_lease(
                    super::WorkerLeaseRequest::model_request(own, "fa", MemoryMb(3_000)).0,
                )
                .map(drop)
        };

        match answer(model_load(4_000)) {
            Err(HostMemoryError::NeverFits(super::NeverFits {
                needed_mb,
                ceiling_mb,
                reserve_mb,
                ..
            })) => assert_eq!((needed_mb, ceiling_mb, reserve_mb), (7_000, 14_000, 8_000)),
            other => panic!("its own resident model: expected never-fits, got {other:?}"),
        }
        for (held, whose) in [
            (other_worker_load(4_000), "another worker's resident model"),
            (
                super::WorkerLeaseRequest::model_request(own, "fa", MemoryMb(4_000)),
                "a sibling request on the same worker",
            ),
        ] {
            match answer(held) {
                Err(HostMemoryError::CapacityRejected { requested_mb, .. }) => {
                    assert_eq!(requested_mb, 3_000, "{whose}");
                }
                other => panic!("{whose}: expected congestion, got {other:?}"),
            }
        }
    }

    /// Guards: The machine-wide ML test lock, which reserves nothing, is
    /// never refused as too large, even with a configured reserve (20,000 MB)
    /// above everything the declared host can offer, so real-model tests can
    /// take the lock on a machine smaller than the reserve.
    /// Kind: policy
    /// Not a type: Today a zero `reserved_mb` is the sentinel marking the
    /// lock as asking for no memory, honoured by a `reserved_mb > 0` guard in
    /// admission; the owed type separates the lock from memory reservations
    /// (a request enum whose lock variant has no size), after which this test
    /// and that guard both go.
    /// State: [declared-host-ledger] Built with its own 20,000 MB reserve
    /// instead of the shared 8,000 MB one; the lock is taken in an empty
    /// ledger and dropped with it.
    /// Concurrency: [declared-host-ledger] One synchronous attempt, and the
    /// lock it takes lives in this private ledger, not the machine's.
    #[test]
    fn a_request_for_no_memory_is_never_refused_as_too_large() {
        let (_dir, config) = test_runtime_config_with(
            MemoryMb(20_000),
            crate::config::WorkerStartupLimit::literal::<4>(),
        );
        let coordinator = test_coordinator(config);
        let lock = MemoryLeaseRequest {
            kind: MemoryLeaseKind::MlTestExclusive,
            reserved_mb: MemoryMb(0),
            label: "test lock".to_owned(),
            worker_pid: None,
        };
        assert!(
            !matches!(
                coordinator.try_acquire_lease(lock),
                Err(HostMemoryError::NeverFits { .. })
            ),
            "a zero-MB lock cannot be too large for any host"
        );
    }

    /// Guards: A job plan is refused for good exactly when the planner, with
    /// its reserve capped at a quarter of what is available, would refuse one
    /// worker on the host idle at its ceiling. A 256 MB host is refused with
    /// the capped 64 MB reserve in the refusal, while a 13,900 MB configured
    /// reserve on the 14,000 MB declared laptop still grants one worker.
    /// Before, a never-fit plan waited out its bounded wait and was requeued
    /// for ever.
    /// Kind: policy
    /// Not a type: The quarter-of-available cap is a tuning choice, and the
    /// never-fits check reaches it by calling `plan_job_reservation` again
    /// rather than through one planner verdict (grant, congestion, never
    /// fits); that verdict type is owed and would leave this test only the
    /// cap itself to pin.
    /// State: [declared-host-ledger] Two declared hosts, a 256 MB one and
    /// the 16 GB laptop, each with its own temporary ledger and configured
    /// reserve; the granted plan's lease is released before its ledger goes.
    /// Concurrency: [declared-host-ledger] The two plans are made one after
    /// the other on the test thread, never sharing a ledger file.
    #[test]
    fn a_job_plan_is_refused_for_good_only_when_one_worker_cannot_fit_the_idle_host() {
        // One morphotag worker planned on `facts` with `reserve_mb`
        // configured; the plan's lease is released inside, while its
        // ledger directory still exists.
        let plan = |facts: crate::host_facts::HostFacts, reserve_mb: u64| {
            let (_dir, ledger) = test_runtime_config_with(
                MemoryMb(reserve_mb),
                crate::config::WorkerStartupLimit::literal::<4>(),
            );
            declared_coordinator(&crate::config::ServerConfig::default(), facts, ledger)
                .try_plan_job_execution(
                    crate::api::ReleasedCommand::Morphotag,
                    crate::api::NumWorkers(1),
                    "plan",
                )
                .map(|plan| plan.granted_workers.0)
        };

        // A machine smaller than one morphotag worker's budget: even idle,
        // the planner cannot grant one worker, so waiting cannot help.
        let mut tiny = crate::host_facts::test_helpers::laptop_16gb();
        tiny.ram_total_mb = 256;
        tiny.ram_available_mb = 256;
        match plan(tiny, 512) {
            Err(HostMemoryError::NeverFits(super::NeverFits {
                ceiling_mb,
                reserve_mb,
                ..
            })) => assert_eq!((ceiling_mb, reserve_mb), (256, 64)),
            other => panic!("expected never-fits, got {other:?}"),
        }

        // A reserve nearly the size of the host is capped at a quarter of
        // it, by the planner and by its never-fits check alike.
        assert_eq!(
            plan(crate::host_facts::test_helpers::laptop_16gb(), 13_900)
                .expect("the planner grants one worker on the idle declared host"),
            1
        );
    }

    /// Guards: A job's per-worker budget is clamped to the host's resolved memory tier: the same 64 GB host plans one morphotag worker at the Small tier's 3 GB Stanza envelope when the operator declares Small, and at a larger envelope when nothing is declared and the RAM sizes it Large.
    /// Kind: journey
    /// Not a type: The coordinator can only be built from a resolved `RuntimeHost`, so it holds the declared tier; that the planner clamps with that tier, rather than one sized from the readings, is wiring observable only by planning.
    /// State: Two declared 64 GB hosts, each with a private temporary ledger; no worker starts.
    /// Concurrency: None. Each plan takes and drops a lease in its own ledger.
    #[test]
    fn a_job_plan_follows_the_declared_memory_tier() {
        let planned_mb = |server: crate::config::ServerConfig| {
            let (_dir, ledger) = test_runtime_config();
            let coordinator = declared_coordinator(
                &server,
                crate::host_facts::test_helpers::apple_silicon_64gb(),
                ledger,
            );
            let plan = coordinator
                .try_plan_job_execution(
                    crate::api::ReleasedCommand::Morphotag,
                    crate::api::NumWorkers(1),
                    "plan",
                )
                .expect("one worker fits an idle 64 GB host");
            plan.reserved_mb
        };
        let declared_small = planned_mb(crate::config::ServerConfig {
            memory_tier: Some(crate::types::runtime::MemoryTierKind::Small),
            ..Default::default()
        });
        let undeclared = planned_mb(crate::config::ServerConfig::default());
        assert_eq!(declared_small, MemoryMb(3_000));
        assert!(undeclared > declared_small, "{undeclared:?}");
    }
}
