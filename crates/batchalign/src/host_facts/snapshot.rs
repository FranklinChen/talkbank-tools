//! One reading of the host, taken where a process is composed.
//!
//! Total memory, the CPU count and the GPU are fixed for a process's
//! lifetime, and [`HostFacts`] says so: it is a startup snapshot. Everything
//! derived from those facts (the operator's overrides resolved against them,
//! the memory tier, the execution policy) is derived here, once, from the one
//! reading, and handed down as this value.
//!
//! Before this type, a server read the host in five places at startup and once
//! more for every job (the dispatch context re-ran detection, including the
//! `nvidia-smi` probe on non-Apple hosts), each a separate place an unreadable
//! host had to be handled and a separate chance for two readings to disagree.
//! Now the composing caller ([`HostSnapshot::read`]) is the only one that can
//! meet [`HostUnreadable`]; everything downstream takes the snapshot and cannot
//! fail on the host.
//!
//! Live readings (available memory for admission, the process table, the load
//! average) are deliberately not stored here: they change while the process
//! runs, and each consumer has its own policy for an unreadable one. What is
//! here is WHERE they come from ([`HostReadings`]): the live machine for a
//! snapshot that [`HostSnapshot::read`] took, the declared facts for one that
//! [`HostSnapshot::for_tests`] made. Every consumer that reads memory or load
//! takes it from the snapshot (directly, or through the [`RuntimeHost`] a
//! worker launch carries), so a declared host is declared all the way down:
//! the tier, the admission gates, the spawn guard, the job planner and the
//! ledger describe one machine.

use super::{EffectiveConfig, HostFacts, HostFactsSource, RealHostFactsSource};
use crate::config::ServerConfig;
use crate::host_memory::{
    DeclaredHost, HostMemoryCoordinator, HostMemoryRuntimeConfig, HostReadings, HostUnreadable,
    PrivateLedger, default_host_memory_ledger_path, private_test_ledger_path,
};
use crate::host_policy::HostExecutionPolicy;
use crate::types::runtime::MemoryTier;

/// The host's fixed facts and everything derived from them for one config.
///
/// The facts, the memory tier and the job-slot count all live in
/// `effective` (the facts and tier as its [`TieredFacts`]): one copy of
/// each, and the job-slot count the server runs with is the one `doctor`
/// reports.
#[derive(Debug, Clone)]
pub struct HostSnapshot {
    effective: EffectiveConfig,
    readings: HostReadings,
    ledger: HostMemoryRuntimeConfig,
}

impl HostSnapshot {
    /// Read this host once and resolve `config` against it.
    pub fn read(config: &ServerConfig) -> Result<Self, HostUnreadable> {
        Ok(Self::resolve(
            config,
            RealHostFactsSource.detect()?,
            HostReadings::Live,
            default_host_memory_ledger_path(),
        ))
    }

    /// Resolve `config` against `facts`, whose live figures come from
    /// `readings` and whose leases go in the ledger at `ledger_path`. Private:
    /// a snapshot is either read (live, the machine's ledger) or declared
    /// (declared figures, a ledger of its own), and the two constructors are
    /// what pair them.
    ///
    /// The ledger's reserve is the resolved `memory_gate_mb`: the gate the
    /// ledger enforces is the one `doctor` reports, because both read this
    /// one resolution.
    fn resolve(
        config: &ServerConfig,
        facts: HostFacts,
        readings: HostReadings,
        ledger_path: std::path::PathBuf,
    ) -> Self {
        let effective = EffectiveConfig::for_config(config, facts);
        let ledger = HostMemoryRuntimeConfig::from_sources(
            ledger_path,
            effective.memory_gate_mb.value(),
            config.max_concurrent_worker_startups,
        );
        Self {
            effective,
            readings,
            ledger,
        }
    }

    /// A snapshot of a declared host, for tests: no test's outcome may depend
    /// on the machine running it.
    ///
    /// The host is [`laptop_16gb`](super::test_helpers::laptop_16gb), shaped
    /// after the GitHub Actions runner: the smallest machine BA3 supports, in
    /// the Small tier. It is the only test host. Test servers used to run on
    /// a declared 64 GB host while their worker pools read the live machine,
    /// so one test described two machines and a third decided.
    ///
    /// Its ledger is this process's own
    /// ([`PrivateLedger::DeclaredHost`]): leases taken against declared
    /// memory never meet the machine's real servers, or another test
    /// binary's.
    #[must_use]
    pub fn for_tests(config: &ServerConfig) -> Self {
        Self::for_tests_in(
            config,
            private_test_ledger_path(PrivateLedger::DeclaredHost),
        )
    }

    /// The same declared host with a fixture-owned ledger. Pass this snapshot
    /// to both the app and its worker pool: unrelated test apps then cannot
    /// consume the capacity required to reach a particular boundary.
    #[must_use]
    pub fn for_tests_in(config: &ServerConfig, ledger_path: std::path::PathBuf) -> Self {
        Self::declared_in(config, super::test_helpers::laptop_16gb(), ledger_path)
    }

    /// A stated machine (one of [`super::test_helpers`]' fact sets) with a
    /// fixture-owned ledger, for a test whose boundary depends on what the
    /// host can hold: a model that genuinely needs more than the default
    /// laptop names the machine it needs instead of inflating that laptop.
    #[must_use]
    pub fn declared_in(
        config: &ServerConfig,
        facts: HostFacts,
        ledger_path: std::path::PathBuf,
    ) -> Self {
        let readings = HostReadings::Declared(DeclaredHost::from_facts(&facts));
        Self::resolve(config, facts, readings, ledger_path)
    }

    /// This machine, as `config` resolves it: the same facts, readings and
    /// ledger file, with the configuration's knobs, reserve and startup
    /// limit. An app built over prepared workers is resolved this way from
    /// its own configuration, so its store judges by the configuration it
    /// runs with; [`PreparedWorkers::host_for`](crate::PreparedWorkers::host_for)
    /// refuses one whose runtime half differs from the workers'.
    pub(crate) fn reconfigured(&self, config: &ServerConfig) -> Self {
        Self::resolve(
            config,
            self.facts().clone(),
            self.readings,
            self.ledger.coordinator_path.clone(),
        )
    }

    /// The facts as read.
    #[must_use]
    pub const fn facts(&self) -> &HostFacts {
        self.effective.host().facts()
    }

    /// The operator's overrides resolved against the facts.
    #[must_use]
    pub const fn effective(&self) -> &EffectiveConfig {
        &self.effective
    }

    /// The memory tier: the operator's declared tier, or the facts' RAM.
    #[must_use]
    pub const fn tier(&self) -> MemoryTier {
        self.effective.host().tier()
    }

    /// How many jobs may run at once: the operator's `max_concurrent_jobs`,
    /// or the recommendation for the resolved tier and the facts' CPU count.
    #[must_use]
    pub fn max_concurrent_jobs(&self) -> usize {
        usize::try_from(self.effective.max_concurrent_jobs.value()).unwrap_or(usize::MAX)
    }

    /// The execution policy the tier implies.
    #[must_use]
    pub const fn policy(&self) -> HostExecutionPolicy {
        HostExecutionPolicy::from_memory_tier(self.tier())
    }

    /// Where this host's live figures come from.
    #[must_use]
    pub const fn readings(&self) -> HostReadings {
        self.readings
    }

    /// The host-memory ledger coordinator for this host: the operator's
    /// ledger settings, deciding on this host's readings and memory tier.
    #[must_use]
    pub fn memory_coordinator(&self) -> HostMemoryCoordinator {
        HostMemoryCoordinator::for_host(self.runtime_host())
    }

    /// The part of this host a worker launch carries.
    #[must_use]
    pub fn runtime_host(&self) -> RuntimeHost {
        RuntimeHost {
            tier: self.tier(),
            readings: self.readings,
            ledger: self.ledger.clone(),
        }
    }
}

/// The host a worker launch is sized for and decides on: its memory tier,
/// where its live figures come from, and its memory ledger.
///
/// Made only by [`HostSnapshot::runtime_host`], so the three describe one
/// machine. They were separate public fields of the launch config, and a
/// struct update could pair a declared test tier with live readings, which
/// every test pool did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeHost {
    tier: MemoryTier,
    readings: HostReadings,
    ledger: HostMemoryRuntimeConfig,
}

impl RuntimeHost {
    /// The memory tier the launch is sized for.
    #[must_use]
    pub const fn tier(&self) -> MemoryTier {
        self.tier
    }

    /// Where the launch's live figures come from.
    #[must_use]
    pub const fn readings(&self) -> &HostReadings {
        &self.readings
    }

    /// A ledger coordinator deciding on this host's readings and memory tier.
    #[must_use]
    pub fn memory_coordinator(&self) -> HostMemoryCoordinator {
        HostMemoryCoordinator::for_host(self.clone())
    }

    /// The ledger this host's leases go in.
    #[must_use]
    pub(crate) const fn ledger(&self) -> &HostMemoryRuntimeConfig {
        &self.ledger
    }

    /// The same host with another ledger (a test's own path or reserve).
    /// The ledger carries no tier or readings, so this cannot pair the
    /// host with another machine's figures.
    #[must_use]
    pub fn with_ledger(self, ledger: HostMemoryRuntimeConfig) -> Self {
        Self { ledger, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::runtime::MemoryTierKind;

    /// Guards: The server's job-slot count follows the declared memory tier, not the facts' RAM: the 4-CPU test host gets 1 slot undeclared (its RAM sizes to Small) and 4 when declared Large.
    /// Kind: journey
    /// Not a type: `TieredFacts` fixes where the tier comes from, but that the snapshot's slot count is the recommender's value for that tier, rather than a second formula, is wiring observable only end to end from a config.
    /// State: None. Two declared test snapshots built fully in memory.
    /// Concurrency: None. Each snapshot owns its config and facts.
    #[test]
    fn job_slots_follow_the_declared_tier() {
        let undeclared = HostSnapshot::for_tests(&ServerConfig::default());
        let declared = HostSnapshot::for_tests(&ServerConfig {
            memory_tier: Some(MemoryTierKind::Large),
            ..Default::default()
        });
        assert_eq!(undeclared.max_concurrent_jobs(), 1);
        assert_eq!(declared.max_concurrent_jobs(), 4);
    }

    /// Guards: A declared snapshot's readings equal its own facts and a live snapshot's readings are marked Live.
    /// Kind: contract
    /// Not a type: `HostReadings` is a closed Declared/Live choice, but that `for_tests` pairs declared facts with Declared readings and read pairs live detection with Live is a constructor invariant a bare enum cannot enforce.
    /// State: The read snapshot reads this host's memory once; the declared snapshot stays in memory.
    /// Concurrency: None. Each snapshot is built and read synchronously.
    #[test]
    fn a_declared_snapshot_reads_its_own_facts() {
        let declared = HostSnapshot::for_tests(&ServerConfig::default());
        let memory = declared.readings().memory().expect("declared");
        assert_eq!(memory.total_mb.0, declared.facts().ram_total_mb);
        assert_eq!(memory.available_mb.0, declared.facts().ram_available_mb);
        assert_eq!(
            declared.readings().logical_cpus(),
            declared.facts().cpu_logical_count
        );
        assert_eq!(declared.runtime_host().tier(), declared.tier());
        let read = HostSnapshot::read(&ServerConfig::default()).expect("readable");
        assert_eq!(read.readings(), HostReadings::Live);
    }

    /// Guards: A live-read snapshot derives its tier from the very facts it reports.
    /// Kind: journey
    /// Not a type: `HostSnapshot::read` takes one live host reading; that the reported facts and the resolved tier come from the same reading (not two polls that disagree) is an external consistency no type pins.
    /// State: Reads this host's memory once through the real source.
    /// Concurrency: None. One synchronous read in this process.
    #[test]
    fn reading_this_host_resolves_from_the_same_facts_it_reports() {
        let snapshot =
            HostSnapshot::read(&ServerConfig::default()).expect("the test host reports its memory");
        assert!(snapshot.facts().ram_total_mb > 0);
        assert_eq!(
            snapshot.tier(),
            MemoryTier::from_total_mb(snapshot.facts().ram_total_mb)
        );
    }
}
