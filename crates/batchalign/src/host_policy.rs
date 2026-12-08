//! Host-level execution policy resolved once from runtime configuration.
//!
//! Command metadata says what a command *can* do. The host policy says how this
//! machine runs it: whether local workers bootstrap an entire shared profile or
//! only one task to minimize resident memory, and whether a command that falls
//! back to sequential work on a constrained host must do so. How many jobs to
//! admit is a host recommendation (`host_facts::recommend_max_concurrent_jobs`),
//! not policy.

use crate::command_model::ConstrainedHostPolicy;
use crate::runtime::{MemoryTier, MemoryTierKind};
use crate::worker::WorkerBootstrapMode;

/// Resolved host-level execution policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostExecutionPolicy {
    /// How local worker processes should bootstrap.
    pub bootstrap_mode: WorkerBootstrapMode,
}

impl HostExecutionPolicy {
    /// Resolve host policy from one concrete memory tier.
    ///
    /// - Small (<24 GB): `Task` mode, separate single-task workers.
    /// - Medium (24-48 GB): `LazyProfile` mode, one worker per profile, not
    ///   pre-scaled.
    /// - Large/Fleet (>48 GB): `Profile` mode, one worker per profile,
    ///   pre-scaled for a batch.
    ///
    /// In every mode no model loads at a worker's start: each loads in its
    /// task's `ensure_task`, before the task's first request.
    #[must_use]
    pub const fn from_memory_tier(memory_tier: MemoryTier) -> Self {
        match memory_tier.kind {
            MemoryTierKind::Small => Self {
                bootstrap_mode: WorkerBootstrapMode::Task,
            },
            MemoryTierKind::Medium => Self {
                bootstrap_mode: WorkerBootstrapMode::LazyProfile,
            },
            MemoryTierKind::Large | MemoryTierKind::Fleet => Self {
                bootstrap_mode: WorkerBootstrapMode::Profile,
            },
        }
    }

    /// Whether this host should take the constrained-memory path.
    ///
    /// Both `Task` (small) and `LazyProfile` (medium) are constrained, they
    /// need careful memory management. Only `Profile` (large/fleet) is
    /// unconstrained.
    #[must_use]
    pub const fn is_constrained_host(self) -> bool {
        !matches!(self.bootstrap_mode, WorkerBootstrapMode::Profile)
    }

    /// Resolve the per-command file-parallelism hint under current host limits.
    pub(crate) fn resolved_file_parallelism(
        self,
        constrained_host: ConstrainedHostPolicy,
        suggested_parallelism: usize,
    ) -> usize {
        if self.is_constrained_host()
            && matches!(
                constrained_host,
                ConstrainedHostPolicy::SequentialFallback
                    | ConstrainedHostPolicy::DelegatedToSubcommands
            )
        {
            1
        } else {
            suggested_parallelism.max(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HostExecutionPolicy;
    use crate::command_model::ConstrainedHostPolicy;
    use crate::runtime::MemoryTier;
    use crate::worker::WorkerBootstrapMode;

    #[test]
    fn small_hosts_choose_task_bootstrap() {
        let policy = HostExecutionPolicy::from_memory_tier(MemoryTier::from_total_mb(16_000));
        assert_eq!(policy.bootstrap_mode, WorkerBootstrapMode::Task);
        assert!(policy.is_constrained_host());
    }

    #[test]
    fn medium_hosts_choose_lazy_profile() {
        let policy = HostExecutionPolicy::from_memory_tier(MemoryTier::from_total_mb(32_000));
        assert_eq!(policy.bootstrap_mode, WorkerBootstrapMode::LazyProfile);
        assert!(policy.is_constrained_host());
    }

    #[test]
    fn large_hosts_keep_profile_bootstrap() {
        let policy = HostExecutionPolicy::from_memory_tier(MemoryTier::from_total_mb(64_000));
        assert_eq!(policy.bootstrap_mode, WorkerBootstrapMode::Profile);
        assert!(!policy.is_constrained_host());
    }

    #[test]
    fn constrained_hosts_clamp_sequential_fallback_commands() {
        let policy = HostExecutionPolicy::from_memory_tier(MemoryTier::from_total_mb(16_000));
        assert_eq!(
            policy.resolved_file_parallelism(ConstrainedHostPolicy::SequentialFallback, 4),
            1
        );
        assert_eq!(
            policy.resolved_file_parallelism(ConstrainedHostPolicy::DelegatedToSubcommands, 4),
            1
        );
    }
}
