//! `EffectiveConfig`: the result of merging operator overrides with
//! `recommend()`'s output, against the detected `HostFacts`.
//!
//! Every production code site that today reads from `ServerConfig`,
//! `PoolConfig`, or `WorkerRuntimeConfig` for one of the host-facts-
//! migrated knobs eventually moves to read from `EffectiveConfig`
//! (Phase C2 of the migration). This module owns the merge logic;
//! callers do not implement override-vs-recommendation resolution
//! themselves.
//!
//! [`EffectiveConfig`] holds the resolved values. It is built only by
//! [`EffectiveConfig::for_config`], from the operator's [`ServerConfig`]
//! and the facts with the memory tier that configuration resolves
//! ([`TieredFacts`]). It keeps that host so per-command queries
//! (`max_workers_per_job(command)`) can compute the recommendation
//! lazily without callers re-passing it.
//!
//! Each knob is held as a [`Resolved`]: the recommendation and the
//! operator's override, from which the value in force is derived. A
//! report about a knob (doctor's override audit, `--explain`) reads the
//! same `Resolved` the server runs with, so it cannot describe a
//! recommendation the resolution did not use.
//!
//! Layer 3 owns the merge-precedence rules; see
//! `book/src/batchalign/developer/host-facts.md`.

use crate::api::{MemoryMb, ReleasedCommand};
use crate::config::ServerConfig;

use super::recommendations::{
    PerProfile, RecommendedKnobs, recommend, recommend_max_workers_per_job,
};
use super::{HostFacts, TieredFacts};

/// Where a resolved knob's value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueSource {
    /// The operator set the knob in `server.yaml`.
    OperatorOverride,
    /// No override; the host-facts recommendation is in force.
    Recommendation,
}

/// One knob after resolution: the host-facts recommendation and the
/// operator's override, if any.
///
/// The value in force is derived from those two ([`Self::value`]), never
/// stored beside them, and the only constructor is private to this module,
/// used by [`EffectiveConfig::resolve`]. So every reader, the server and
/// doctor's reports alike, sees one resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolved<T> {
    recommended: T,
    operator_override: Option<T>,
}

impl<T: Copy + PartialEq> Resolved<T> {
    /// The one constructor: a recommendation and the override beside it.
    const fn of(recommended: T, operator_override: Option<T>) -> Self {
        Self {
            recommended,
            operator_override,
        }
    }

    /// The value in force: the override when there is one, otherwise the
    /// recommendation.
    #[must_use]
    pub fn value(self) -> T {
        self.operator_override.unwrap_or(self.recommended)
    }

    /// What the host facts recommend, whether or not it is in force.
    #[must_use]
    pub const fn recommended(self) -> T {
        self.recommended
    }

    /// The operator's value, if they set one.
    #[must_use]
    pub const fn operator_override(self) -> Option<T> {
        self.operator_override
    }

    /// Where [`Self::value`] came from.
    #[must_use]
    pub const fn source(self) -> ValueSource {
        match self.operator_override {
            Some(_) => ValueSource::OperatorOverride,
            None => ValueSource::Recommendation,
        }
    }

    /// The override equals the recommendation, so deleting it from
    /// `server.yaml` changes nothing.
    #[must_use]
    pub fn redundant(self) -> bool {
        self.operator_override == Some(self.recommended)
    }
}

/// Resolved per-host configuration values, post-merge.
///
/// Construction goes through [`EffectiveConfig::resolve`]. Holds the
/// tiered host internally so the per-command `max_workers_per_job`
/// query can lazily compute the per-command recommendation when no
/// override is set, without forcing callers to pass it at every call
/// site.
#[derive(Debug, Clone)]
pub struct EffectiveConfig {
    /// Resolved `gpu_thread_pool_size`.
    pub gpu_thread_pool_size: Resolved<u32>,
    /// Resolved `force_cpu`.
    pub force_cpu: Resolved<bool>,
    /// Resolved `allow_mps`. The recommendation is always `false` (safe
    /// CPU); only the operator opts in.
    pub allow_mps: Resolved<bool>,
    /// Resolved `max_total_workers`.
    pub max_total_workers: Resolved<u32>,
    /// Resolved `max_concurrent_jobs`.
    pub max_concurrent_jobs: Resolved<u32>,
    /// Resolved `max_workers_per_key`, one count per worker profile.
    /// `server.yaml` carries one value, so an override is the same on all
    /// three profiles, and it is redundant only when it equals all three
    /// recommendations.
    pub max_workers_per_key_by_profile: Resolved<PerProfile<u32>>,
    /// Resolved `memory_gate_mb`. The recommendation is the fixed
    /// OS-protection floor [`MIN_FREE_MEMORY_MB`], not anything the host
    /// facts or the memory tier derive.
    ///
    /// [`MIN_FREE_MEMORY_MB`]: batchalign_types::memory::MIN_FREE_MEMORY_MB
    pub memory_gate_mb: Resolved<MemoryMb>,

    /// Operator override for `max_workers_per_job`, retained so
    /// `max_workers_per_job(command)` can apply it uniformly across
    /// commands. `None` means "fall through to the per-command
    /// recommendation computed from `host_facts`."
    max_workers_per_job_override: Option<u32>,

    /// The facts and resolved memory tier this config was resolved
    /// against, retained for the per-command recommendation and for
    /// [`HostSnapshot`](super::HostSnapshot), which reads its facts and
    /// tier from here rather than keeping copies of its own.
    host: TieredFacts,
}

impl EffectiveConfig {
    /// Resolve `config` against `facts`: each knob's override from the one
    /// configuration, and its recommendation from the facts with the memory
    /// tier that configuration gives them.
    ///
    /// Merge rule per knob: [`Resolved::value`]. Pure: the same inputs
    /// always produce the same `EffectiveConfig`.
    #[must_use]
    pub fn for_config(config: &ServerConfig, facts: HostFacts) -> Self {
        let host = TieredFacts::resolve(config, facts);
        let r: RecommendedKnobs = recommend(&host);
        Self {
            gpu_thread_pool_size: Resolved::of(r.gpu_thread_pool_size, config.gpu_thread_pool_size),
            force_cpu: Resolved::of(r.force_cpu, config.force_cpu),
            allow_mps: Resolved::of(false, config.allow_mps),
            max_total_workers: Resolved::of(r.max_total_workers, config.max_total_workers),
            max_concurrent_jobs: Resolved::of(r.max_concurrent_jobs, config.max_concurrent_jobs),
            max_workers_per_key_by_profile: Resolved::of(
                r.max_workers_per_key_by_profile,
                config.max_workers_per_key.map(PerProfile::uniform),
            ),
            memory_gate_mb: Resolved::of(
                batchalign_types::memory::MIN_FREE_MEMORY_MB,
                config.memory_gate_mb,
            ),
            max_workers_per_job_override: config.max_workers_per_job,
            host,
        }
    }

    /// The facts and memory tier this config was resolved against.
    #[must_use]
    pub const fn host(&self) -> &TieredFacts {
        &self.host
    }

    /// Resolved `max_workers_per_job` for one command.
    ///
    /// When the operator set `max_workers_per_job` it wins for every
    /// command (matches the legacy single-knob `ServerConfig` shape).
    /// Otherwise the per-command recommendation is computed from the
    /// stored facts.
    #[must_use]
    pub fn max_workers_per_job(&self, command: &ReleasedCommand) -> u32 {
        self.max_workers_per_job_override
            .unwrap_or_else(|| recommend_max_workers_per_job(&self.host, command))
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::{apple_silicon_64gb, undeclared};
    use super::*;

    fn cmd(name: &str) -> ReleasedCommand {
        ReleasedCommand::try_from(name).expect("test command literal must be valid")
    }

    /// Guards: `for_config` wires each operator override to its own knob:
    /// each scalar, `force_cpu` against a contrary recommendation, the
    /// uniform per-key count on all three profiles, the memory gate, and the
    /// per-job count, which carries no command and so is one lookup; and a
    /// knob without an override takes its recommendation.
    /// Kind: policy
    /// Not a type: Precedence itself is `Resolved::value`, written once for
    /// every knob, but several knobs are `Resolved<u32>`, so a resolution that
    /// paired `max_total_workers`'s recommendation with `max_concurrent_jobs`'s
    /// override would still compile. Per-knob newtypes (owed) would close
    /// that.
    /// State: None. One 64 GB Apple Silicon host (it recommends
    /// `force_cpu: true`) and one in-memory configuration whose values all
    /// differ from the recommendations; the per-job 13 exceeds the host's 12
    /// logical CPUs, so no recommendation can equal it.
    /// Concurrency: none
    #[test]
    fn each_override_reaches_its_own_knob() {
        let facts = apple_silicon_64gb();
        let r = recommend(&undeclared(facts.clone()));
        let config = ServerConfig {
            gpu_thread_pool_size: Some(7),
            force_cpu: Some(false),
            max_total_workers: Some(2),
            max_concurrent_jobs: Some(3),
            max_workers_per_job: Some(13),
            max_workers_per_key: Some(9),
            memory_gate_mb: Some(MemoryMb(16_000)),
            ..Default::default()
        };
        assert!(r.force_cpu, "the fixture's host recommends CPU");
        let effective = EffectiveConfig::for_config(&config, facts.clone());

        assert_eq!(effective.gpu_thread_pool_size.value(), 7);
        assert!(!effective.force_cpu.value());
        assert_eq!(effective.max_total_workers.value(), 2);
        assert_eq!(effective.max_concurrent_jobs.value(), 3);
        assert_eq!(effective.memory_gate_mb.value(), MemoryMb(16_000));
        assert_eq!(effective.max_workers_per_job(&cmd("transcribe")), 13);
        assert_eq!(
            effective.max_workers_per_key_by_profile.value(),
            PerProfile::uniform(9)
        );
        assert_eq!(effective.allow_mps.source(), ValueSource::Recommendation);

        let defaults = EffectiveConfig::for_config(&ServerConfig::default(), facts);
        assert_eq!(
            defaults.max_workers_per_key_by_profile.value(),
            r.max_workers_per_key_by_profile
        );
        assert!(!defaults.allow_mps.value());
    }
}
