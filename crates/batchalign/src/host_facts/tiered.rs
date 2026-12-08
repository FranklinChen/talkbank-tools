//! A host's facts together with the memory tier its configuration gives them.
//!
//! The memory tier decides how many jobs and how many workers per job a host
//! is recommended. It is either the tier the operator declared in
//! `server.yaml` (`memory_tier`) or the tier the host's RAM sizes to, and
//! [`ServerConfig::memory_tier_for_total`] is the rule that chooses.
//!
//! Every recommendation that depends on the tier takes a [`TieredFacts`],
//! never bare [`HostFacts`], and only [`TieredFacts::resolve`] makes one, so
//! no recommendation (and therefore neither `batchalign3 doctor` nor startup
//! validation) can size the tier differently from the server.

use super::HostFacts;
use crate::config::ServerConfig;
use crate::types::runtime::MemoryTier;

/// A host's facts and the memory tier the server configuration resolves
/// them to.
#[derive(Debug, Clone)]
pub struct TieredFacts {
    facts: HostFacts,
    tier: MemoryTier,
}

impl TieredFacts {
    /// Pair `facts` with the tier `config` gives them: the declared
    /// `memory_tier` if any, otherwise the tier the facts' RAM sizes to.
    #[must_use]
    pub fn resolve(config: &ServerConfig, facts: HostFacts) -> Self {
        let tier = config.memory_tier_for_total(facts.ram_total_mb);
        Self { facts, tier }
    }

    /// The facts as read (or declared).
    #[must_use]
    pub const fn facts(&self) -> &HostFacts {
        &self.facts
    }

    /// The resolved memory tier.
    #[must_use]
    pub const fn tier(&self) -> MemoryTier {
        self.tier
    }
}
