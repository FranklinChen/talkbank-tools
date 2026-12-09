//! The host's logical CPU count as one typed fact.
//!
//! Every worker-count recommendation and the CPU spawn gate divide by or
//! compare against this count. It used to be a bare `u32` read in two places
//! (host-facts detection and the live CPU gate), each with its own fallback,
//! and readers guarded against a zero neither producer could return.
//! [`LogicalCpus`] is minted by one detection ([`LogicalCpus::detect`]), by
//! deserializing declared facts, or as a checked literal, so zero
//! is unrepresentable and no reader re-checks it.

use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

/// The number of logical CPUs (SMT siblings included) on a host. Never zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LogicalCpus(NonZeroU32);

impl LogicalCpus {
    /// The running host's count, from `std::thread::available_parallelism`.
    /// One when the OS cannot report it: a process that cannot read its own
    /// parallelism has larger problems, and one keeps every recommendation
    /// and the CPU gate meaningful. The only place the count is observed.
    #[must_use]
    pub fn detect() -> Self {
        Self(
            std::thread::available_parallelism()
                .map(|count| NonZeroU32::try_from(count).unwrap_or(NonZeroU32::MAX))
                .unwrap_or(NonZeroU32::MIN),
        )
    }

    /// A literal count for a declared host shape, checked nonzero when the
    /// constant is evaluated.
    #[must_use]
    pub const fn literal<const N: u32>() -> Self {
        const { assert!(N > 0, "a host has at least one logical CPU") };
        Self(NonZeroU32::MIN.saturating_add(N - 1))
    }

    /// The count as a plain number, for arithmetic and display.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl fmt::Display for LogicalCpus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
