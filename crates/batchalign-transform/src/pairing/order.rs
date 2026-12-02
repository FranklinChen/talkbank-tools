//! The order test: how far an ordered chain of anchors exceeds what the same
//! number of anchors in random order gives.
//!
//! A bit-for-bit port of the research scorer's null: small anchor counts are
//! simulated with a fixed xorshift seed, large ones use the
//! Baik-Deift-Johansson limit. Identical constants and operation order give
//! identical moments, which the parity test checks to three decimals.
//!
//! The moments are a pure function of the anchor count, so they are
//! computed once per process: each simulated count fills its own write-once
//! cell, and later jobs only read it.

use std::sync::OnceLock;

use super::counts::{OrderZ, OrderedAnchors, SharedAnchors};

/// Mean and standard deviation of the longest increasing chain of a random
/// permutation of the shared anchors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NullMoments {
    mean: f64,
    sd: f64,
}

impl NullMoments {
    /// Expected chain length in random order.
    #[must_use]
    pub const fn mean(self) -> f64 {
        self.mean
    }

    /// Its standard deviation.
    #[must_use]
    pub const fn sd(self) -> f64 {
        self.sd
    }
}

/// An ordered chain scored against its null.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderScore {
    ordered: OrderedAnchors,
    null: NullMoments,
    z: OrderZ,
}

impl OrderScore {
    /// The null the chain was scored against.
    #[must_use]
    pub const fn null(self) -> NullMoments {
        self.null
    }

    /// The standard score.
    #[must_use]
    pub const fn z(self) -> OrderZ {
        self.z
    }

    /// Ordered anchors of the scored chain beyond the null's mean.
    pub(super) fn excess(self) -> f64 {
        self.ordered.get() as f64 - self.null.mean
    }
}

/// Whether the order test could score a pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OrderEvidence {
    /// Fewer than two shared anchors: every order is equally likely, so the
    /// null has no spread and order says nothing.
    NoSpread,
    /// The chain's score.
    Scored(OrderScore),
}

const SIMULATED_UP_TO: usize = 400;
const REPLICATES: usize = 1000;
const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
/// Mean and standard deviation of the GUE Tracy-Widom distribution.
const TW2: (f64, f64) = (-1.771_086_8, 0.901_773_3);

/// Simulated moments by anchor count, filled on first use.
static SIMULATED: [OnceLock<NullMoments>; SIMULATED_UP_TO + 1] =
    [const { OnceLock::new() }; SIMULATED_UP_TO + 1];

/// Score `ordered` of `shared` anchors.
pub(super) fn score(shared: SharedAnchors, ordered: OrderedAnchors) -> OrderEvidence {
    let null = moments(shared.get());
    match null.sd > 0.0 {
        true => OrderEvidence::Scored(OrderScore {
            ordered,
            null,
            z: OrderZ::new((ordered.get() as f64 - null.mean) / null.sd),
        }),
        false => OrderEvidence::NoSpread,
    }
}

fn moments(k: usize) -> NullMoments {
    match SIMULATED.get(k) {
        Some(cell) => *cell.get_or_init(|| simulate(k)),
        None => limit(k),
    }
}

fn simulate(k: usize) -> NullMoments {
    let mut state = SEED ^ (k as u64);
    let mut permutation: Vec<usize> = (0..k).collect();
    let mut tails: Vec<usize> = Vec::with_capacity(k);
    let (mut sum, mut squares) = (0.0, 0.0);
    for _ in 0..REPLICATES {
        // Fisher-Yates driven by xorshift64*; the permutation carries over
        // between replicates, as in the research scorer.
        for i in (1..k).rev() {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let draw = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
            permutation.swap(i, (draw % (i as u64 + 1)) as usize);
        }
        let length = increasing_chain(&permutation, &mut tails) as f64;
        sum += length;
        squares += length * length;
    }
    let n = REPLICATES as f64;
    let mean = sum / n;
    NullMoments {
        mean,
        sd: (squares / n - mean * mean).max(0.0).sqrt(),
    }
}

fn limit(k: usize) -> NullMoments {
    let k = k as f64;
    let scale = k.powf(1.0 / 6.0);
    NullMoments {
        mean: 2.0 * k.sqrt() + TW2.0 * scale,
        sd: TW2.1 * scale,
    }
}

/// Length of the longest strictly increasing subsequence, using `tails` as
/// scratch. Strict, like the anchor chain in `measure`: the null and the
/// observed chain must follow the same tie rule for z to mean anything.
fn increasing_chain(sequence: &[usize], tails: &mut Vec<usize>) -> usize {
    tails.clear();
    for &value in sequence {
        let rank = tails.partition_point(|&tail| tail < value);
        match tails.get_mut(rank) {
            Some(tail) => *tail = value,
            None => tails.push(value),
        }
    }
    tails.len()
}
