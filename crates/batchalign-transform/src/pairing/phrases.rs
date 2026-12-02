//! Phrase positions on one side of a pair, and the job's phrase reference.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::marker::PhantomData;

use super::input::{LexicalUnit, Recognition};
use super::rule::QUALIFIED_RULE;

/// A unit position in one side's sequence. The side travels in the type,
/// so a transcript position cannot be compared with or stored as a
/// recognition position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Position<Side> {
    at: usize,
    side: PhantomData<Side>,
}

impl<Side> Position<Side> {
    fn new(at: usize) -> Self {
        Self {
            at,
            side: PhantomData,
        }
    }

    pub(super) const fn get(self) -> usize {
        self.at
    }
}

/// Where a phrase occurs on one side.
#[derive(Debug, Clone, Copy)]
pub(super) enum Occurrence<Side> {
    /// Exactly once, starting at this position.
    Once(Position<Side>),
    /// More than once: it cannot anchor a position.
    Repeated,
}

/// Every phrase of one side with its occurrence.
pub(super) struct PhraseIndex<'a, Side> {
    units: &'a [LexicalUnit],
    positions: HashMap<&'a [LexicalUnit], Occurrence<Side>>,
}

impl<'a, Side: Copy> PhraseIndex<'a, Side> {
    pub(super) fn observe(units: &'a [LexicalUnit]) -> Self {
        let width = QUALIFIED_RULE.phrase_width.get();
        let mut positions = HashMap::with_capacity(units.len().saturating_sub(width - 1));
        for (start, phrase) in units.windows(width).enumerate() {
            positions
                .entry(phrase)
                .and_modify(|occurrence| *occurrence = Occurrence::Repeated)
                .or_insert(Occurrence::Once(Position::new(start)));
        }
        Self { units, positions }
    }

    /// The side's units.
    pub(super) fn units(&self) -> &'a [LexicalUnit] {
        self.units
    }

    /// Every distinct phrase with its occurrence, in no particular order.
    pub(super) fn phrases(
        &self,
    ) -> impl Iterator<Item = (&'a [LexicalUnit], Occurrence<Side>)> + '_ {
        self.positions
            .iter()
            .map(|(phrase, occurrence)| (*phrase, *occurrence))
    }

    /// The occurrence of `phrase` on this side, if it occurs.
    pub(super) fn occurrence(&self, phrase: &[LexicalUnit]) -> Option<Occurrence<Side>> {
        self.positions.get(phrase).copied()
    }
}

/// The phrases the job cannot use as evidence: those heard in the
/// recognitions of more than `distinctive_recordings` distinct recordings
/// (a read passage, a routine greeting).
pub(super) struct PhraseReference<'a> {
    common: HashSet<&'a [LexicalUnit]>,
}

impl<'a> PhraseReference<'a> {
    /// Count recordings, not recognitions: two recognitions of one
    /// recording count once.
    pub(super) fn observe<'r, R: Eq + Hash + 'r>(
        recognitions: impl IntoIterator<Item = (&'r R, &'r PhraseIndex<'a, Recognition>)>,
    ) -> Self
    where
        'a: 'r,
    {
        let mut seen: HashSet<(&'a [LexicalUnit], &'r R)> = HashSet::new();
        let mut recordings_with: HashMap<&'a [LexicalUnit], usize> = HashMap::new();
        for (recording, index) in recognitions {
            for (phrase, _) in index.phrases() {
                if seen.insert((phrase, recording)) {
                    *recordings_with.entry(phrase).or_default() += 1;
                }
            }
        }
        let limit = QUALIFIED_RULE.distinctive_recordings.get();
        Self {
            common: recordings_with
                .into_iter()
                .filter_map(|(phrase, count)| (count > limit).then_some(phrase))
                .collect(),
        }
    }

    /// Whether `phrase` is distinctive: heard in at most the rule's number
    /// of recordings (a phrase no recognition contains is distinctive).
    pub(super) fn distinctive(&self, phrase: &[LexicalUnit]) -> bool {
        !self.common.contains(phrase)
    }
}
