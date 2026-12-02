//! The one threshold set of the pairing check.

use super::counts::{
    ExpectedAnchors, OrderZ, RecordingCount, SupportedCount, TranscriptDeciles, UnitCount,
};

/// The thresholds of the transcript and recording pairing check, kept as
/// one set because they were qualified together and are only valid
/// together.
///
/// Qualification: the phrase width, distinctive-recording limit, order z
/// and expected-anchor floor were fixed before a held-out test and scored
/// on it on 2026-11-25 (a held-out set of staged swapped pairings, their
/// correct pairings and truncated recordings, recognized by a different
/// engine from the design set). The repeat-discounted exposure gate was
/// qualified on 2026-11-30 against controlled recognition loops and the
/// same held-out outcomes, and the set was adopted on 2026-12-01. Document:
/// `book/src/batchalign/developer/transcript-recording-pairing.md`.
///
/// `min_supported` is not from the qualification: the research scorer
/// calibrated from any number of supported pairs, and the adopted design
/// requires that a job of one file has no batch rate. Two is the smallest
/// value meeting that requirement; see the book page.
///
/// The struct is `non_exhaustive`, so no other rule can be built outside
/// this crate, and no function takes a rule as a parameter: every
/// computation reads [`QUALIFIED_RULE`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct PairingRule {
    /// Units per phrase (word bigrams for words).
    pub phrase_width: UnitCount,
    /// A phrase counts as distinctive when the recognitions of at most this
    /// many distinct recordings of the job contain it.
    pub distinctive_recordings: RecordingCount,
    /// Order z at or above which a pairing is supported.
    pub support_z: OrderZ,
    /// A supported pairing whose ordered chain starts in at most this many
    /// tenths of the transcript is supported only in part.
    pub partial_spread: TranscriptDeciles,
    /// Both expectations of a correct pairing's ordered anchors must reach
    /// this for an unsupported pairing to warrant a warning.
    pub expected_floor: ExpectedAnchors,
    /// Width of the exact phrase whose later, disjoint repetition masks
    /// recognition positions out of the repeat-discounted exposure.
    pub repeat_width: UnitCount,
    /// Supported pairs a job needs before it has a batch rate.
    pub min_supported: SupportedCount,
}

/// The qualified pairing rule.
pub const QUALIFIED_RULE: PairingRule = PairingRule {
    phrase_width: UnitCount::new(2),
    distinctive_recordings: RecordingCount::new(3),
    support_z: OrderZ::new(4.0),
    partial_spread: TranscriptDeciles::new(4),
    expected_floor: ExpectedAnchors::new(25.0),
    repeat_width: UnitCount::new(8),
    min_supported: SupportedCount::new(2),
};

// A job of one file has at most one supported pair, so it can never be
// calibrated; a zero phrase width would make `windows` panic.
const _: () = assert!(QUALIFIED_RULE.min_supported.get() >= 2);
const _: () = assert!(QUALIFIED_RULE.phrase_width.get() > 0);
const _: () = assert!(QUALIFIED_RULE.repeat_width.get() > 0);
