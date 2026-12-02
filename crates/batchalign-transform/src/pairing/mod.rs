//! Does a transcript match the recording it is paired with?
//!
//! A pure scorer, with no I/O and no CHAT parsing: it takes the lexical units
//! of each transcript and of the recognition of its recording, both bound to
//! one recording identity, and returns one of three outcomes per pair:
//!
//! - [`PairingOutcome::Supported`]: the transcript's distinctive phrases occur
//!   in the recognition in the same order far beyond chance.
//! - [`PairingOutcome::Unsupported`]: they do not, although the job's own
//!   supported pairs say a correct pairing would have shown ample evidence.
//!   This is the only outcome that warrants a warning, and it can only be
//!   built by passing the exposure gate.
//! - [`PairingOutcome::TooLittle`]: neither can be said.
//!
//! The rule is a port of an offline research scorer, with its thresholds in
//! [`QUALIFIED_RULE`]. The book page
//! `book/src/batchalign/developer/transcript-recording-pairing.md` explains
//! the measurement, the qualification and the type graph.
//!
//! ```text
//! TranscriptWords<R> --+
//!                      +--> PairingEvidence<R> --> PairingJob<F, R> --assess--> JobAssessment<F, R>
//! RecognitionWords<R> -+        (same R only)                                   (outcome per pair,
//!                                                                                Calibration)
//! ```
//!
//! Extracting the units (words, or Han characters for Chinese scripts) from
//! a transcript or a recognizer's tokens is the caller's step; this module
//! only compares sequences.

mod counts;
mod input;
mod measure;
mod order;
mod outcome;
mod phrases;
mod rule;

#[cfg(test)]
mod tests;

pub use counts::{
    AnchorsPerDiscountedUnit, AnchorsPerRawUnit, AnchorsPerTestablePhrase, DiscountedExposure,
    DistinctiveExposure, ExpectedAnchors, OrderZ, OrderedAnchors, RawExposure, RecordingCount,
    SharedAnchors, SupportedCount, TestablePhrases, TranscriptDeciles, UnitCount,
};
pub use input::{
    DifferentRecordings, EmptyLexicalUnit, LexicalUnit, PairingEvidence, Recognition,
    RecognitionWords, Transcript, TranscriptWords, Words,
};
pub use measure::{Exposure, PairMeasurement};
pub use order::{NullMoments, OrderEvidence, OrderScore};
pub use outcome::{
    AssessedPair, BatchRate, Calibration, Expectations, JobAssessment, PairingJob, PairingOutcome,
    Shortfall, Spread, SufficientExposure, Support, Uncalibrated,
};
pub use rule::{PairingRule, QUALIFIED_RULE};
