//! Forced alignment orchestration for CHAT files.
//!
//! Extracts pure-Rust FA logic from the `PyO3` bridge (`batchalign-core`) so that
//! both the `PyO3` layer and the root Rust workspace can share it.
//!
//! Pipeline: parse -> group utterances -> dispatch inference -> parse responses
//! -> inject timings -> postprocess -> generate %wor -> enforce monotonicity/E704.

pub mod alignment;
mod boundary_evidence;
mod bullet_extent;
pub mod coordinates;
mod expand_for_fillers;
mod extraction;
mod grouping;
mod injection;
mod main_bullets;
mod orchestrate;
pub mod origin;
pub mod outcome;
mod postprocess;
mod presence;
pub mod repair;
mod rescue_narrow_bullets;
pub(crate) mod resource_partition;
pub mod speech_rate;
mod split;
pub(crate) mod supplied_retry;
pub mod timing;
pub mod utr;
mod wor_refresh;
mod word_slots;

#[cfg(test)]
pub(crate) mod tests;

use self::coordinates::FaWindow;
use self::origin::Origin;
use crate::types::engines::FaTimingResolution;
use serde::{Deserialize, Serialize};
use talkbank_model::model::{ChatFile, DependentTier, Line, Utterance, Word, WordCategory};
use talkbank_model::{UtteranceIdx, WordIdx};

// Re-export public API so that `crate::chat_ops::fa::Foo` paths remain unchanged.
pub(crate) use self::alignment::align_fa_response_in;
pub use self::alignment::{align_fa_response, parse_fa_response};
pub(crate) use self::boundary_evidence::{
    BoundaryEvidencePolicy, BoundaryPair, WrittenBoundaryOrigins,
};
pub use self::bullet_extent::{
    update_utterance_bullet, update_utterance_bullet_with_boundary_policy,
};
pub use self::expand_for_fillers::expand_bullets_for_edge_fillers;
pub use self::extraction::collect_fa_words;
pub(crate) use self::extraction::walk_wor_units;
#[cfg(test)]
pub(crate) use self::grouping::group_with_declared_window_limit;
pub use self::grouping::{
    FaGroup, GroupSpan, GroupWords, Grouping, MAX_GROUP_LABEL_BYTES, SingleSpan,
    count_utterance_timing, group_utterances,
};
pub(crate) use self::grouping::{
    GroupUnit, GroupUnits, SourceBoundDocument, SourceBoundUtrInput, SourceIdentity,
};
pub use self::main_bullets::{
    FaProjection, GivenBulletError, KeptBulletError, KeptBulletsHeld, MainBulletAuthority,
    NonPositiveGivenBullet, UnparsedBullet,
};
pub(crate) use self::main_bullets::{KeptWordCuts, SuppliedRetrySource, SuppliedRetrySources};
pub use self::orchestrate::{
    DroppedWordTiming, FaApplied, FaDecisions, FaFinalized, KeptBulletYield, MonotonicityEffect,
    MonotonicityResult, OverlapEdge, TrimmedWordTiming, WordTier, finalize_without_injection,
    projection_without_injection_with_touched, retain_decision_evidence,
    strip_wor_from_monotonicity_stripped_utterances,
};
pub(crate) use self::orchestrate::{WrittenFaDecisions, apply_resolved_fa_groups};
pub use self::split::{AnchoredPart, AnchoredPiece, AnchoredSplit, Pieces, UnavailablePiece};
#[cfg(test)]
pub(crate) use self::wor_refresh::refresh_submitted_wor;
pub(crate) use self::wor_refresh::{
    CompleteWorAdmission, CompleteWorDocument, PartialWorAssessment, RefreshedWorDocument,
    RefreshedWorEntry, RefreshedWordSlots, adopt_prior_wor,
    refresh_existing_alignment_for_utterance,
};
// `#[cfg(test)]` (2026-09-01 review, item 12): test-fixture conveniences with
// no production caller; see their own doc comments in `orchestrate.rs`. The
// derive-only entry points (`apply_fa_results`, `enforce_monotonicity*`)
// joined them with `--main-bullets`: production always goes through an
// `FaProjection`, so a derive-only shortcut is a route around the keep policy.
#[cfg(test)]
pub use self::orchestrate::{
    apply_fa_results, apply_fa_results_with_projection_policy, enforce_monotonicity,
    enforce_monotonicity_with_policy,
};
pub use self::presence::RecordingPresence;
pub(crate) use self::presence::{StrippedOffRecordTiming, strip_off_record_timing};
#[cfg(test)]
pub use self::repair::repair_bullets;
pub use self::repair::{BulletRepairPolicy, RepairDecision, RepairResult, RepairStats};
pub use self::rescue_narrow_bullets::rescue_narrow_bullets;
// `ReviewLevel` remains on the wire surface for stored-job compatibility. It
// does not reach CHAT serialization; `retain_decision_evidence` always strips
// the two abandoned review tiers and returns typed evidence.
pub use self::utr::{
    AlignableWords, AnchorDisorder, AnchorIndex, AnchorLookup, CaMarkerPolicy, GlobalUtr,
    GroupingContext, TwoPassConfig, TwoPassOverlapUtr, UtrFuzzyThreshold, UtrMatchMode,
    UtrOverlapDensityThreshold, UtrStrategy, UtteranceAnchors, WordAnchor, find_untimed_windows,
    select_strategy, utr_asr_cache_key, utr_asr_segment_cache_key,
};
pub use batchalign_transform::decisions::ReviewLevel;

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// A time interval in milliseconds.
///
/// NOT guaranteed `start <= end`: [`Self::new`] accepts any pair. Callers that
/// require a real extent must check.
///
/// The constructor cannot enforce it because post-processing holds spans whose
/// extent is not resolved yet, and those are legitimate. [`WordTiming`] is the
/// other half of that split: it is what a settled extent looks like, and it is
/// the only thing a word's bullet can be written from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSpan {
    /// Start time in milliseconds.
    pub start_ms: u64,
    /// End time in milliseconds.
    pub end_ms: u64,
}

impl TimeSpan {
    /// Create a new time span. Caller is responsible for ensuring start <= end.
    #[must_use]
    pub const fn new(start_ms: u64, end_ms: u64) -> Self {
        Self { start_ms, end_ms }
    }

    /// Duration in milliseconds.
    #[must_use]
    pub const fn duration_ms(&self) -> u64 {
        self.end_ms.saturating_sub(self.start_ms)
    }
}

/// The two independent limits on changes to a word's boundaries.
/// A compound can receive its first and last edges from different requests.
/// Only those actual contributors may supply the limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WordRequestBounds {
    Unbound,
    Start(coordinates::FileMs),
    End(RequestEndLimit),
    Both {
        start: coordinates::FileMs,
        end: RequestEndLimit,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestEndLimit {
    Nominal(coordinates::FileMs),
    Decoded(coordinates::DecodedTerminalEnd),
}

impl RequestEndLimit {
    const fn at(self) -> coordinates::FileMs {
        match self {
            Self::Nominal(at) => at,
            Self::Decoded(end) => end.at(),
        }
    }

    const fn clamp_bound(self) -> origin::ClampBound {
        match self {
            Self::Nominal(_) => origin::ClampBound::RequestEnd,
            Self::Decoded(_) => origin::ClampBound::DecodedPcmEnd,
        }
    }
}

impl WordRequestBounds {
    const fn from_limits(start: Option<coordinates::FileMs>, end: Option<RequestEndLimit>) -> Self {
        match (start, end) {
            (None, None) => Self::Unbound,
            (Some(start), None) => Self::Start(start),
            (None, Some(end)) => Self::End(end),
            (Some(start), Some(end)) => Self::Both { start, end },
        }
    }

    const fn start(self) -> Option<coordinates::FileMs> {
        match self {
            Self::Start(start) | Self::Both { start, .. } => Some(start),
            Self::End(_) | Self::Unbound => None,
        }
    }

    const fn end_limit(self) -> Option<RequestEndLimit> {
        match self {
            Self::End(end) | Self::Both { end, .. } => Some(end),
            Self::Start(_) | Self::Unbound => None,
        }
    }

    const fn decoded_end(self) -> Option<coordinates::DecodedTerminalEnd> {
        match self.end_limit() {
            Some(RequestEndLimit::Decoded(end)) => Some(end),
            Some(RequestEndLimit::Nominal(_)) | None => None,
        }
    }
}

/// A word's timing, guaranteed to cover a positive extent.
///
/// [`TimeSpan`] deliberately carries no invariant, because post-processing
/// works with spans whose extent is not settled yet. This is the type that
/// leaves that computation: a word occupies time, so `end > start` holds for
/// every value that reaches a `%wor` tier or the cache.
///
/// The invariant is enforced at CONSTRUCTION, which is the only way in;
/// `TimeSpan::new` accepts any pair and always did. Reads are unchanged: this
/// derefs to the span it wraps.
///
/// `postprocess_continuous::a_word_is_not_healed_backwards_into_an_earlier_neighbour`
/// is the executable account of why this type exists.
/// # Every timing says how it was made
///
/// The `origin` is not decoration and not a log line: it is the answer to "was
/// this measured, or did we compute it?", and it is the question a corpus
/// consumer most needs and could least ask. On one merged corpus roughly 37% of
/// timings were interpolated rather than measured, indistinguishable in the
/// output, so a reference comparison reported 37.2% agreement by time against
/// 76.4% by text: the gap was almost entirely our own arithmetic being scored as
/// observation.
///
/// It is carried on the value rather than beside it because anything beside it
/// is a second thing to keep true, and the two drift. There is deliberately no
/// constructor that omits it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "WordTimingWire", into = "WordTimingWire")]
pub struct WordTiming {
    span: TimeSpan,
    /// Producing limits. Derived cache rows keep the decoded end only; the
    /// nominal request is rebound after the cache identity has been admitted.
    request_bounds: WordRequestBounds,
    /// Optional score emitted by the alignment model for this word.
    ///
    /// This is deliberately not called a probability or accuracy confidence:
    /// `MMS_FA` supplies a CTC path score, which still needs empirical
    /// calibration against human boundary judgments.
    model_score: Option<ModelAlignmentScore>,
    /// How the word's START was produced.
    start_origin: Origin,
    /// How the word's END was produced.
    ///
    /// Separate from the start's because a word has TWO boundaries and they are
    /// routinely produced differently. On an onset-only engine the start is
    /// MEASURED (it is the token onset) and the end is inferred from the next
    /// word; carrying one origin for both reported such a word as wholly
    /// derived, understating what was actually observed by half. `WordSpan`
    /// already modelled both ends correctly and the lowering here threw one
    /// away.
    end_origin: Origin,
}

/// The stored form of a [`WordTiming`].
///
/// Exists so the extent invariant is checked on the way IN from the cache, not
/// only at construction. Adding the `origin` field replaced a
/// `#[serde(try_from = "TimeSpan")]` with a plain derive, which silently
/// dropped that check: a stored `{"span":{"start_ms":5,"end_ms":5}}` began
/// deserializing into a zero-width timing again, and the docstring below still
/// claimed it could not. A wire type keeps the two facts together, so the
/// invariant holds at every boundary the value crosses.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct WordTimingWire {
    span: TimeSpan,
    #[serde(default)]
    model_score: Option<ModelAlignmentScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoded_terminal_end_ms: Option<coordinates::DecodedTerminalEnd>,
    start_origin: Origin,
    end_origin: Origin,
}

impl From<WordTiming> for WordTimingWire {
    fn from(timing: WordTiming) -> Self {
        Self {
            span: timing.span,
            model_score: timing.model_score,
            decoded_terminal_end_ms: timing.request_bounds.decoded_end(),
            start_origin: timing.start_origin,
            end_origin: timing.end_origin,
        }
    }
}

#[derive(Debug, thiserror::Error)]
enum StoredWordTimingError {
    #[error(transparent)]
    Extent(#[from] DegenerateWordTiming),
    #[error("stored decoded terminal bound conflicts with word extent or provenance")]
    InvalidDecodedTerminalBound,
}

impl TryFrom<WordTimingWire> for WordTiming {
    type Error = StoredWordTimingError;

    fn try_from(wire: WordTimingWire) -> Result<Self, Self::Error> {
        use origin::DecodedClampEvidence;
        let decoded_end = match (
            wire.decoded_terminal_end_ms,
            wire.end_origin.decoded_pcm_end(),
        ) {
            (stored, DecodedClampEvidence::Absent) => stored,
            (None, DecodedClampEvidence::End(legacy)) => Some(legacy),
            (Some(stored), DecodedClampEvidence::End(legacy)) if stored == legacy => Some(stored),
            (_, DecodedClampEvidence::End(_) | DecodedClampEvidence::Invalid) => {
                return Err(StoredWordTimingError::InvalidDecodedTerminalBound);
            }
        };
        if decoded_end.is_some_and(|end| end.at().get() < wire.span.end_ms) {
            return Err(StoredWordTimingError::InvalidDecodedTerminalBound);
        }
        let mut timing = Self::new(
            wire.span.start_ms,
            wire.span.end_ms,
            wire.start_origin,
            wire.end_origin,
        )
        .ok_or(DegenerateWordTiming {
            start_ms: wire.span.start_ms,
            end_ms: wire.span.end_ms,
        })?;
        timing.request_bounds =
            WordRequestBounds::from_limits(None, decoded_end.map(RequestEndLimit::Decoded));
        Ok(timing.with_model_score_option(wire.model_score))
    }
}

impl WordTiming {
    /// A timing for a word that occupies `start_ms..end_ms`, produced as
    /// `origin` describes.
    ///
    /// `None` when the pair does not describe a positive extent. A caller that
    /// cannot build one has learned something real: the engine gave no usable
    /// timing for that word, and the honest result is no timing rather than a
    /// zero-length or backwards one.
    #[must_use]
    pub fn new(
        start_ms: u64,
        end_ms: u64,
        start_origin: Origin,
        end_origin: Origin,
    ) -> Option<Self> {
        (end_ms > start_ms).then_some(Self {
            span: TimeSpan::new(start_ms, end_ms),
            request_bounds: WordRequestBounds::Unbound,
            model_score: None,
            start_origin,
            end_origin,
        })
    }

    /// Bind admitted raw/derived request output before projection. A response
    /// outside its request is returned intact for a diagnostic, never silently
    /// cropped into a claimed model observation.
    pub(crate) fn bind_request(mut self, window: coordinates::FaWindow) -> Result<Self, Self> {
        if self.start_ms < window.audio_start().get() || self.end_ms > window.end().get() {
            return Err(self);
        }
        let end = match self.request_bounds.decoded_end() {
            None => RequestEndLimit::Nominal(window.end()),
            Some(end) if end.at() > window.audio_start() && end.at() < window.end() => {
                RequestEndLimit::Decoded(end)
            }
            Some(_) => {
                return Err(self);
            }
        };
        self.request_bounds = WordRequestBounds::Both {
            start: window.audio_start(),
            end,
        };
        Ok(self)
    }

    /// Attach the model's own alignment score to this otherwise valid timing.
    #[must_use]
    pub const fn with_model_score(mut self, score: ModelAlignmentScore) -> Self {
        self.model_score = Some(score);
        self
    }

    const fn with_model_score_option(mut self, score: Option<ModelAlignmentScore>) -> Self {
        self.model_score = score;
        self
    }

    /// The aligner's score for this word, when its response shape supplies one.
    #[must_use]
    pub const fn model_score(&self) -> Option<ModelAlignmentScore> {
        self.model_score
    }

    /// How the word's start was produced.
    #[must_use]
    pub const fn start_origin(&self) -> &Origin {
        &self.start_origin
    }

    /// How the word's end was produced.
    #[must_use]
    pub const fn end_origin(&self) -> &Origin {
        &self.end_origin
    }
}

/// A finite model-emitted forced-alignment score in the closed interval 0..=1.
///
/// Stored as millionths so timings retain `Eq` and cache comparisons remain
/// deterministic. The quantization is far finer than the model evidence can
/// justify; it is storage discipline, not an accuracy claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct ModelAlignmentScore(u32);

impl ModelAlignmentScore {
    const SCALE: f64 = 1_000_000.0;

    /// Construct from a model score, rejecting non-finite or out-of-range data.
    pub fn try_from_f64(score: f64) -> Result<Self, InvalidModelAlignmentScore> {
        if !score.is_finite() || !(0.0..=1.0).contains(&score) {
            return Err(InvalidModelAlignmentScore { score });
        }
        Ok(Self((score * Self::SCALE).round() as u32))
    }

    /// Stable integer representation used by evidence artifacts.
    #[must_use]
    pub const fn millionths(self) -> u32 {
        self.0
    }

    /// Floating representation for summaries and thresholds.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        f64::from(self.0) / Self::SCALE
    }

    pub(crate) fn from_weighted_millionths(
        weighted_millionths: u128,
        duration_ms: u128,
    ) -> Option<Self> {
        if duration_ms == 0 {
            return None;
        }
        let rounded = (weighted_millionths + duration_ms / 2) / duration_ms;
        let millionths = u32::try_from(rounded).ok()?;
        (millionths <= 1_000_000).then_some(Self(millionths))
    }
}

impl TryFrom<u32> for ModelAlignmentScore {
    type Error = InvalidStoredModelAlignmentScore;

    fn try_from(millionths: u32) -> Result<Self, Self::Error> {
        (millionths <= 1_000_000)
            .then_some(Self(millionths))
            .ok_or(InvalidStoredModelAlignmentScore { millionths })
    }
}

impl From<ModelAlignmentScore> for u32 {
    fn from(score: ModelAlignmentScore) -> Self {
        score.millionths()
    }
}

/// A worker supplied a value that cannot be an alignment score.
#[derive(Debug, thiserror::Error)]
#[error("model alignment score must be finite and between 0 and 1, got {score}")]
pub struct InvalidModelAlignmentScore {
    score: f64,
}

/// Persisted millionths that fall outside the model score's closed interval.
#[derive(Debug, thiserror::Error)]
#[error("stored model alignment score must be at most 1000000 millionths, got {millionths}")]
pub struct InvalidStoredModelAlignmentScore {
    millionths: u32,
}

#[cfg(test)]
mod model_alignment_score_tests {
    use super::ModelAlignmentScore;

    #[test]
    fn persisted_score_rejects_values_above_the_closed_interval() {
        let error = serde_json::from_str::<ModelAlignmentScore>("1000001")
            .expect_err("cached data must not bypass the score invariant");

        assert!(error.to_string().contains("at most 1000000"));
    }

    #[test]
    fn persisted_score_round_trips_at_both_interval_edges() {
        for millionths in [0, 1_000_000] {
            let score = ModelAlignmentScore::try_from(millionths).expect("valid edge");
            let json = serde_json::to_string(&score).expect("serialize score");
            assert_eq!(
                serde_json::from_str::<ModelAlignmentScore>(&json).expect("deserialize score"),
                score
            );
        }
    }
}

#[cfg(test)]
impl WordTiming {
    /// A timing for a test fixture.
    ///
    /// Stands for a span the transcript already carried, which is what almost
    /// every fixture here means: the test is exercising a LATER pass and needs
    /// some prior timing to feed it. Tests that care about provenance call
    /// [`WordTiming::new`] with the origin they mean, and a few do.
    ///
    /// Test-only on purpose. Production code cannot reach it, so no real timing
    /// can acquire a provenance nobody chose; that is the difference between a
    /// convenience and a hole in the proof.
    pub(crate) fn fixture(start_ms: u64, end_ms: u64) -> Option<Self> {
        Self::new(
            start_ms,
            end_ms,
            Origin::TranscriptBullet,
            Origin::TranscriptBullet,
        )
    }
}

impl std::ops::Deref for WordTiming {
    type Target = TimeSpan;

    fn deref(&self) -> &Self::Target {
        &self.span
    }
}

impl From<WordTiming> for TimeSpan {
    fn from(timing: WordTiming) -> Self {
        timing.span
    }
}

/// Rejects a stored span that does not describe a positive extent.
///
/// This is what makes the FA cache self-cleaning: an entry holding
/// zero-duration timings fails to deserialize (via `WordTimingWire`), the read
/// path treats that as a miss, and the group is recomputed. The same mechanism
/// retires entries written before timings carried an origin, which is why
/// adding that field needed no migration: an old entry lacks `origin`, fails to
/// deserialize, and simply misses.
#[derive(Debug, thiserror::Error)]
#[error("a word timing must cover a positive extent, got {start_ms}..{end_ms}")]
pub struct DegenerateWordTiming {
    /// Start of the rejected span.
    pub start_ms: u64,
    /// End of the rejected span.
    pub end_ms: u64,
}

/// The model tokens of one eligible CHAT word. A compound filler contributes
/// each nonempty part. Other words contribute their cleaned text as one token.
///
/// Both extraction and injection must agree on the split count, extraction
/// sends N parts to FA, injection consumes N timings from the cursor. This
/// shared helper is the single source of truth for the splitting rule.
pub(crate) fn model_word_parts(word: &Word) -> impl Iterator<Item = &str> {
    let text = word.cleaned_text();
    let compound = word.category() == Some(&WordCategory::Filler) && text.contains('_');
    let unsplit = (!compound).then_some(text);
    let split = compound.then(|| text.split('_').filter(|part| !part.is_empty()));
    unsplit.into_iter().chain(split.into_iter().flatten())
}

/// A word extracted for forced alignment, with its position in the AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaWord {
    /// Index of the utterance in the file (among utterances only).
    pub utterance_index: UtteranceIdx,
    /// Index among alignable words within the utterance.
    pub utterance_word_index: WordIdx,
    /// Cleaned text for the FA model.
    pub text: String,
}

impl FaWord {
    /// Stable word identifier for callback protocols.
    #[must_use]
    pub fn stable_id(&self) -> String {
        format!("u{}:w{}", self.utterance_index, self.utterance_word_index)
    }
}

/// Duration given to a word whose end nothing could measure or derive.
///
/// The last word of a group has no successor onset, and an utterance may have
/// no bullet to borrow an end from. It is a stand-in for an unmeasured
/// quantity, which is why it is named once here rather than written as a bare
/// number at each of the places that need it.
pub const LAST_WORD_FALLBACK_MS: u64 = 500;

/// Whether FA post-processing heals small gaps between consecutive words.
///
/// This used to be `FaTimingMode`, a name that covered two unrelated
/// decisions: how the token-level parser derived a word's END, and whether
/// the gap-healing pass ran. One flag drove both, so asking for one asked for
/// the other. That is how `--fa-engine whisper` without `--pauses` came to
/// request word ends set to their own starts, which is the shape of a `%wor`
/// tier full of 0-duration words.
///
/// The parser no longer has a choice to make: an onset-only engine reports no
/// end, so the next word's onset is the only end available, and it always uses
/// it. What remains is genuinely a policy, and this type names it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WordGapHealing {
    /// Extend a word to the next word's start when the gap between them is
    /// small and plausible, so words read as contiguous speech.
    ///
    /// See `postprocess::ProjectedUtterance::finish` for the plausibility
    /// caps; the healing is bounded, not unconditional.
    #[serde(alias = "Heal")]
    Heal,
    /// Leave each word ending where the engine said it ended, so silence
    /// between words survives into `%wor`.
    #[default]
    #[serde(alias = "PreserveMeasured")]
    PreserveMeasured,
}

/// Whisper input shaping, independent of downstream word-end projection.
///
/// The legacy `--pauses` request selects character-spaced text. Preserving
/// measured ends by default must not select that different model input, and
/// changing gap healing must not change the raw evidence cache identity.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum WhisperTextMode {
    /// The established default: words joined by spaces.
    #[default]
    SpaceJoined,
    /// Legacy pause-aware text: characters separated by spaces.
    CharSpaced,
}

/// How an alignment projection treats main-tier boundaries from a prior `%wor` run.
///
/// This policy changes only the projection of admitted raw evidence into CHAT;
/// it does not participate in the raw FA cache key and cannot authorize model
/// inference.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum ExistingWorBoundaryPolicy {
    /// Keep compatibility with established rerun behavior by clamping fresh
    /// word timings to the previous authoritative utterance bullet.
    #[default]
    Preserve,
    /// Treat the prior `%wor` and main bullet as revisable projections: retain
    /// admitted word extents, then rebuild the main bullet from their hull.
    RebuildFromEvidence,
}

/// Whether a projection may change a main-tier utterance bullet the input
/// already carried.
///
/// Primary grouping and raw cache identity are independent of this policy.
/// `KeepGiven` and `KeepExact` also authorize one terminal exact-source retry
/// for missing positive word timings inside an original supplied window.
/// Accepted primary timings cannot be overwritten. The additional request has
/// its own actual window/text key; cache-only runs never infer.
///
/// The default reproduces the established behavior exactly. `KeepGiven` exists
/// for transcripts whose utterance bullets are themselves the authority (hand
/// checked, or adjudicated while merging two transcripts), where letting word
/// evidence widen a bullet, and then letting the overlap and monotonicity
/// phases cut or strip the widened bullet, destroys the one boundary a person
/// already decided.
///
/// Under `KeepGiven`, a main bullet present on the input is read-only for the
/// whole projection. Word timings are clamped into it: a word straddling an
/// edge is cut to the edge, and a word wholly outside it (or left with no
/// extent) loses its timing and appears untimed in `%wor`. An utterance the
/// input left unbulleted still derives its bullet from its words, exactly as
/// under `DeriveFromWords`. A phase that could only restore validity by
/// changing a kept bullet leaves it alone and records the conflict as
/// [`batchalign_transform::decisions::MonotonicityStrategy::KeptBulletLeftUnresolved`].
/// The mechanism is in `main_bullets.rs`.
///
/// The CLI and wire names are the short words `derive` and `keep`; the variant
/// names say what each one means. The variant doc comments below are also the
/// `--help` text for each value, so they are written for a user.
///
/// No `Default` derive: the default is [`DEFAULT_MAIN_BULLET_POLICY`], read by
/// the CLI, the stored-job deserializer and `AlignBoundaryOptions`, the same
/// one-owner pattern as [`DEFAULT_END_OVERLAP_POLICY`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum MainBulletPolicy {
    /// Recompute each utterance bullet from its aligned words; an existing
    /// bullet may be widened, cut or stripped (the established behavior).
    #[serde(rename = "derive")]
    #[value(name = "derive")]
    DeriveFromWords,
    /// Leave every utterance bullet on the input exactly as given and fit the
    /// word timings inside it; missing words may receive one exact-window
    /// retry. Accepted timings remain unchanged; unresolved words stay untimed.
    #[serde(rename = "keep")]
    #[value(name = "keep")]
    KeepGiven,
    /// As `keep`, and an utterance the input left WITHOUT a bullet stays
    /// without one: its words are aligned with the rest (they are spoken
    /// somewhere) but their timings are removed, so no bullet is derived.
    /// For a reviewed transcript whose untimed lines are a deliberate
    /// status, not a gap to fill.
    #[serde(rename = "exact")]
    #[value(name = "exact")]
    KeepExact,
}

/// The one owner of [`MainBulletPolicy`]'s default: the established
/// behavior, so a job that never mentions the option runs as it always did.
pub const DEFAULT_MAIN_BULLET_POLICY: MainBulletPolicy = MainBulletPolicy::DeriveFromWords;

/// `serde(default = "...")` needs a function; this reads the one constant.
#[must_use]
pub const fn default_main_bullet_policy_serde() -> MainBulletPolicy {
    DEFAULT_MAIN_BULLET_POLICY
}

/// `--main-bullets exact` on a job that also asks for utterance timing
/// recovery: `exact` keeps an utterance the input left without a bullet
/// without one, and recovery exists to give it one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "--main-bullets exact keeps every utterance the input left without a bullet \
     without one, and utterance timing recovery (UTR) exists to give it one; \
     run align with --no-utr"
)]
pub struct ExactRefusesUtr;

impl MainBulletPolicy {
    /// The utterance-timing-recovery engine this policy admits, consuming the
    /// requested one: `exact` admits none, so the pre-pass (which runs after
    /// the bind and would write bullets onto kept absences, distorting FA
    /// grouping before `impose` could remove them) is unreachable under it.
    pub fn admit_utr<E>(self, requested: Option<E>) -> Result<Option<E>, ExactRefusesUtr> {
        match (self, requested) {
            (Self::KeepExact, Some(_)) => Err(ExactRefusesUtr),
            (Self::KeepExact, None) => Ok(None),
            (Self::DeriveFromWords | Self::KeepGiven, requested) => Ok(requested),
        }
    }

    /// The provenance-stamp and wire spelling (`derive`, `keep` or `exact`).
    #[must_use]
    pub const fn stamp_name(self) -> &'static str {
        match self {
            Self::DeriveFromWords => "derive",
            Self::KeepGiven => "keep",
            Self::KeepExact => "exact",
        }
    }
}

/// How monotonicity projection treats an earlier utterance end that crosses
/// the following utterance's start.
///
/// This is downstream projection policy. It never changes the raw FA evidence
/// or its cache key. Cross-speaker overlap can be ordinary conversation, while
/// same-speaker overlap still indicates incompatible segmentation or timing.
///
/// # Why there is no "flag the overlap instead of cutting it" policy
///
/// Assessed 2026-09-02 and recorded here so it is not re-derived: when
/// `EndOverlapResolution::InterleavedWords` cuts a measured word, the natural
/// alternative is to keep the timing and mark the overlap in the transcript.
/// No typed CHAT construct expresses that, for two independent reasons.
///
/// First, the discarded timings live on `%wor`, and a `%wor` tier is a flat
/// list of words and tag-marker separators: it carries no annotations,
/// groups or events at all, so the slot whose timing is dropped has nowhere
/// to say why. Second, CHAT's overlap annotations (`[<]` and `[>]`, typed in
/// the model as scoped content annotations on a main-tier word) assert
/// simultaneous speech by two DIFFERENT speakers. Under the default policy
/// this resolution only ever fires on a pair sharing one speaker code, and a
/// speaker overlapping themself is exactly what the validator's
/// speaker-self-overlap rule exists to reject. Writing the marker there would
/// state something the recording does not support.
///
/// So the cut stays, and the information it removes is preserved where it can
/// be: every discarded extent is recorded in the run's evidence artifact (see
/// the `dropped_word_timings` section of the FA timeline trace), rather than
/// surviving only as a count. An untimed `%wor` slot honestly says "we do not
/// know when this was said", which is true when segmentation and alignment
/// disagree, and is better than a timing asserting an answer we know is wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum EndOverlapPolicy {
    /// Clamp every adjacent overlap regardless of speaker. Legacy
    /// compatibility behavior; NOT the default (see
    /// [`DEFAULT_END_OVERLAP_POLICY`]) because it also clamps ordinary
    /// conversational overlap between two different speakers.
    ClampAllAdjacent,
    /// Preserve cross-speaker overlap, while retaining the existing clamp for
    /// adjacent utterances carrying the same speaker code.
    PreserveCrossSpeaker,
}

/// The one owner of `EndOverlapPolicy`'s default (2026-09-01 review, item 8).
///
/// `EndOverlapPolicy` deliberately does NOT derive `Default`: a `Default` on
/// this enum is exactly the affordance AGENTS.md's practice 14 warns about,
/// and it was two independent, silently-agreeing-by-luck literals before this
/// constant existed (the CLI's `default_value_t` reading the derive, and
/// `AlignBoundaryOptions`'s own derived `Default` reading it too), so a plain
/// `batchalign3 align` clamped every adjacent SAME- or CROSS-speaker overlap.
/// Cross-speaker overlap is ordinary conversation (see the LIS-removal
/// comment on `fa/repair.rs`'s `find_boundary_averages`), so the default
/// leaves it alone. Every construction site that needs "the default", not an
/// explicit deliberate choice, reads this constant; `rg
/// 'EndOverlapPolicy::PreserveCrossSpeaker\b'` should show only this
/// definition and this crate's own compatibility-shim call sites (which name
/// `ClampAllAdjacent` explicitly, on purpose, for old behavior).
pub const DEFAULT_END_OVERLAP_POLICY: EndOverlapPolicy = EndOverlapPolicy::PreserveCrossSpeaker;

/// `serde(default = "...")` needs a function, not a const path; this is that
/// function, reading the one constant so a deserialized job that omits the
/// field gets the same default every other caller does.
#[must_use]
pub const fn default_end_overlap_policy_serde() -> EndOverlapPolicy {
    DEFAULT_END_OVERLAP_POLICY
}

impl EndOverlapPolicy {
    fn should_clamp(self, earlier_speaker: &str, next_speaker: &str) -> bool {
        match self {
            Self::ClampAllAdjacent => true,
            Self::PreserveCrossSpeaker => earlier_speaker == next_speaker,
        }
    }
}

/// What post-processing may do to a word's end time.
///
/// Two independent facts that must describe the SAME run: whether the user
/// asked for gaps to be healed, and whether this engine measured word ends or
/// had them derived from the next onset. They were separate arguments until
/// 2026-08-14, which type-checked happily with one engine's healing policy and
/// another engine's resolution.
///
/// Constructed where both facts are already in hand, so a consumer cannot pair
/// them wrongly: [`crate::types::params::FaParams::word_end_policy`] derives
/// the resolution from the engine it already holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordEndPolicy {
    gap_healing: WordGapHealing,
    resolution: crate::types::engines::FaTimingResolution,
}

/// Complete policy for projecting one run's raw FA evidence into CHAT.
///
/// Keeping these decisions in one value prevents the full and incremental
/// paths from applying different interpretations to the same evidence. This
/// type deliberately contains no cache or inference policy: projection is a
/// downstream transformation and must never change the raw-evidence key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaProjectionPolicy {
    word_ends: WordEndPolicy,
    existing_wor_boundaries: ExistingWorBoundaryPolicy,
    end_overlaps: EndOverlapPolicy,
}

impl FaProjectionPolicy {
    /// Construct a complete projection policy.
    ///
    /// The main-bullet choice is not a field here: it is bound to the input's
    /// own bullets at the parse ([`MainBulletAuthority::bind`]) and joins this
    /// policy in [`FaProjection`], so nothing can carry the choice without the
    /// bullets it refers to.
    #[must_use]
    pub const fn new(
        word_ends: WordEndPolicy,
        existing_wor_boundaries: ExistingWorBoundaryPolicy,
        end_overlaps: EndOverlapPolicy,
    ) -> Self {
        Self {
            word_ends,
            existing_wor_boundaries,
            end_overlaps,
        }
    }

    /// Word-end and gap-healing policy for this projection.
    #[must_use]
    pub const fn word_ends(self) -> WordEndPolicy {
        self.word_ends
    }

    /// Treatment of boundaries inherited from an earlier `%wor` projection.
    #[must_use]
    pub const fn existing_wor_boundaries(self) -> ExistingWorBoundaryPolicy {
        self.existing_wor_boundaries
    }

    /// Treatment of one utterance ending after the next begins.
    #[must_use]
    pub const fn end_overlaps(self) -> EndOverlapPolicy {
        self.end_overlaps
    }
}

impl WordEndPolicy {
    /// Derive the policy for an engine, given what the user asked for.
    #[must_use]
    pub const fn for_engine(
        engine: crate::types::engines::FaEngineName,
        gap_healing: WordGapHealing,
    ) -> Self {
        Self {
            gap_healing,
            resolution: engine.timing_resolution(),
        }
    }

    /// A word-interval engine: ends came from the model.
    #[cfg(test)]
    #[must_use]
    pub const fn measured(gap_healing: WordGapHealing) -> Self {
        Self {
            gap_healing,
            resolution: crate::types::engines::FaTimingResolution::WordIntervals,
        }
    }

    /// An onset-only engine: ends were derived from the next onset.
    #[cfg(test)]
    #[must_use]
    pub const fn onset_only(gap_healing: WordGapHealing) -> Self {
        Self {
            gap_healing,
            resolution: crate::types::engines::FaTimingResolution::TokenOnsets,
        }
    }

    /// Whether small gaps between words may be closed.
    #[must_use]
    pub fn heals(self) -> bool {
        self.gap_healing == WordGapHealing::Heal
    }

    /// Whether this engine's word ends were derived rather than measured.
    ///
    /// A derived end may be replaced by a better one, such as the utterance
    /// bullet; a measured end is the model's own answer and is left alone.
    #[must_use]
    pub fn ends_are_derived(self) -> bool {
        self.resolution == crate::types::engines::FaTimingResolution::TokenOnsets
    }
}

/// Words that lost their timing during post-processing, by cause.
///
/// Two counts rather than one total, because a reviewer reads the reason. The
/// caller used to receive a bare `usize` and stamp
/// `reason=clamped_to_utterance_boundary` on every one, which became false as
/// soon as a second cause existed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DroppedWordTimings {
    /// Clamping to an authoritative utterance bullet left no extent.
    pub clamped_to_utterance_boundary: usize,
    /// The span reaching the write-back did not describe an extent.
    pub without_extent: usize,
}

impl DroppedWordTimings {
    /// Whether any word lost its timing.
    #[must_use]
    pub const fn any(self) -> bool {
        self.total() > 0
    }

    /// How many words lost their timing, for any reason.
    #[must_use]
    pub const fn total(self) -> usize {
        self.clamped_to_utterance_boundary + self.without_extent
    }

    /// A decision-record reason naming only the causes that actually fired.
    #[must_use]
    pub fn reason(self) -> String {
        let mut causes = Vec::new();
        if self.clamped_to_utterance_boundary > 0 {
            causes.push(format!(
                "clamped_to_utterance_boundary={}",
                self.clamped_to_utterance_boundary
            ));
        }
        if self.without_extent > 0 {
            causes.push(format!("no_extent={}", self.without_extent));
        }
        format!("count={} {}", self.total(), causes.join(" "))
    }
}

/// One FA request (a group, or one piece of an anchored group), as the Rust
/// request builder consumes it on its way to a Python worker.
///
/// Not a wire type, and deliberately neither `Serialize` nor `Deserialize`:
/// the worker receives the prepared text payload and audio artifact this is
/// turned into, never this value. Its only serialization was one snapshot test.
/// Adding serde to it would need a serde [`FaWindow`], and a deserialized
/// window would be a label rather than a proof that the audio exists.
///
/// The audio window is an [`FaWindow`] and not a pair of millisecond integers.
/// The integers erased the proof that the window lies inside the recording, so
/// the audio extractor rebuilt a window from them and, on a damaged decode,
/// re-measured the whole media file to learn what the window's own type already
/// said.
#[derive(Debug, Clone)]
pub struct FaInferItem {
    /// Words to align (cleaned text).
    pub words: Vec<String>,
    /// Stable word IDs aligned 1:1 with `words`.
    pub word_ids: Vec<String>,
    /// Utterance indices aligned 1:1 with `words`.
    pub word_utterance_indices: Vec<usize>,
    /// Word indices inside each utterance aligned 1:1 with `words`.
    pub word_utterance_word_indices: Vec<usize>,
    /// Path to the audio file.
    pub audio_path: String,
    /// The audio window, proven to lie inside the recording at `audio_path`.
    pub window: FaWindow,
    /// Whisper input shaping. No output projection policy reaches inference.
    pub whisper_text: WhisperTextMode,
}

/// Whether the transcriber marked `utterance` as overlapping the utterance
/// before it: its main tier begins with the `+<` ("lazy overlap precedes")
/// linker. The one reading of that marker in this crate (the model exposes
/// it only as an entry in the tier's linker list); utterance timing recovery
/// and Pass 1's start-regression resolution both decide by it.
pub(crate) fn overlaps_previous_utterance(utterance: &Utterance) -> bool {
    utterance
        .main
        .content
        .linkers
        .iter()
        .any(|linker| linker.kind == talkbank_model::model::LinkerKind::LazyOverlapPrecedes)
}

// ---------------------------------------------------------------------------
// %wor tier management
// ---------------------------------------------------------------------------

/// Remove existing %wor tier from an utterance (if any).
pub fn remove_wor_tier(utterance: &mut Utterance) {
    utterance
        .edit_tiers()
        .dependent_tiers
        .retain(|t| !matches!(t.tier, DependentTier::Wor(_)));
}

/// Add a `%wor` tier generated from the inline bullets on words.
///
/// If the utterance already has a `%wor` tier, it is replaced **in place**,
/// preserving its position among other dependent tiers. If it has none,
/// the new tier is appended. Previously this called
/// [`remove_wor_tier`] followed by `push`, which destroyed the original
/// position and produced noisy git diffs on every file whose `%wor`
/// originally sat before `%mor` / `%gra` or in some other non-default
/// slot. The position-preserving replace fixes that entire class of
/// diff noise.
///
/// Test-only projection helper. Production refresh reports the affected
/// utterances to `WorPlan`, which writes timed tiers after ordering resolves.
#[cfg(test)]
pub(crate) fn add_wor_tier(utterance: &mut Utterance) {
    let wor_tier = utterance.main.generate_wor_tier();
    batchalign_transform::inject::replace_or_add_tier(
        &mut utterance.edit_tiers().dependent_tiers,
        DependentTier::Wor(wor_tier),
    );
}

/// Count Wor-alignable words in the main tier: the FA units extraction
/// sends, so the injection cursor stays in step with them.
pub(crate) fn count_alignable_main_words(utterance: &Utterance) -> usize {
    let mut count = 0usize;
    extraction::walk_wor_units(&utterance.main.content.content, &mut |_| count += 1);
    count
}

/// Detect positive working main-tier timing without materializing slots.
pub(crate) fn has_existing_fa_word_timing(utterance: &Utterance) -> bool {
    let mut has_timing = false;
    extraction::walk_wor_units(&utterance.main.content.content, &mut |word| {
        has_timing =
            has_timing || get_word_timing(word).is_some_and(|span| span.start_ms < span.end_ms);
    });
    has_timing
}

// ---------------------------------------------------------------------------
// Helpers shared across submodules
// ---------------------------------------------------------------------------

/// Every utterance with its LINE index and its utterance ordinal, in file order.
///
/// The one walk that pairs the two index spaces, so a caller never counts
/// utterances by hand beside an `enumerate()` over lines.
pub(super) fn utterances_indexed(
    chat_file: &ChatFile,
) -> impl Iterator<Item = (usize, UtteranceIdx, &Utterance)> {
    chat_file
        .lines()
        .iter()
        .enumerate()
        .filter_map(|(line_idx, line)| match line {
            Line::Utterance(utterance) => Some((line_idx, &**utterance)),
            _ => None,
        })
        .enumerate()
        .map(|(ordinal, (line_idx, utterance))| (line_idx, UtteranceIdx::new(ordinal), utterance))
}

/// [`utterances_indexed`], mutably.
pub(super) fn utterances_indexed_mut(
    chat_file: &mut ChatFile,
) -> impl Iterator<Item = (usize, UtteranceIdx, &mut Utterance)> {
    chat_file
        .lines_mut()
        .as_mut_slice()
        .iter_mut()
        .enumerate()
        .filter_map(|(line_idx, line)| match line {
            Line::Utterance(utterance) => Some((line_idx, &mut **utterance)),
            _ => None,
        })
        .enumerate()
        .map(|(ordinal, (line_idx, utterance))| (line_idx, UtteranceIdx::new(ordinal), utterance))
}

/// Get the inline timing from a word, if present.
pub(super) fn get_word_timing(word: &Word) -> Option<TimeSpan> {
    word.inline_bullet
        .as_ref()
        .map(|b| TimeSpan::new(b.timing.start_ms, b.timing.end_ms))
}

// ---------------------------------------------------------------------------
// AudioIdentity
// ---------------------------------------------------------------------------

/// Content identity for an audio file used in FA cache keys.
///
/// # Invariant
///
/// Format: `"{resolved_path}|{mtime_secs}|{file_size}"`. Fast identity
/// based on filesystem metadata (no file content hashing). Created by
/// [`AudioIdentity::from_metadata`] in the server runner.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AudioIdentity(String);

impl AudioIdentity {
    /// Build an identity from resolved path + filesystem metadata.
    #[must_use]
    pub fn from_metadata(path: &str, mtime_secs: u64, size: u64) -> Self {
        Self(format!("{path}|{mtime_secs}|{size}"))
    }

    /// Access the raw identity string (for display/logging).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for AudioIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Why a recording's metadata identity could not be read.
#[derive(Debug, thiserror::Error)]
pub enum AudioIdentityError {
    /// The path could not be resolved, or its metadata or modification time
    /// could not be read.
    #[error("could not read the metadata of {path}: {source}")]
    Unreadable {
        /// The path as given.
        path: String,
        /// The filesystem's account.
        source: std::io::Error,
    },
    /// The modification time is earlier than 1970.
    #[error("the modification time of {0} is before 1970")]
    BeforeEpoch(String),
    /// The resolved path is not UTF-8, so it cannot be part of a key.
    #[error("the resolved path of {0} is not UTF-8")]
    NonUtf8Path(String),
}

impl AudioIdentity {
    /// Read a recording's identity: its resolved path (so a symlink or
    /// another spelling of the path shares one identity), modification time
    /// and size.
    ///
    /// # Errors
    ///
    /// Any of the three cannot be read.
    pub async fn read(path: &std::path::Path) -> Result<Self, AudioIdentityError> {
        let shown = || path.display().to_string();
        let unreadable = |source| AudioIdentityError::Unreadable {
            path: shown(),
            source,
        };
        let resolved = tokio::fs::canonicalize(path).await.map_err(unreadable)?;
        let metadata = tokio::fs::metadata(&resolved).await.map_err(unreadable)?;
        let mtime = metadata
            .modified()
            .map_err(unreadable)?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| AudioIdentityError::BeforeEpoch(shown()))?
            .as_secs();
        let resolved = resolved
            .to_str()
            .ok_or_else(|| AudioIdentityError::NonUtf8Path(shown()))?;
        Ok(Self::from_metadata(resolved, mtime, metadata.len()))
    }
}

/// What the runner could establish about a prepared recording, decided once
/// when its media is resolved.
///
/// Rows in the FA and UTR caches are keyed by [`AudioIdentity`], whose
/// modification time and size are what tell one version of a file from the
/// next. When that metadata cannot be read, a key built from the path alone
/// would match every earlier version of the file and replay its results, so
/// such a recording is still aligned but reads and writes no cache row.
///
/// The state is private and [`Self::read`] is the only constructor outside
/// tests, so a stable identity exists only for a recording whose metadata
/// was actually read; the cache handle ([`crate::fa::RecordingCache`]) opens
/// only for one.
#[derive(Debug, Clone)]
pub struct RecordingIdentity(IdentityState);

#[derive(Debug, Clone)]
enum IdentityState {
    Stable(AudioIdentity),
    Unidentified {
        /// Unique to this reading, so it keys only requests within this run
        /// and can match no stored row even if one were written.
        run_local: AudioIdentity,
        why: std::sync::Arc<AudioIdentityError>,
    },
}

/// A borrowed view of a [`RecordingIdentity`]'s state. It cannot be turned
/// back into an identity, so matching on it grants nothing.
#[derive(Debug, Clone, Copy)]
pub enum RecordingIdentityView<'a> {
    /// Resolved path, modification time and size were read.
    Stable(&'a AudioIdentity),
    /// The metadata could not be read, for this reason.
    Unidentified(&'a AudioIdentityError),
}

impl RecordingIdentity {
    /// Read the identity of the recording at `path`, or record why it has
    /// none.
    pub async fn read(path: &std::path::Path) -> Self {
        Self(match AudioIdentity::read(path).await {
            Ok(identity) => IdentityState::Stable(identity),
            Err(why) => IdentityState::Unidentified {
                run_local: AudioIdentity(format!(
                    "{}|unidentified|{}",
                    path.display(),
                    uuid::Uuid::new_v4()
                )),
                why: std::sync::Arc::new(why),
            },
        })
    }

    /// A stable identity for a test that needs the cache opened.
    #[cfg(test)]
    pub(crate) fn stable_for_tests() -> Self {
        Self(IdentityState::Stable(AudioIdentity::from_metadata(
            "test.wav", 1, 2,
        )))
    }

    /// Which state this identity is in.
    #[must_use]
    pub fn view(&self) -> RecordingIdentityView<'_> {
        match &self.0 {
            IdentityState::Stable(identity) => RecordingIdentityView::Stable(identity),
            IdentityState::Unidentified { why, .. } => RecordingIdentityView::Unidentified(why),
        }
    }

    /// The identity this run's request keys are built from: the stable
    /// identity, or the run-local one of an unidentified recording.
    #[must_use]
    pub const fn keying(&self) -> &AudioIdentity {
        match &self.0 {
            IdentityState::Stable(identity) => identity,
            IdentityState::Unidentified { run_local, .. } => run_local,
        }
    }
}

// ---------------------------------------------------------------------------
// Cache key computation
// ---------------------------------------------------------------------------

/// The language an FA cache key must carry: decided once from the engine's
/// declared [`LanguageSupport`](crate::types::engines::LanguageSupport) and
/// built only by [`Self::for_engine`], so no caller can key a
/// language-dependent engine without its language. An `Any` engine "never
/// sees the `@Languages:` header", so its key carries none and its entries
/// stay reachable; an `Only` engine (Qwen3) is "handed ONE language label for
/// a whole group", so its timings depend on it and its key includes it.
/// Qwen3 keys used to omit it, so timings measured under one language could
/// be replayed under another (2026-11-12 review).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaKeyLanguage(KeyScope);

#[derive(Debug, Clone, PartialEq, Eq)]
enum KeyScope {
    Independent,
    Scoped(String),
}

impl FaKeyLanguage {
    /// The key language for `engine` aligning in `language`.
    #[must_use]
    pub fn for_engine(
        engine: crate::types::engines::FaEngineName,
        language: &crate::api::LanguageCode3,
    ) -> Self {
        use crate::types::engines::LanguageSupport;
        Self(match engine.language_support() {
            LanguageSupport::Any => KeyScope::Independent,
            LanguageSupport::Only(_) => KeyScope::Scoped(language.as_ref().to_owned()),
        })
    }
}

/// Compute cache key for an FA result.
///
/// Key = `BLAKE3("{audio_identity}|{start}|{end}|{text}|{text_mode}|{engine}{schema}[|lang={code}]")`,
/// the language only for an engine whose timings depend on it.
#[must_use]
pub fn cache_key(
    words: &[String],
    audio_identity: &AudioIdentity,
    start_ms: u64,
    end_ms: u64,
    whisper_text: WhisperTextMode,
    engine: crate::types::engines::FaEngineName,
    language: &FaKeyLanguage,
) -> crate::chat_ops::CacheKey {
    let text = words.join(" ");
    // What is CACHED is the parsed `Vec<Option<WordTiming>>`, not the raw
    // worker response, so this key must cover everything those timings depend
    // on and nothing they do not. Gap healing is applied later, in
    // post-processing, and never reaches the stored value.
    //
    // The two resolutions therefore differ, and collapsing them is what makes
    // the difference expensive:
    //
    // - WORD-INTERVAL engines take their start and end from the model. The
    //   stored timings do not depend on the healing policy at all, and
    //   the healing policy cannot change what the model returns, so one
    //   constant is correct. Keep the literal historically hashed for these
    //   engines so compatible entries stay reachable without recomputing
    //   byte-identical model observations.
    //
    // - TOKEN-ONSET engines get their ends derived by the parser, and that
    //   derivation changed on 2026-08-14: entries written before it hold ends
    //   equal to their own starts, which is no duration at all. New strings
    //   retire exactly those. Preserve the historical literals, now selected
    //   by text shaping itself rather than a downstream healing policy.
    let text_mode_key = match engine.timing_resolution() {
        FaTimingResolution::WordIntervals => "no_pauses",
        FaTimingResolution::TokenOnsets => match whisper_text {
            WhisperTextMode::SpaceJoined => "heal_gaps",
            WhisperTextMode::CharSpaced => "preserve_measured",
        },
    };
    // The ENGINE, so two models that share a parse strategy cannot share
    // cache entries for the same audio and words.
    let engine_str = {
        use crate::types::engines::EngineBackend;
        engine.wire_name()
    };
    // Word-interval responses now preserve the model's own per-word score.
    // Older cache entries deserialize (the field is optional for wire
    // compatibility) but cannot supply that evidence, so they must not satisfy
    // a new interval request. Onset-only Whisper has no corresponding score
    // and keeps its established namespace rather than paying to recompute the
    // same evidence.
    let result_schema = match engine.timing_resolution() {
        FaTimingResolution::WordIntervals => "|model_score_v1",
        FaTimingResolution::TokenOnsets => "",
    };
    let language_key = match &language.0 {
        KeyScope::Independent => String::new(),
        KeyScope::Scoped(code) => format!("|lang={code}"),
    };
    let input = format!(
        "{}|{start_ms}|{end_ms}|{text}|{text_mode_key}|{engine_str}{result_schema}{language_key}",
        audio_identity.0
    );
    crate::chat_ops::CacheKey::from_content(&input)
}
