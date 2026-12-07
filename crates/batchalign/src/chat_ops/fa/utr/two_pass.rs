//! Two-pass UTR strategy for `+<` overlap-aware timing recovery.
//!
//! When overlapping speech is transcribed as separate utterances with `+<`
//! linkers, the backchannel words end up at the wrong position in the global
//! DP reference sequence. Pass 1 excludes `+<` utterances so the main-speaker
//! words align correctly, then pass 2 recovers backchannel timing from the
//! previous utterance's audio window.
//!
//! ## FA grouping stability
//!
//! Two-pass UTR can change supplied timing and source-bound search evidence,
//! which alters FA group boundaries. The group-count comparison below is a
//! legacy policy heuristic, not a measurement of acoustic accuracy.
//!
//! When [`GroupingContext`] is provided, the best-of-both comparison uses FA
//! group counts as the primary signal: if two-pass creates fewer groups than
//! global, it falls back to global UTR before FA runs. Timed utterance count
//! remains the tiebreaker when grouping context is unavailable or group counts
//! are equal.

use talkbank_model::model::{ChatFile, Line, Utterance};

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::str::FromStr;

use crate::chat_ops::fa::coordinates::Recording;
use crate::chat_ops::fa::grouping::group_utterances;
use crate::chat_ops::fa::utr::AnchorIndex;
use batchalign_transform::decisions::LineIdx;
use batchalign_transform::dp_align::{self, MatchMode};
use dp_align::control::{Uninterrupted, WorkControl, uninterrupted};

#[cfg(test)]
use super::AsrTimingToken;
use super::lexical::ObservedWordTiming;
use super::{
    CompletedGlobalUtr, GlobalUtrInput, GlobalUtrParticipation, GlobalUtrRun, GlobalUtrSource,
    PositiveUtrInterval, ProjectedGlobalUtr, UtrOverlapRecovery, UtrResult, UtrStrategy,
    UtrUtteranceInfo, UtrUtteranceOrdinal,
};

/// Parameters needed to compare FA grouping outcomes between strategies.
///
/// When provided, the best-of-both fallback in [`TwoPassOverlapUtr`] uses
/// `group_utterances()` to compare how many FA groups each strategy would
/// propose. This retains the existing preference for more, narrower groups;
/// group counts prove neither model feasibility nor acoustic accuracy.
#[derive(Debug, Clone, Copy)]
pub struct GroupingContext {
    /// The recording both strategies' groups are formed against (its end
    /// bounds untimed boundary estimation inside `group_utterances`).
    ///
    /// A [`Recording`] rather than the raw milliseconds it held until
    /// 2026-09-30, which `inject` re-derived into a recording on every call and
    /// silently abandoned when that failed. The UTR pass hands over the one it
    /// already derived.
    pub recording: Recording,
    /// FA aggregation preference, independent of model/resource feasibility.
    pub aggregation_target: crate::types::engines::FaAggregationTarget,
}

/// Whether CA overlap markers (⌈⌉⌊⌋) are used for onset windowing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaMarkerPolicy {
    /// Use CA markers for onset windowing when present (default).
    #[default]
    Enabled,
    /// Ignore CA markers: treat all overlaps as `+<` only.
    Disabled,
}

impl CaMarkerPolicy {
    /// Whether CA marker processing is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Word matching strategy for UTR DP alignment.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UtrMatchMode {
    /// Case-insensitive exact matching (default).
    #[default]
    Exact,
    /// Fuzzy matching using Jaro-Winkler similarity.
    /// Accepts matches above the threshold (0.0-1.0).
    Fuzzy {
        /// Minimum similarity to accept (default: 0.85).
        threshold: UtrFuzzyThreshold,
    },
}

impl UtrMatchMode {
    /// Convert to the `dp_align::MatchMode` used by the alignment engine.
    pub(crate) const fn to_dp_match_mode(self) -> MatchMode {
        match self {
            UtrMatchMode::Exact => MatchMode::CaseInsensitive,
            UtrMatchMode::Fuzzy { threshold } => MatchMode::Fuzzy {
                threshold: threshold.value(),
            },
        }
    }
}

/// Finite Jaro-Winkler match threshold in the closed interval `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UtrFuzzyThreshold(f64);

impl UtrFuzzyThreshold {
    /// Empirically selected default for two-pass UTR.
    pub const DEFAULT: Self = Self(0.85);

    /// Validated floating-point value consumed by the DP aligner.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UtrFuzzyThreshold {
    type Error = UtrFuzzyThresholdError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(UtrFuzzyThresholdError { value })
        }
    }
}

impl From<UtrFuzzyThreshold> for f64 {
    fn from(value: UtrFuzzyThreshold) -> Self {
        value.value()
    }
}

impl FromStr for UtrFuzzyThreshold {
    type Err = UtrFuzzyThresholdParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value
            .parse::<f64>()
            .map_err(UtrFuzzyThresholdParseError::Number)?
            .try_into()
            .map_err(UtrFuzzyThresholdParseError::Threshold)
    }
}

/// A numeric UTR threshold was finite but outside its domain.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("UTR fuzzy threshold must be finite and between 0 and 1, got {value}")]
pub struct UtrFuzzyThresholdError {
    value: f64,
}

/// A CLI or configuration threshold could not be admitted.
#[derive(Debug, thiserror::Error)]
pub enum UtrFuzzyThresholdParseError {
    /// The supplied text was not a floating-point number.
    #[error("invalid floating-point threshold: {0}")]
    Number(std::num::ParseFloatError),
    /// The parsed number was outside the valid UTR threshold domain.
    #[error(transparent)]
    Threshold(UtrFuzzyThresholdError),
}

/// Finite maximum marked-overlap density in the closed interval `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UtrOverlapDensityThreshold(f64);

impl UtrOverlapDensityThreshold {
    /// Default density above which marked overlaps stay in the global pass.
    pub const DEFAULT: Self = Self(0.30);
    /// Maximum possible density, useful when exclusion should always run.
    pub const MAX: Self = Self(1.0);

    /// Validated fraction consumed by the two-pass policy.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.0
    }
}

impl TryFrom<f64> for UtrOverlapDensityThreshold {
    type Error = UtrOverlapDensityThresholdError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        if value.is_finite() && (0.0..=1.0).contains(&value) {
            Ok(Self(value))
        } else {
            Err(UtrOverlapDensityThresholdError { value })
        }
    }
}

impl From<UtrOverlapDensityThreshold> for f64 {
    fn from(value: UtrOverlapDensityThreshold) -> Self {
        value.value()
    }
}

impl FromStr for UtrOverlapDensityThreshold {
    type Err = UtrOverlapDensityThresholdParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        value
            .parse::<f64>()
            .map_err(UtrOverlapDensityThresholdParseError::Number)?
            .try_into()
            .map_err(UtrOverlapDensityThresholdParseError::Threshold)
    }
}

/// A UTR overlap density was finite but outside its domain.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("UTR overlap density must be finite and between 0 and 1, got {value}")]
pub struct UtrOverlapDensityThresholdError {
    value: f64,
}

/// A CLI or configuration overlap density could not be admitted.
#[derive(Debug, thiserror::Error)]
pub enum UtrOverlapDensityThresholdParseError {
    /// The supplied text was not a floating-point number.
    #[error("invalid floating-point overlap density: {0}")]
    Number(std::num::ParseFloatError),
    /// The parsed number was outside the valid UTR density domain.
    #[error(transparent)]
    Threshold(UtrOverlapDensityThresholdError),
}

/// Tunable parameters for the two-pass overlap-aware UTR strategy.
///
/// All fields have documented defaults that were tuned empirically on
/// SBCSAE (English), Jefferson NB (dense CA), and `TaiwanHakka` (Hakka).
/// Users can override individual parameters via CLI flags.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TwoPassConfig {
    /// Whether to use CA overlap markers (⌈⌉⌊⌋) for onset windowing.
    /// When enabled, the ⌈ position in the predecessor narrows the pass-2
    /// search window.
    pub ca_markers: CaMarkerPolicy,

    /// Maximum fraction of utterances that can have overlap markers before
    /// the strategy stops excluding them from pass 1. Above this threshold,
    /// excluding too many words starves the global DP of context.
    /// Default: 0.30 (30%).
    pub max_exclusion_density: UtrOverlapDensityThreshold,

    /// Tight window buffer for pass-2 recovery (milliseconds). The first
    /// attempt searches [onset ± this buffer]. Default: 500ms.
    pub tight_buffer_ms: u64,

    /// Word matching strategy for DP alignment.
    pub match_mode: UtrMatchMode,
}

impl Default for TwoPassConfig {
    /// Default configuration tuned empirically on SBCSAE (English CA),
    /// Jefferson NB (dense CA), `TaiwanHakka` (Hakka), and APROCSA (English
    /// aphasia). Fuzzy matching at 0.85 is the default because it provides
    /// the best coverage/precision tradeoff across all tested corpora.
    fn default() -> Self {
        Self {
            ca_markers: CaMarkerPolicy::default(),
            max_exclusion_density: UtrOverlapDensityThreshold::DEFAULT,
            tight_buffer_ms: 500,
            match_mode: UtrMatchMode::Fuzzy {
                threshold: UtrFuzzyThreshold::DEFAULT,
            },
        }
    }
}

/// Two-pass overlap-aware UTR strategy.
///
/// **Pass 1:** Runs the global alignment with overlap utterances excluded from
/// the flattened word sequence (unless overlap density exceeds
/// [`max_exclusion_density`](TwoPassConfig::max_exclusion_density)).
///
/// **Pass 2:** Admits untimed overlaps with a preceding bullet and runs
/// a small DP alignment to recover timing. When CA markers are enabled
/// and the predecessor has ⌈ markers, the search window is anchored at the
/// estimated overlap onset.
///
/// ## Tunable parameters
///
/// See [`TwoPassConfig`] for all configurable parameters and their defaults.
///
/// ## FA grouping stability
///
/// When [`grouping_context`](Self::grouping_context) is set, the best-of-both
/// comparison checks FA group counts: if two-pass creates fewer groups than
/// global, it falls back to global to avoid the wider-window regression.
pub struct TwoPassOverlapUtr {
    /// Optional: total audio duration and max group size for grouping comparison.
    /// When set, the best-of-both fallback compares FA grouping outcomes.
    pub grouping_context: Option<GroupingContext>,
    /// Tunable parameters for the two-pass algorithm.
    pub config: TwoPassConfig,
}

impl Default for TwoPassOverlapUtr {
    fn default() -> Self {
        Self::new()
    }
}

impl TwoPassOverlapUtr {
    /// Create a `TwoPassOverlapUtr` with default config and no grouping context.
    #[must_use]
    pub fn new() -> Self {
        Self {
            grouping_context: None,
            config: TwoPassConfig::default(),
        }
    }

    /// Create a `TwoPassOverlapUtr` with grouping context for FA stability.
    #[must_use]
    pub fn with_grouping_context(
        recording: Recording,
        aggregation_target: crate::types::engines::FaAggregationTarget,
    ) -> Self {
        Self {
            grouping_context: Some(GroupingContext {
                recording,
                aggregation_target,
            }),
            config: TwoPassConfig::default(),
        }
    }

    /// Set custom configuration.
    #[must_use]
    pub const fn with_config(mut self, config: TwoPassConfig) -> Self {
        self.config = config;
        self
    }
}

impl UtrStrategy for TwoPassOverlapUtr {
    fn inject(&self, chat_file: &mut ChatFile, asr_tokens: &super::PreparedUtrTokens) -> UtrResult {
        uninterrupted(self.inject_with_control(chat_file, asr_tokens, &Uninterrupted))
    }

    fn inject_controlled(
        &self,
        chat_file: &mut ChatFile,
        asr_tokens: &super::PreparedUtrTokens,
        control: &dyn WorkControl<Error = super::UtrCancelled>,
    ) -> Result<UtrResult, super::UtrCancelled> {
        self.inject_with_control(chat_file, asr_tokens, control)
    }
}

impl TwoPassOverlapUtr {
    fn inject_with_control<C: WorkControl + ?Sized>(
        &self,
        chat_file: &mut ChatFile,
        asr_tokens: &super::PreparedUtrTokens,
        control: &C,
    ) -> Result<UtrResult, C::Error> {
        control.check()?;
        // Run two-pass on a clone so we can compare against global.
        let mut two_pass_file = chat_file.clone();
        let candidate = run_two_pass_inner(
            &mut two_pass_file,
            asr_tokens,
            &self.config,
            self.grouping_context.as_ref(),
            control,
        )?;
        control.check()?;
        let (two_pass_result, comparison) = match candidate {
            TwoPassCandidate::Preferred(result) => {
                *chat_file = two_pass_file;
                return Ok(result);
            }
            TwoPassCandidate::Compare { result, comparison } => (result, comparison),
        };

        let mut global_file = chat_file.clone();
        let global_result = super::run_global_utr_controlled(
            &mut global_file,
            asr_tokens,
            GlobalUtrParticipation::AllUtterances,
            self.config.match_mode.to_dp_match_mode(),
            control,
        )?;
        let order = comparison.order(&two_pass_file, &global_file);
        control.check()?;
        if order == Ordering::Less {
            tracing::info!("Global UTR won the two-pass comparison");
            *chat_file = global_file;
            Ok(global_result)
        } else {
            *chat_file = two_pass_file;
            Ok(two_pass_result)
        }
    }
}

/// Only a candidate whose score could lose comparison can request another
/// global alignment against the untouched source.
enum TwoPassCandidate<'a> {
    Preferred(UtrResult),
    Compare {
        result: UtrResult,
        comparison: Comparison<'a>,
    },
}

impl<'a> TwoPassCandidate<'a> {
    fn finish(
        result: CompletedGlobalUtr,
        participation: GlobalUtrParticipation,
        grouping: Option<&'a GroupingContext>,
        overlap: LocalOverlapOutcome,
    ) -> Self {
        let comparison = match (participation, grouping, overlap.has_writes()) {
            // The same global pass ties if unmodified, and local writes
            // cannot lower the timed-utterance count.
            (GlobalUtrParticipation::AllUtterances, _, false)
            | (GlobalUtrParticipation::AllUtterances, None, true) => None,
            (_, Some(context), _) => Some(Comparison::GroupsThenTiming(context)),
            (GlobalUtrParticipation::ExcludeMarkedOverlap, None, _) => Some(Comparison::Timing),
        };
        let result = overlap.finish(result);
        match comparison {
            Some(comparison) => Self::Compare { result, comparison },
            None => Self::Preferred(result),
        }
    }
}

enum Comparison<'a> {
    GroupsThenTiming(&'a GroupingContext),
    Timing,
}

impl Comparison<'_> {
    fn order(self, two_pass: &ChatFile, global: &ChatFile) -> Ordering {
        let groups = match self {
            Self::Timing => Ordering::Equal,
            Self::GroupsThenTiming(context) => {
                // Compare how the candidates' bullets group. Anchored splits
                // cannot vote for a candidate here.
                let no_anchors = AnchorIndex::not_observed();
                let group_count = |file| {
                    group_utterances(
                        file,
                        context.aggregation_target,
                        &context.recording,
                        &no_anchors,
                    )
                    .groups
                    .len()
                };
                group_count(two_pass).cmp(&group_count(global))
            }
        };
        groups.then_with(|| count_timed_utterances(two_pass).cmp(&count_timed_utterances(global)))
    }
}

/// A completed local pass changes the global result only with actual written
/// hints and the final count of its unresolved destinations.
enum LocalOverlapOutcome {
    NotSearched,
    Searched(LocalOverlapBatch),
}

impl LocalOverlapOutcome {
    fn has_writes(&self) -> bool {
        match self {
            Self::NotSearched => false,
            Self::Searched(batch) => !batch.writes.is_empty(),
        }
    }

    fn finish(self, mut first_pass: CompletedGlobalUtr) -> UtrResult {
        let Self::Searched(batch) = self else {
            return first_pass.into_two_pass(Vec::new());
        };
        first_pass.summary.injected += batch.writes.len();
        first_pass.summary.unmatched = batch.unmatched;
        // A line appears only if its exact destination published a hint.
        // Filter the original decision stream once, retaining its order.
        if !batch.writes.is_empty() {
            first_pass
                .summary
                .decisions
                .retain(|decision| !batch.writes.contains_key(&decision.line_idx));
        }
        first_pass.into_two_pass(batch.writes.into_values().collect())
    }
}

#[derive(Default)]
struct LocalOverlapBatch {
    writes: BTreeMap<LineIdx, UtrOverlapRecovery>,
    unmatched: usize,
}

impl LocalOverlapBatch {
    fn record(&mut self, resolution: LocalResolution) {
        match resolution {
            LocalResolution::NoDestination => {}
            LocalResolution::Unmatched => self.unmatched += 1,
            LocalResolution::Written(write) => {
                self.writes.insert(write.line, write.observation);
            }
        }
    }
}

/// Core two-pass implementation: pass 1 excludes overlap utterances, pass 2
/// recovers them.
///
/// When overlap density exceeds `config.max_exclusion_density`, pass 1
/// includes all utterances in the global DP to prevent context starvation.
fn run_two_pass_inner<'a, C: WorkControl + ?Sized>(
    chat_file: &mut ChatFile,
    asr_tokens: &super::PreparedUtrTokens,
    config: &TwoPassConfig,
    grouping: Option<&'a GroupingContext>,
    control: &C,
) -> Result<TwoPassCandidate<'a>, C::Error> {
    control.check()?;
    // Check overlap density to decide whether to exclude from pass 1.
    let input = GlobalUtrInput::observe(chat_file, asr_tokens);
    let total_utts = input.source.census.len();
    let (marked, recoverable) = input
        .source
        .census
        .iter()
        .filter(|info| info.is_marked_overlap())
        .fold((0, 0), |(marked, recoverable), info| {
            (
                marked + 1,
                recoverable + usize::from(has_recoverable_overlap_marker(info, config)),
            )
        });
    let overlap_fraction = if total_utts > 0 {
        recoverable as f64 / total_utts as f64
    } else {
        0.0
    };
    let participation = if overlap_fraction > config.max_exclusion_density.value() {
        tracing::info!(
            overlap_fraction = format!("{:.1}%", overlap_fraction * 100.0),
            overlap_utts = recoverable,
            total_utts,
            "Overlap density too high for exclusion, including all in pass 1"
        );
        GlobalUtrParticipation::AllUtterances
    } else if marked > 0 {
        GlobalUtrParticipation::ExcludeMarkedOverlap
    } else {
        GlobalUtrParticipation::AllUtterances
    };

    let ProjectedGlobalUtr { source, result } =
        match input.run(participation, config.match_mode.to_dp_match_mode(), control)? {
            // With empty recognition both documents are unchanged. Keep
            // two-pass evidence on the tie without opening a local search.
            GlobalUtrRun::Empty(empty) => {
                return Ok(TwoPassCandidate::Preferred(empty.finish_two_pass()));
            }
            GlobalUtrRun::Projected(projected) => projected,
        };
    if recoverable == 0 {
        return Ok(TwoPassCandidate::finish(
            result,
            participation,
            grouping,
            LocalOverlapOutcome::NotSearched,
        ));
    }
    // What the first pass gave to utterances is not the overlap pass's to
    // give again.
    // Each overlap recovery adds its own tokens (see `ClaimedTokens::claim`),
    // so two `+<` utterances in one window cannot both take one token.
    let mut claimed = result.claimed_tokens();

    // Pass 2 searches predecessor windows of remaining untimed overlaps.
    // A turn timed in pass 1 never supplies a local write destination.
    let mut utterances = PassOneUtterance::from_global(source);
    let mut overlap = LocalOverlapBatch::default();

    for utt_idx in 0..utterances.len() {
        control.check()?;
        let (preceding, remaining) = utterances.split_at_mut(utt_idx);
        overlap.record(remaining[0].recover(
            preceding,
            asr_tokens,
            &mut claimed,
            config,
            control,
        )?);
    }

    Ok(TwoPassCandidate::finish(
        result,
        participation,
        grouping,
        LocalOverlapOutcome::Searched(overlap),
    ))
}

/// A row's frozen first-pass observations and its one pending destination,
/// when the first pass left spoken content untimed.
struct PassOneUtterance<'a> {
    info: UtrUtteranceInfo,
    predecessor: Option<ObservedWordTiming>,
    target: Option<UntimedDestination<'a>>,
}

impl<'a> PassOneUtterance<'a> {
    fn from_global(source: GlobalUtrSource<'a>) -> Vec<Self> {
        use crate::chat_ops::fa::RecordingPresence;

        let mut nearest = None;
        source
            .census
            .into_iter()
            .zip(source.destinations)
            .enumerate()
            .map(|(ordinal, (info, destination))| {
                let predecessor = nearest;
                nearest = info.retained_timing.or(nearest);
                let target = match (info.presence, info.retained_timing) {
                    (RecordingPresence::InRecording, None) => Some(UntimedDestination {
                        utterance: destination.utterance,
                        line: destination.line,
                        ordinal: UtrUtteranceOrdinal(ordinal),
                    }),
                    (RecordingPresence::InRecording, Some(_))
                    | (RecordingPresence::NotInRecording(_), _) => None,
                };
                Self {
                    info,
                    predecessor,
                    target,
                }
            })
            .collect()
    }

    fn recover<C: WorkControl + ?Sized>(
        &mut self,
        preceding: &[Self],
        asr_tokens: &super::PreparedUtrTokens,
        claimed: &mut super::evidence::ClaimedTokens,
        config: &TwoPassConfig,
        control: &C,
    ) -> Result<LocalResolution, C::Error> {
        let Some(target) = self.target.take() else {
            return Ok(LocalResolution::NoDestination);
        };
        let Some(predecessor) = self.predecessor else {
            return Ok(LocalResolution::Unmatched);
        };
        if !has_recoverable_overlap_marker(&self.info, config) || self.info.units.is_empty() {
            return Ok(LocalResolution::Unmatched);
        }

        let search = OverlapSearch {
            words: &self.info.units,
            predecessor,
            onset_fraction: if config.ca_markers.is_enabled() {
                find_predecessor_onset_fraction(&self.info, preceding)
            } else {
                None
            },
        };
        let recovery = recover_with_adaptive_window_controlled(
            search,
            OverlapTokens {
                prepared: asr_tokens,
                claimed,
            },
            config,
            control,
        )?;
        Ok(match recovery {
            Some(recovery) => target.write(claimed.claim(recovery)),
            None => LocalResolution::Unmatched,
        })
    }
}

/// Exclusive access to the exact still-untimed speech row. The result records
/// the same interval written by this consuming operation.
struct UntimedDestination<'a> {
    utterance: &'a mut Utterance,
    line: LineIdx,
    ordinal: UtrUtteranceOrdinal,
}

impl UntimedDestination<'_> {
    fn write(self, interval: PositiveUtrInterval) -> LocalResolution {
        self.utterance.edit_tiers().main.content.bullet = Some(interval.into_hint().into());
        LocalResolution::Written(WrittenOverlap {
            line: self.line,
            observation: UtrOverlapRecovery {
                utterance_index: self.ordinal,
                start_ms: interval.start_ms(),
                end_ms: interval.end_ms(),
            },
        })
    }
}

/// Produced only by consuming an exact untimed destination.
struct WrittenOverlap {
    line: LineIdx,
    observation: UtrOverlapRecovery,
}

enum LocalResolution {
    NoDestination,
    Unmatched,
    Written(WrittenOverlap),
}

/// A searchable overlap with lexical units and an observed predecessor.
struct OverlapSearch<'a> {
    words: &'a super::token_text::UtrChatUnits,
    predecessor: ObservedWordTiming,
    onset_fraction: Option<f64>,
}

/// A lazy overlap linker or an enabled bottom CA marker.
const fn has_recoverable_overlap_marker(info: &UtrUtteranceInfo, config: &TwoPassConfig) -> bool {
    info.has_lazy_overlap || (config.ca_markers.is_enabled() && info.has_ca_overlap)
}

/// Count utterances that have a bullet (timed) in the chat file.
fn count_timed_utterances(chat_file: &ChatFile) -> usize {
    chat_file
        .lines()
        .iter()
        .filter(|line| {
            if let Line::Utterance(utt) = line {
                utt.main.content.bullet.is_some()
            } else {
                false
            }
        })
        .count()
}

/// Recover backchannel timing with an adaptive window strategy.
///
/// Search nested lexical populations around the predecessor utterance. A
/// compatibility radius can release a retry only if it extends the window and
/// adds an unclaimed lexical unit.
///
/// **Strategy:**
/// 1. **Narrow (±500ms):** Tight window around predecessor. Works well when
///    ASR timing is accurate (typical for English).
/// 2. **Predecessor duration:** Window equals the predecessor's full duration
///    added as buffer on each side. Catches backchannels whose ASR timing
///    drifts by up to the utterance length.
/// 3. **Double predecessor duration:** For poor ASR (non-English) where timing
///    can be significantly offset.
///
/// **CA overlap marker optimization:** When `pred_onset_fraction` is provided
/// (from ⌈ markers on the predecessor), the search window is anchored at the
/// estimated overlap onset point instead of the full predecessor start. This
/// is typically a much tighter window, helping especially when ASR quality is
/// poor on non-English data.
///
/// Stops at the first match to prefer the tightest plausible window.
#[cfg(test)]
fn recover_with_adaptive_window(
    words: &super::token_text::UtrChatUnits,
    asr_tokens: &super::PreparedUtrTokens,
    predecessor: ObservedWordTiming,
    pred_onset_fraction: Option<f64>,
    config: &TwoPassConfig,
) -> Option<PositiveUtrInterval> {
    let mut claimed = super::evidence::ClaimedTokens::none();
    uninterrupted(recover_with_adaptive_window_controlled(
        OverlapSearch {
            words,
            predecessor,
            onset_fraction: pred_onset_fraction,
        },
        OverlapTokens {
            prepared: asr_tokens,
            claimed: &claimed,
        },
        config,
        &Uninterrupted,
    ))
    .map(|recovery| claimed.claim(recovery))
}

fn recover_with_adaptive_window_controlled<C: WorkControl + ?Sized>(
    search: OverlapSearch<'_>,
    tokens: OverlapTokens<'_>,
    config: &TwoPassConfig,
    control: &C,
) -> Result<Option<super::evidence::OverlapRecovery>, C::Error> {
    control.check()?;
    let ObservedWordTiming {
        start_ms: pred_start,
        end_ms: pred_end,
    } = search.predecessor;
    let pred_duration = pred_end.saturating_sub(pred_start);

    // If the predecessor has ⌈ markers, compute the estimated overlap onset
    // time. This anchors the search window at the point where overlap begins
    // rather than the full predecessor start.
    let anchor_start = match search.onset_fraction {
        Some(fraction) => {
            let onset = pred_start + (fraction * pred_duration as f64) as u64;
            tracing::debug!(
                onset_ms = onset,
                fraction,
                pred_start,
                pred_end,
                "CA overlap marker: anchoring search at estimated onset"
            );
            onset
        }
        None => pred_start,
    };

    // Keep the qualified localization radii. They are lower priorities
    // when the caller's requested starting window is already larger.
    let buffers = [
        config.tight_buffer_ms,                    // tight: ±configured buffer
        pred_duration.max(2000),                   // medium: ±predecessor duration (min 2s)
        pred_duration.saturating_mul(2).max(5000), // wide: ±2x duration (min 5s)
    ];
    let windows = super::lexical::GrowingOverlapWindows::bind(
        tokens.prepared,
        tokens.claimed,
        anchor_start,
        pred_end,
        buffers,
        control,
    )?;
    recover_in_growing_windows(
        search.words,
        windows,
        config.match_mode.to_dp_match_mode(),
        control,
    )
}

/// Find the overlap onset fraction from the nearest preceding utterance
/// whose top overlap marker matches the current utterance's bottom index.
///
/// Searches backward from `utt_idx` for a top region on a *different*
/// speaker whose index matches one of the current utterance's bottom
/// indices. This enables 1:N matching, multiple bottom utterances from
/// different speakers all get the same onset fraction from the shared top.
fn find_predecessor_onset_fraction(
    current: &UtrUtteranceInfo,
    preceding: &[PassOneUtterance<'_>],
) -> Option<f64> {
    let current_speaker = &current.speaker;

    // For +< utterances without CA markers, fall back to any predecessor top.
    let bottom_indices = &current.bottom_indices;

    for utterance in preceding.iter().rev() {
        let prev = &utterance.info;

        // Must be a different speaker.
        if prev.speaker == *current_speaker {
            continue;
        }

        // Match by index: find a top region on the predecessor whose index
        // matches one of our bottom indices.
        for (top_index, fraction) in &prev.top_onsets {
            if bottom_indices.is_empty() {
                // +< utterance without CA markers, accept any top.
                return Some(*fraction);
            }
            if bottom_indices.contains(top_index) {
                return Some(*fraction);
            }
        }

        // Stop after first different-speaker utterance with a bullet
        // (don't search too far back).
        if prev.retained_timing.is_some() {
            break;
        }
    }

    // Fallback: any predecessor with an onset fraction (for +< without CA).
    if bottom_indices.is_empty() {
        for utterance in preceding.iter().rev() {
            let prev = &utterance.info;
            if let Some(fraction) = prev.overlap_onset_fraction {
                return Some(fraction);
            }
            if prev.retained_timing.is_some() {
                break;
            }
        }
    }

    None
}

/// Recover timing for a small set of overlap words from ASR tokens within a
/// constrained time window.
///
/// Filters `asr_tokens` to those overlapping `[window_start_ms, window_end_ms]`,
/// then runs a Hirschberg DP alignment of the `+<` utterance's words against
/// the windowed tokens. Returns the matched time span if any words matched.
///
/// This is cheap: typically 1-3 backchannel words against 5-20 windowed tokens.
#[cfg(test)]
pub(super) fn recover_overlap_timing(
    words: &super::token_text::UtrChatUnits,
    asr_tokens: &super::PreparedUtrTokens,
    window_start_ms: u64,
    window_end_ms: u64,
    dp_match_mode: MatchMode,
) -> Option<PositiveUtrInterval> {
    let mut claimed = super::evidence::ClaimedTokens::none();
    uninterrupted(recover_overlap_timing_controlled(
        words,
        OverlapTokens {
            prepared: asr_tokens,
            claimed: &claimed,
        },
        window_start_ms,
        window_end_ms,
        dp_match_mode,
        &Uninterrupted,
    ))
    .map(|recovery| claimed.claim(recovery))
}

/// The tokens one overlap search may match: the prepared stream, less every
/// token already claimed (by the first pass, or by an earlier overlap
/// recovery). A read view for one utterance's search, rebuilt per utterance;
/// claims grow only through [`super::evidence::ClaimedTokens::claim`].
#[derive(Clone, Copy)]
struct OverlapTokens<'a> {
    prepared: &'a super::PreparedUtrTokens,
    claimed: &'a super::evidence::ClaimedTokens,
}

#[cfg(test)]
fn recover_overlap_timing_controlled<C: WorkControl + ?Sized>(
    words: &super::token_text::UtrChatUnits,
    tokens: OverlapTokens<'_>,
    window_start_ms: u64,
    window_end_ms: u64,
    dp_match_mode: MatchMode,
    control: &C,
) -> Result<Option<super::evidence::OverlapRecovery>, C::Error> {
    let windows = super::lexical::GrowingOverlapWindows::bind(
        tokens.prepared,
        tokens.claimed,
        window_start_ms,
        window_end_ms,
        [0; 3],
        control,
    )?;
    recover_in_growing_windows(words, windows, dp_match_mode, control)
}

fn recover_in_growing_windows<C: WorkControl + ?Sized>(
    words: &super::token_text::UtrChatUnits,
    mut windows: super::lexical::GrowingOverlapWindows<'_>,
    dp_match_mode: MatchMode,
    control: &C,
) -> Result<Option<super::evidence::OverlapRecovery>, C::Error> {
    let payload =
        super::UtrPayloadWord::of_units(super::UtrUtteranceOrdinal(0), words).collect::<Vec<_>>();
    while let Some(windowed) = windows.advance(control)? {
        let admission = dp_align::CorrespondenceAdmission::observe_controlled(
            words.texts(),
            &windowed.texts(),
            dp_match_mode,
            control,
        )?;
        if let dp_align::CorrespondenceAdmission::Complete(common) = admission
            && let Some(admitted) = super::NonEmptyAdmittedUtrWordMatches::from_vec(
                windowed.common_matches(&common, &payload),
            )
            && let super::lexical::BoundaryAdmission::Bound(admitted) =
                admitted.admit_endpoints(words, super::lexical::EndpointExtents::UNOBSERVED)
            && let Some(recovery) = super::evidence::OverlapRecovery::of(&admitted)
        {
            return Ok(Some(recovery));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod timing_hull_tests;

#[cfg(test)]
#[path = "two_pass/tests/proof_only.rs"]
mod proof_only_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_ops::fa::coordinates::Ms;

    pub(super) fn expected_interval(start_ms: u64, end_ms: u64) -> PositiveUtrInterval {
        PositiveUtrInterval::admit(start_ms, end_ms).expect("positive expected interval")
    }

    /// The recording the grouping-comparison fixtures group against.
    fn sixty_second_recording() -> Recording {
        Recording::of_duration(Ms(60_000)).expect("non-zero")
    }

    #[test]
    fn deserialization_rejects_an_out_of_domain_fuzzy_threshold() {
        let error = serde_json::from_str::<UtrFuzzyThreshold>("-0.01")
            .expect_err("configuration input must pass through threshold validation");

        assert!(error.to_string().contains("between 0 and 1"));
    }

    #[test]
    fn deserialization_rejects_an_out_of_domain_overlap_density() {
        let error = serde_json::from_str::<UtrOverlapDensityThreshold>("1.01")
            .expect_err("configuration input must pass through density validation");

        assert!(error.to_string().contains("between 0 and 1"));
    }

    use talkbank_parser::TreeSitterParser;

    pub(super) fn make_asr_tokens(words_with_times: &[(&str, u64, u64)]) -> Vec<AsrTimingToken> {
        words_with_times
            .iter()
            .map(|(text, start, end)| AsrTimingToken {
                text: text.to_string(),
                start_ms: *start,
                end_ms: *end,
            })
            .collect()
    }

    /// Guards: A window excludes even an exact word at an unrelated time, and
    /// adaptive recovery widens when the only admissible timing lies farther out.
    /// Kind: policy
    /// Not a type: An externally timed match can lie outside an earlier search yet inside a wider one.
    /// State: One admitted overlap search with authored token and predecessor timing.
    /// Concurrency: Each test owns its in-memory observations.
    #[test]
    fn test_adaptive_window_widens_to_find_match() {
        let words = super::super::token_text::UtrChatUnits::spaced(&["mhm".to_owned()]);
        // The token lies beyond the tight and medium windows, within the widest one.
        let tokens =
            super::super::PreparedUtrTokens::spaced(&make_asr_tokens(&[("mhm", 6500, 6800)]));
        assert_eq!(
            recover_overlap_timing(&words, &tokens, 500, 3500, MatchMode::Exact),
            None
        );
        let result = recover_with_adaptive_window(
            &words,
            &tokens,
            ObservedWordTiming {
                start_ms: 1000,
                end_ms: 3000,
            },
            None,
            &TwoPassConfig::default(),
        );
        assert_eq!(result, Some(expected_interval(6500, 6800)));
    }

    /// Guards: A CA onset can isolate the later occurrence of a repeated word.
    /// Kind: policy
    /// Not a type: Two real token spans may both match the overlap unless the onset excludes one.
    /// State: Authored timing and token observations within one predecessor.
    /// Concurrency: All observations are in memory.
    #[test]
    fn ca_onset_isolates_a_repeated_word() {
        let words = super::super::token_text::UtrChatUnits::spaced(&["yeah".to_owned()]);
        let tokens = make_asr_tokens(&[("yeah", 11000, 11200), ("yeah", 13200, 13500)]);
        let prepared = super::super::PreparedUtrTokens::spaced(&tokens);
        let predecessor = ObservedWordTiming {
            start_ms: 10000,
            end_ms: 15000,
        };
        let config = TwoPassConfig::default();
        assert_eq!(
            recover_with_adaptive_window(&words, &prepared, predecessor, None, &config),
            None
        );
        assert_eq!(
            recover_with_adaptive_window(&words, &prepared, predecessor, Some(0.6), &config),
            Some(expected_interval(13200, 13500))
        );
    }

    /// Guards: When a configured initial window sees two equally supported
    /// copies, recovery cannot shrink the window and assign one by omission.
    /// Kind: policy
    /// Not a type: Provider timing can put a second exact occurrence inside
    /// the requested window yet outside the old fallback buffers.
    /// State: Authored provider intervals and a timed predecessor.
    /// Concurrency: All observations are local to the test.
    #[test]
    fn a_large_initial_overlap_window_does_not_retry_with_less_evidence() {
        let words = super::super::token_text::UtrChatUnits::spaced(&["yes".to_owned()]);
        let tokens = super::super::PreparedUtrTokens::spaced(&make_asr_tokens(&[
            ("yes", 2100, 2300),
            ("yes", 9000, 9200),
        ]));
        let predecessor = ObservedWordTiming {
            start_ms: 1000,
            end_ms: 3000,
        };
        let config = TwoPassConfig {
            tight_buffer_ms: 10_000,
            ..TwoPassConfig::default()
        };
        assert_eq!(
            recover_with_adaptive_window(&words, &tokens, predecessor, None, &config),
            None
        );
    }

    /// The overlap pass never matches a token the first pass gave another
    /// utterance: PAR's `yeah` is the only one recognized, so INV's
    /// overlapping `yeah` stays untimed instead of being timed from PAR's
    /// word (2026-11-12 review).
    /// Guards: A `+<` utterance is never timed from a token the first pass already gave another speaker, so INV's `yeah` stays untimed instead of copying PAR's.
    /// Kind: policy
    /// Not a type: `ClaimedTokens` forces the overlap search to take the first pass's ledger, but whether `claimed_tokens()` lists the right token and whether the window filter honours it are runtime set operations over provider tokens.
    /// State: Five parsed utterances (overlap density under the default threshold, so pass 1 really excludes INV) and fixed ASR tokens; no audio or worker.
    /// Concurrency: none
    #[test]
    fn the_overlap_pass_never_reuses_a_token_the_first_pass_gave_another_speaker() {
        use talkbank_parser::TreeSitterParser;

        let chat_text = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant, INV Investigator
@ID:\teng|test|PAR|||||Participant|||
@ID:\teng|test|INV|||||Investigator|||
@Media:\ttest, audio
*PAR:\tI went to the store yeah .
*INV:\t+< yeah .
*PAR:\tand bought some groceries .
*PAR:\tthen I went home .
*PAR:\tit was late .
@End
";
        let parser = TreeSitterParser::new().unwrap();
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();
        // One `yeah` is recognized, inside PAR's first turn: PAR's own.
        let tokens = make_asr_tokens(&[
            ("I", 100, 300),
            ("went", 400, 800),
            ("to", 900, 1100),
            ("the", 1200, 1400),
            ("store", 1500, 2000),
            ("yeah", 2100, 2400),
            ("and", 5000, 5300),
            ("bought", 5400, 5800),
            ("some", 5900, 6200),
            ("groceries", 6300, 7000),
            ("then", 8000, 8300),
            ("I", 8400, 8500),
            ("went", 8600, 8900),
            ("home", 9000, 9400),
            ("it", 10000, 10200),
            ("was", 10300, 10500),
            ("late", 10600, 11000),
        ]);

        TwoPassOverlapUtr::new().inject(
            &mut chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
        );

        let bullets: Vec<Option<(u64, u64)>> = chat
            .lines()
            .iter()
            .filter_map(|line| match line {
                Line::Utterance(utterance) => Some(
                    utterance
                        .main
                        .content
                        .bullet
                        .as_ref()
                        .and_then(talkbank_model::BulletState::as_parsed)
                        .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms)),
                ),
                _ => None,
            })
            .collect();
        assert!(
            bullets[0].is_some(),
            "PAR's first turn is timed from its own words"
        );
        assert_eq!(bullets[1], None, "INV is not timed from PAR's `yeah`");
    }

    /// Two `+<` utterances in one window never share a token: INV's
    /// recovery claims the one recognized `yeah`, so MOT's `yeah` stays
    /// untimed instead of carrying INV's timing (2026-11-12 review 1.2).
    /// Guards: Pass 2 writes a shared token once, reports both written slots in
    /// order, drops only their stale decisions, and counts the single unresolved overlap.
    /// Kind: transcript
    /// Not a type: Several valid utterances can compete for the same recognized word.
    /// State: Authored overlap CHAT, an intervening diary note and separate `yeah` and `oh` tokens.
    /// Concurrency: One test owns the transcript and token stream.
    #[test]
    fn two_overlap_recoveries_never_share_a_token() {
        use talkbank_parser::TreeSitterParser;

        let chat_text = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant, INV Investigator, MOT Mother
@ID:\teng|test|PAR|||||Participant|||
@ID:\teng|test|INV|||||Investigator|||
@ID:\teng|test|MOT|||||Mother|||
@Media:\ttest, audio
*PAR:\tI went to the store . \u{15}100_2000\u{15}
*PAR:\tfield note . [+ diary]
*INV:\t+< yeah .
*MOT:\t+< yeah .
*INV:\t+< oh .
*PAR:\tand bought some groceries .
*PAR:\tthen I went home .
*PAR:\tit was late .
@End
";
        let parser = TreeSitterParser::new().unwrap();
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();
        let tokens = make_asr_tokens(&[
            ("I", 100, 300),
            ("went", 400, 800),
            ("to", 900, 1100),
            ("the", 1200, 1400),
            ("store", 1500, 2000),
            ("yeah", 2100, 2400),
            ("oh", 2450, 2480),
            ("and", 5000, 5300),
            ("bought", 5400, 5800),
            ("some", 5900, 6200),
            ("groceries", 6300, 7000),
            ("then", 8000, 8300),
            ("I", 8400, 8500),
            ("went", 8600, 8900),
            ("home", 9000, 9400),
            ("it", 10000, 10200),
            ("was", 10300, 10500),
            ("late", 10600, 11000),
        ]);

        let strategy = TwoPassOverlapUtr::new().with_config(TwoPassConfig {
            max_exclusion_density: UtrOverlapDensityThreshold::MAX,
            ..TwoPassConfig::default()
        });
        let result = strategy.inject(
            &mut chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
        );

        let bullets: Vec<Option<(u64, u64)>> = chat
            .lines()
            .iter()
            .filter_map(|line| match line {
                Line::Utterance(utterance) => Some(
                    utterance
                        .main
                        .content
                        .bullet
                        .as_ref()
                        .and_then(talkbank_model::BulletState::as_parsed)
                        .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms)),
                ),
                _ => None,
            })
            .collect();
        assert_eq!(bullets[0], Some((100, 2000)), "the anchor is retained");
        assert_eq!(bullets[1], None, "the note stays untimed");
        assert_eq!(bullets[2], Some((2100, 2400)), "INV takes the `yeah`");
        assert_eq!(bullets[3], None, "MOT stays untimed");
        assert_eq!(
            bullets[4],
            Some((2450, 2480)),
            "the distinct overlap is written"
        );
        let [remaining] = result.decisions() else {
            panic!("only the unresolved overlap should retain a decision");
        };
        let Line::Utterance(unresolved) = &chat.lines()[remaining.line_idx.raw()] else {
            panic!("the decision must identify a main tier");
        };
        assert_eq!(unresolved.main.speaker.as_str(), "MOT");
        assert_eq!(
            (result.injected(), result.skipped(), result.unmatched()),
            (5, 1, 1)
        );
        let super::super::UtrAlignmentEvidence::TwoPass {
            overlap_recoveries, ..
        } = result.alignment()
        else {
            panic!("the local pass must supply INV's hint");
        };
        assert_eq!(
            overlap_recoveries,
            &[
                UtrOverlapRecovery {
                    utterance_index: UtrUtteranceOrdinal(2),
                    start_ms: 2100,
                    end_ms: 2400,
                },
                UtrOverlapRecovery {
                    utterance_index: UtrUtteranceOrdinal(4),
                    start_ms: 2450,
                    end_ms: 2480,
                }
            ]
        );
    }

    /// One timed turn whose bullet contradicts the others (90000 between
    /// 1000 and 8000) bounds nothing: the untimed turn after it is still
    /// projected where its words were recognized. Its end used to become the
    /// floor of every later hint, leaving nothing to project into.
    /// Guards: A contradictory bullet does not bound the recovered turn, and two-pass
    /// completes with less work than planning the same global candidate twice.
    /// Kind: journey
    /// Not a type: Submitted bullets can contradict and two strategy paths can duplicate real search work.
    /// State: Four authored utterances, prepared tokens and a checkpoint counter for each path.
    /// Concurrency: Both paths run serially on separate candidate documents.
    #[test]
    fn an_out_of_order_bullet_does_not_block_later_hints() {
        use talkbank_parser::TreeSitterParser;

        let chat_text = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant
@ID:\teng|test|PAR|||||Participant|||
@Media:\ttest, audio
*PAR:\tI went to the store . \u{15}1000_2000\u{15}
*PAR:\tthat was odd . \u{15}90000_95000\u{15}
*PAR:\tand bought some groceries .
*PAR:\tthen I went home . \u{15}8000_9000\u{15}
@End
";
        let parser = TreeSitterParser::new().unwrap();
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();
        let tokens = make_asr_tokens(&[
            ("I", 1000, 1200),
            ("went", 1300, 1500),
            ("to", 1550, 1650),
            ("the", 1700, 1800),
            ("store", 1850, 2000),
            ("and", 5000, 5300),
            ("bought", 5400, 5800),
            ("some", 5900, 6200),
            ("groceries", 6300, 7000),
            ("then", 8000, 8200),
            ("I", 8250, 8350),
            ("went", 8400, 8600),
            ("home", 8700, 9000),
        ]);

        struct Checkpoints(std::cell::Cell<usize>);
        impl WorkControl for Checkpoints {
            type Error = std::convert::Infallible;

            fn check(&self) -> Result<(), Self::Error> {
                self.0.set(self.0.get() + 1);
                Ok(())
            }
        }

        let prepared = super::super::PreparedUtrTokens::spaced(&tokens);
        let strategy = TwoPassOverlapUtr::with_grouping_context(
            sixty_second_recording(),
            crate::options::FaEngineName::Wave2Vec.aggregation_target(),
        );
        let global_work = Checkpoints(std::cell::Cell::new(0));
        let mut global_chat = chat.clone();
        let global = uninterrupted(super::super::run_global_utr_controlled(
            &mut global_chat,
            &prepared,
            GlobalUtrParticipation::AllUtterances,
            strategy.config.match_mode.to_dp_match_mode(),
            &global_work,
        ));
        let two_pass_work = Checkpoints(std::cell::Cell::new(0));
        let result =
            uninterrupted(strategy.inject_with_control(&mut chat, &prepared, &two_pass_work));
        assert!(
            two_pass_work.0.get() < 2 * global_work.0.get(),
            "two-pass used {} checkpoints against {} for the global candidate",
            two_pass_work.0.get(),
            global_work.0.get(),
        );
        assert_eq!(
            chat.unvalidated_text().into_unvalidated_string(),
            global_chat.unvalidated_text().into_unvalidated_string()
        );
        let super::super::UtrAlignmentEvidence::Global { plan } = global.alignment() else {
            panic!("the baseline is global");
        };
        let super::super::UtrAlignmentEvidence::TwoPass {
            first_pass,
            overlap_recoveries,
        } = result.alignment()
        else {
            panic!("an equivalent first pass retains two-pass evidence");
        };
        assert_eq!(first_pass, plan);
        assert!(overlap_recoveries.is_empty());

        let third = chat
            .lines()
            .iter()
            .filter_map(|line| match line {
                Line::Utterance(utterance) => Some(utterance),
                _ => None,
            })
            .nth(2)
            .expect("the untimed turn");
        let bullet = third
            .main
            .content
            .bullet
            .as_ref()
            .and_then(talkbank_model::BulletState::as_parsed)
            .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms));
        assert_eq!(
            bullet,
            Some((5000, 7000)),
            "projected where its words were heard"
        );
    }

    /// When two-pass creates equal or more FA groups than global, two-pass
    /// should be preferred (better backchannel placement).
    /// Guards: With grouping context and equal FA group counts, best-of-both keeps the two-pass result, whose evidence records the excluded overlap and its 1800-2200 recovery with no stale unmatched decision.
    /// Kind: policy
    /// Not a type: Selection compares runtime group and timed-utterance counts of two candidate documents; the `prefer_two_pass` boolean is the policy under test (a verdict enum is recorded as a finding).
    /// State: Three parsed utterances, a declared 60-second recording and fixed tokens, with exclusion density raised to MAX so pass 1 really excludes the backchannel.
    /// Concurrency: none
    #[test]
    fn test_grouping_keeps_two_pass_when_groups_equal_or_better() {
        let chat_text = "\
@UTF8
@Begin
@Languages:\teng
@Participants:\tPAR Participant, INV Investigator
@ID:\teng|test|PAR|||||Participant|||
@ID:\teng|test|INV|||||Investigator|||
@Media:\ttest, audio
*PAR:\tI went to the store yesterday .
*INV:\t+< mhm .
*PAR:\tand bought some groceries .
@End
";
        let parser = TreeSitterParser::new().unwrap();
        let mut chat =
            talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(chat_text))
                .expect("fixture parses without errors")
                .into_document();

        // "mhm" close to predecessor → two-pass windowed recovery succeeds.
        // Both strategies should create the same groups.
        let tokens = vec![
            AsrTimingToken {
                text: "I".into(),
                start_ms: 100,
                end_ms: 300,
            },
            AsrTimingToken {
                text: "went".into(),
                start_ms: 400,
                end_ms: 800,
            },
            AsrTimingToken {
                text: "to".into(),
                start_ms: 900,
                end_ms: 1100,
            },
            AsrTimingToken {
                text: "the".into(),
                start_ms: 1200,
                end_ms: 1400,
            },
            AsrTimingToken {
                text: "store".into(),
                start_ms: 1500,
                end_ms: 2000,
            },
            AsrTimingToken {
                text: "yesterday".into(),
                start_ms: 2300,
                end_ms: 3000,
            },
            AsrTimingToken {
                text: "mhm".into(),
                start_ms: 1800,
                end_ms: 2200,
            },
            AsrTimingToken {
                text: "and".into(),
                start_ms: 5000,
                end_ms: 5300,
            },
            AsrTimingToken {
                text: "bought".into(),
                start_ms: 5400,
                end_ms: 5800,
            },
            AsrTimingToken {
                text: "some".into(),
                start_ms: 5900,
                end_ms: 6200,
            },
            AsrTimingToken {
                text: "groceries".into(),
                start_ms: 6300,
                end_ms: 7000,
            },
        ];

        let strategy = TwoPassOverlapUtr::with_grouping_context(
            sixty_second_recording(),
            crate::options::FaEngineName::Wave2Vec.aggregation_target(),
        )
        .with_config(TwoPassConfig {
            max_exclusion_density: UtrOverlapDensityThreshold::MAX,
            ..TwoPassConfig::default()
        });
        let result = strategy.inject(
            &mut chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
        );

        // Two-pass should be kept (groups equal, better backchannel placement).
        assert_eq!(result.injected, 3, "two-pass should time all 3 utterances");
        assert_eq!(result.unmatched, 0);
        assert!(
            result.decisions().is_empty(),
            "a recovered overlap must not retain a pass-1 unmatched decision"
        );
        let super::super::UtrAlignmentEvidence::TwoPass {
            first_pass,
            overlap_recoveries,
        } = result.alignment()
        else {
            panic!("selected two-pass result must retain two-pass evidence")
        };
        assert!(matches!(
            first_pass.utterances[1],
            super::super::UtrUtteranceAlignmentEvidence::ExcludedMarkedOverlap {
                utterance_index: super::super::UtrUtteranceOrdinal(1),
                alignable_words: 1
            }
        ));
        assert_eq!(
            overlap_recoveries,
            &[super::super::UtrOverlapRecovery {
                utterance_index: super::super::UtrUtteranceOrdinal(1),
                start_ms: 1_800,
                end_ms: 2_200,
            }]
        );
    }
}
