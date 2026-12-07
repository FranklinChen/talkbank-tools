//! Utterance Timing Recovery (UTR): inject ASR-derived timing into untimed CHAT utterances.
//!
//! When a CHAT file has a mix of timed and untimed utterances, UTR uses ASR
//! output to recover utterance-level bullets for the untimed ones. This is a
//! pre-pass before forced alignment. Recovery may remain incomplete; FA consumes
//! admitted hints/search evidence and retains unavailable ranges explicitly.
//!
//! Algorithm:
//! 0. Partition the census into anchored regions (`regions`): the bullets the
//!    file already has bound both the utterances and the ASR onsets each
//!    region may match, and every step below runs once per region, within
//!    that region's own budget.
//! 1. Bind the region's participating utterance words and speaker identities
//!    to one source census. Adjacent different-speaker turns use a joint bounded
//!    singleton/speaker-run composition, preserving each turn's order and assigning
//!    each ASR word at most once within the region.
//! 2. A monotonic file's region retains the cheap O(n+m) fast path: if the words are a
//!    *uniquely embedded* exact monotonic subsequence of the region's tokens,
//!    use that directly.
//! 3. For that monotonic region, if the subsequence is missing or ambiguous, retain a
//!    Hirschberg selection separately from budgeted common-correspondence proof
//!    (`dp_align::CorrespondenceAnalysis::observe`, which runs
//!    `dp_align::align`). Interleaved files instead retain every optimum in a
//!    joint speaker-episode DAG, pruned only by a relation-bound feasible score;
//!    large literal canonical witnesses use packed LCS rows.
//! 4. Retain selection separately from correspondences common to every optimum
//!    of the declared order model. Only common endpoint proof permits a hint;
//!    a complete candidate hull can bound FA search without choosing a repeat,
//!    and interior-only proof bounds FA search between the neighbouring proved
//!    timings without becoming a hint.
//! 5. Set `utterance.main.content.bullet` from admitted tokens' timing hull
//!    (untimed only), intersected with retained non-overlap timing bounds.
//!    Already-timed utterances are left unchanged; exhausted hints are refused.
//!
//! The joint model permits disjoint adjacent-speaker-run interleavings, not arbitrary
//! transcript reordering or unrestricted multi-speaker overlap. Budget refusal
//! refuses its region only, and grants neither fallback timing authority nor an
//! assertion of lexical absence.

use talkbank_model::model::{ChatFile, Line, Utterance};

use batchalign_transform::decisions::{DecisionRecord, DecisionStrategy, LineIdx};

use batchalign_transform::dp_align::{self, MatchMode};
use dp_align::control::{Uninterrupted, WorkControl, uninterrupted};

use tracing::debug;

use super::coordinates::{FaWindow, FileMs, Recording, WindowFault};

use super::extraction::collect_fa_words;
use super::presence::RecordingPresence;

mod anchors;
#[cfg(test)]
mod character_unit_tests;
#[cfg(test)]
mod correspondence_tests;
mod evidence;
mod interior;
pub mod interleaving;
mod lexical;
pub mod overlap_markers;
mod pairing_sides;
#[cfg(test)]
pub(crate) mod region_tests;
mod regions;
mod search;
pub(in crate::chat_ops::fa) use self::search::{CorridorCeiling, CorridorFloor, SearchProvenance};
mod token_text;
mod two_pass;

pub use pairing_sides::{ProjectedPairing, ProjectionMismatch, RecognitionSide, TranscriptSide};
pub use token_text::{PreparedUtrTokens, UtrLexicalUnits};

pub use anchors::{
    AlignableWords, AnchorDisorder, AnchorIndex, AnchorLookup, UtteranceAnchors, WordAnchor,
};
use evidence::{CompletedGlobalUtr, UtrAsrTokenOrdinal, UtrProjectionSummary};
pub use evidence::{
    NonEmptyUtrWordMatches, PositiveUtrInterval, UtrAlignmentEvidence, UtrAlignmentPlan,
    UtrAlignmentStrategy, UtrAsrTokenAddress, UtrBudgetRefusal, UtrCorrespondenceRefusal,
    UtrInspectionMatches, UtrLexicalRelation, UtrOrderModel, UtrOverlapRecovery, UtrRegionSummary,
    UtrResult, UtrSearchBudget, UtrTimingProposal, UtrUtteranceAlignmentEvidence,
    UtrUtteranceOrdinal, UtrWordAddress, UtrWordMatch,
};
pub use lexical::{
    AdmittedUtrWordMatch, EndpointBoundUtrWordMatches, MissingUtrEndpoints,
    NonEmptyAdmittedUtrWordMatches,
};
pub use regions::{UtrRegionEdge, UtrRegionSpan};

/// Synthetic drift-class regression scenarios. Public entry point is
/// [`inject_utr_timing`]; the scenarios generate CHAT + ASR in-memory and
/// assert monotonicity / non-silent-strip invariants on the output. The
/// four long scenarios are retained opt-in assessments. A passing no-drift
/// assertion does not establish complete recovery: the printed summary also
/// records missing turns. Run the selected long deck explicitly, not the sweep.
#[cfg(test)]
mod drift_scenarios;

/// A provider ASR token or segment with timing, used as retained input for UTR.
///
/// This is intentionally a simple struct; it can be constructed from
/// any ASR response format (Python worker `AsrToken`, or any other source).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AsrTimingToken {
    /// Provider text, which may contain multiple words. UTR projects lexical
    /// words while retaining this token's original timing interval.
    pub text: String,
    /// Start time in milliseconds.
    pub start_ms: u64,
    /// End time in milliseconds.
    pub end_ms: u64,
}

/// Strategy trait for UTR injection.
///
/// Implementations determine how ASR tokens are aligned with CHAT utterances
/// to recover utterance-level timing bullets.
pub trait UtrStrategy: Send + Sync {
    /// Inject utterance-level timing from ASR tokens into untimed CHAT
    /// utterances. The tokens carry the lexical units both sides are matched
    /// in, so the transcript is projected the way the tokens were.
    fn inject(&self, chat_file: &mut ChatFile, asr_tokens: &PreparedUtrTokens) -> UtrResult;
    /// Interruptible work on a privately owned candidate document. A cancelled
    /// candidate must not be installed into the caller's source document.
    fn inject_controlled(
        &self,
        chat_file: &mut ChatFile,
        asr_tokens: &PreparedUtrTokens,
        control: &dyn WorkControl<Error = UtrCancelled>,
    ) -> Result<UtrResult, UtrCancelled>;
}

/// The correspondence and the timed recognizer tokens it was computed from.
#[derive(Debug)]
pub(crate) struct UtrObservation {
    result: UtrResult,
    tokens: PreparedUtrTokens,
    source: crate::chat_ops::fa::SourceIdentity,
}

/// Mutable UTR working copy, constructed only by cloning an admitted source.
pub(crate) struct UtrCandidate {
    file: ChatFile,
    source: crate::chat_ops::fa::SourceIdentity,
}

impl UtrCandidate {
    pub(crate) fn from_source(source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>) -> Self {
        Self {
            file: source.document().clone(),
            source: source.identity().clone(),
        }
    }
}

impl UtrObservation {
    pub(crate) const fn result(&self) -> &UtrResult {
        &self.result
    }

    pub(crate) fn anchors(&self) -> anchors::AnchorIndex {
        self.result.anchors.clone()
    }

    pub(crate) const fn tokens(&self) -> &PreparedUtrTokens {
        &self.tokens
    }

    pub(crate) fn belongs_to(&self, source: &crate::chat_ops::fa::SourceIdentity) -> bool {
        self.source.same_source(source)
    }
}

/// Run correspondence with the very token population retained in its result.
pub(crate) fn observe_controlled(
    strategy: &dyn UtrStrategy,
    mut candidate: UtrCandidate,
    tokens: PreparedUtrTokens,
    control: &dyn WorkControl<Error = UtrCancelled>,
) -> Result<UtrObservation, UtrCancelled> {
    let result = strategy.inject_controlled(&mut candidate.file, &tokens, control)?;
    Ok(UtrObservation {
        result,
        tokens,
        source: candidate.source,
    })
}

#[cfg(test)]
pub(crate) fn observe_spaced(
    source: &crate::chat_ops::fa::SourceBoundUtrInput<'_>,
    tokens: &[AsrTimingToken],
) -> UtrObservation {
    let tokens = PreparedUtrTokens::spaced(tokens);
    let mut candidate = UtrCandidate::from_source(source);
    let result = GlobalUtr.inject(&mut candidate.file, &tokens);
    UtrObservation {
        result,
        tokens,
        source: candidate.source,
    }
}

/// Cancellation is neither failed lexical evidence nor a budget refusal.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("utterance timing recovery cancelled")]
pub struct UtrCancelled;

/// Census-bound UTR strategy with one declared order model per file.
///
/// Retained bullets partition searches into anchored regions. Monotonic files
/// use unique embedding or budgeted common-correspondence proof; interleaved
/// files use the bounded joint speaker-episode DAG. Inspection selection never
/// substitutes for the complete correspondence evidence that admits timing.
pub struct GlobalUtr;

pub use two_pass::{
    CaMarkerPolicy, GroupingContext, TwoPassConfig, TwoPassOverlapUtr, UtrFuzzyThreshold,
    UtrMatchMode, UtrOverlapDensityThreshold,
};

/// Compatibility selector based on a CHAT file's explicit overlap markers.
///
/// Returns [`TwoPassOverlapUtr`] when any utterance has a `+<` lazy overlap
/// linker or CA overlap markers (⌊), [`GlobalUtr`] otherwise. When no overlap
/// utterances exist, pass 2 is a no-op, but we avoid the overhead entirely.
///
/// When `grouping_context` is provided, the two-pass strategy uses FA group
/// counts to detect and avoid the wider-window regression on non-English files.
/// The managed runner instead uses its explicitly resolved strategy; this helper
/// does not define that runner's default or change the global order model.
#[must_use]
pub fn select_strategy(
    chat_file: &ChatFile,
    grouping_context: Option<GroupingContext>,
) -> Box<dyn UtrStrategy> {
    let has_overlap = chat_file.lines().iter().any(|line| {
        if let Line::Utterance(utt) = line {
            // Check for +< linker (explicit overlap marker)
            if super::overlaps_previous_utterance(utt) {
                return true;
            }
            // Check for ⌊ CA overlap markers (bottom overlap = overlapping speaker)
            let info = overlap_markers::extract_overlap_info(&utt.main.content.content);
            info.has_bottom_overlap()
        } else {
            false
        }
    });
    if has_overlap {
        Box::new(TwoPassOverlapUtr {
            grouping_context,
            config: two_pass::TwoPassConfig::default(),
        })
    } else {
        Box::new(GlobalUtr)
    }
}

/// Pre-extracted utterance metadata used while planning one UTR pass.
#[derive(Debug, Clone)]
pub(super) struct UtrUtteranceInfo {
    /// The owned alignable words and their lexical units, admitted together:
    /// one unit per word, or per Han character for character matching.
    units: token_text::UtrChatUnits,
    /// Original source timing, not an independently maintained presence flag.
    retained_timing: Option<lexical::ObservedWordTiming>,
    /// Whether the utterance has a `+<` lazy overlap linker.
    pub(super) has_lazy_overlap: bool,
    /// Whether this utterance contains ⌊ (bottom overlap) markers,
    /// indicating it overlaps with a preceding utterance's ⌈ markers.
    pub(super) has_ca_overlap: bool,
    /// For utterances with ⌈ (top overlap begin): the proportional position
    /// of the first ⌈ among the utterance's alignable words (0.0-1.0).
    /// Used by pass 2 to narrow the backchannel recovery window.
    pub(super) overlap_onset_fraction: Option<f64>,
    /// Speaker code for cross-utterance matching.
    pub(super) speaker: String,
    /// Whether the utterance is speech in the recording. One that is not has
    /// no words here and no retained timing, and is neither matched nor
    /// counted unmatched: it is not recovery's to time.
    pub(super) presence: RecordingPresence,
    /// Indices of bottom overlap regions (for index-aware matching with
    /// predecessor tops). `None` = unindexed, `Some(n)` = indexed.
    pub(super) bottom_indices: Vec<Option<talkbank_model::model::OverlapIndex>>,
    /// Per-top-region onset fractions with their indices (for index-aware
    /// predecessor lookup).
    pub(super) top_onsets: Vec<(Option<talkbank_model::model::OverlapIndex>, f64)>,
}

/// Inject utterance-level timing from ASR tokens into untimed CHAT utterances.
///
/// Backward-compatible entry point that delegates to [`GlobalUtr`]. New callers
/// should prefer [`select_strategy`] to automatically choose the best strategy.
pub fn inject_utr_timing(chat_file: &mut ChatFile, asr_tokens: &PreparedUtrTokens) -> UtrResult {
    GlobalUtr.inject(chat_file, asr_tokens)
}

impl UtrStrategy for GlobalUtr {
    /// Global single-pass UTR: flatten all words, align once, assign bullets.
    ///
    /// Attempts a cheap exact-subsequence fast path first. Falls back to a
    /// single global Hirschberg DP alignment when the fast path is ambiguous.
    fn inject(&self, chat_file: &mut ChatFile, asr_tokens: &PreparedUtrTokens) -> UtrResult {
        run_global_utr(
            chat_file,
            asr_tokens,
            GlobalUtrParticipation::AllUtterances,
            MatchMode::CaseInsensitive,
        )
    }
    fn inject_controlled(
        &self,
        chat_file: &mut ChatFile,
        asr_tokens: &PreparedUtrTokens,
        control: &dyn WorkControl<Error = UtrCancelled>,
    ) -> Result<UtrResult, UtrCancelled> {
        run_global_utr_controlled(
            chat_file,
            asr_tokens,
            GlobalUtrParticipation::AllUtterances,
            MatchMode::CaseInsensitive,
            control,
        )
    }
}

/// [`inject_utr_timing`] over space-delimited tokens, for tests.
#[cfg(test)]
pub(crate) fn inject_spaced(chat_file: &mut ChatFile, asr_tokens: &[AsrTimingToken]) -> UtrResult {
    inject_utr_timing(chat_file, &PreparedUtrTokens::spaced(asr_tokens))
}

/// Which utterances participate in the global UTR alignment payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobalUtrParticipation {
    /// Include every utterance in document order.
    AllUtterances,
    /// Exclude marked overlap utterances for later local recovery.
    ExcludeMarkedOverlap,
}

/// Recompute global UTR word-to-token evidence without changing CHAT timing.
///
/// This is the offline replay seam used by evaluation tools. It runs the same
/// planner production UTR consumes, but it returns the plan without applying
/// any bullet projection.
#[must_use]
pub fn observe_global_utr_alignment(
    chat_file: &ChatFile,
    asr_tokens: &PreparedUtrTokens,
    match_mode: UtrMatchMode,
    participation: GlobalUtrParticipation,
) -> UtrAlignmentPlan {
    plan_global_utr_alignment(
        chat_file,
        asr_tokens,
        match_mode.to_dp_match_mode(),
        participation,
    )
}

/// Core global UTR implementation shared by [`GlobalUtr`] and the first pass
/// of [`TwoPassOverlapUtr`].
///
/// Under [`GlobalUtrParticipation::ExcludeMarkedOverlap`], `+<` utterances are
/// excluded from the flattened word sequence (their words do not participate
/// in the global DP) but are still counted as unmatched. Pass 2 of the
/// two-pass strategy handles them separately.
pub(super) fn run_global_utr(
    chat_file: &mut ChatFile,
    asr_tokens: &PreparedUtrTokens,
    participation: GlobalUtrParticipation,
    dp_match_mode: MatchMode,
) -> UtrResult {
    uninterrupted(run_global_utr_controlled(
        chat_file,
        asr_tokens,
        participation,
        dp_match_mode,
        &Uninterrupted,
    ))
}

pub(super) fn run_global_utr_controlled<C: WorkControl + ?Sized>(
    chat_file: &mut ChatFile,
    asr_tokens: &PreparedUtrTokens,
    participation: GlobalUtrParticipation,
    dp_match_mode: MatchMode,
    control: &C,
) -> Result<UtrResult, C::Error> {
    control.check()?;
    let input = GlobalUtrInput::observe(chat_file, asr_tokens);
    Ok(input
        .run(participation, dp_match_mode, control)?
        .into_global())
}

/// One exclusive destination for each addressed main tier in the census.
struct GlobalUtrDestination<'source> {
    utterance: &'source mut Utterance,
    line: LineIdx,
}

/// The observations and exact destinations come from one traversal. The
/// destination borrows prevent structural edits until both passes finish.
struct GlobalUtrSource<'source> {
    census: Vec<UtrUtteranceInfo>,
    destinations: Vec<GlobalUtrDestination<'source>>,
}

struct GlobalUtrInput<'source, 'tokens> {
    source: GlobalUtrSource<'source>,
    tokens: &'tokens PreparedUtrTokens,
}

impl<'source, 'tokens> GlobalUtrInput<'source, 'tokens> {
    fn observe(source: &'source mut ChatFile, tokens: &'tokens PreparedUtrTokens) -> Self {
        let (census, destinations) = source
            .lines_mut()
            .as_mut_slice()
            .iter_mut()
            .enumerate()
            .filter_map(|(line, row)| {
                let Line::Utterance(utterance) = row else {
                    return None;
                };
                let info = observe_utr_utterance(utterance, tokens.units());
                Some((
                    info,
                    GlobalUtrDestination {
                        utterance,
                        line: LineIdx::new(line),
                    },
                ))
            })
            .unzip();
        Self {
            source: GlobalUtrSource {
                census,
                destinations,
            },
            tokens,
        }
    }

    fn run<C: WorkControl + ?Sized>(
        self,
        participation: GlobalUtrParticipation,
        match_mode: MatchMode,
        control: &C,
    ) -> Result<GlobalUtrRun<'source>, C::Error> {
        control.check()?;
        if self.tokens.tokens().is_empty() {
            return Ok(GlobalUtrRun::Empty(self.without_recognition(participation)));
        }
        let prepared =
            PreparedGlobalUtr::plan_controlled(self, participation, match_mode, control)?;
        control.check()?;
        Ok(GlobalUtrRun::Projected(prepared.project()))
    }

    fn without_recognition(self, participation: GlobalUtrParticipation) -> EmptyGlobalUtr {
        let census = &self.source.census;
        // Nothing can match, but retain the per-utterance evidence of this pass.
        let lexical = lexical::UtrLexicalStream::from_tokens(self.tokens);
        let plan = UtrAlignmentPlan::assemble(
            UtrOrderModel::of(census, participation),
            regions::AnchorChain::of(census)
                .partition()
                .iter()
                .map(|region| {
                    build_alignment_plan(
                        UtrAlignmentStrategy::GlobalDp,
                        &[],
                        &lexical,
                        UtrMatchSelection {
                            selected: Ok(Vec::new()),
                            admission: CorrespondenceProof::Complete(
                                ReconciledCommonMatches::empty(),
                            ),
                            per_utterance: region
                                .searched(census)
                                .map(|_| UtteranceSelection::UNSEARCHED),
                        },
                        participation,
                    )
                }),
        );
        let (skipped, unmatched) =
            census.iter().fold((0, 0), |(skipped, unmatched), info| {
                match (info.presence, info.retained_timing) {
                    (RecordingPresence::InRecording, Some(_)) => (skipped + 1, unmatched),
                    (RecordingPresence::InRecording, None) => (skipped, unmatched + 1),
                    (RecordingPresence::NotInRecording(_), _) => (skipped, unmatched),
                }
            });
        EmptyGlobalUtr(CompletedGlobalUtr {
            plan,
            summary: UtrProjectionSummary {
                injected: 0,
                skipped,
                unmatched,
                decisions: Vec::new(),
                anchors: AnchorIndex::not_observed(),
            },
        })
    }
}

/// The plan owns the source proof and observations, independent of raw tokens.
struct PreparedGlobalUtr<'source> {
    source: GlobalUtrSource<'source>,
    plan: UtrAlignmentPlan,
    anchors: AnchorIndex,
    following_starts: Vec<FollowingStarts>,
    /// The anchors that bound hints: floors and ceilings come only from these.
    chain: regions::ProjectionAnchors,
}

/// The same source census after projection, including any written UTR hints.
struct ProjectedGlobalUtr<'source> {
    source: GlobalUtrSource<'source>,
    result: CompletedGlobalUtr,
}

/// Empty recognition retains its global evidence but offers no destinations
/// or token claims to local recovery.
struct EmptyGlobalUtr(CompletedGlobalUtr);

impl EmptyGlobalUtr {
    fn finish_two_pass(self) -> UtrResult {
        self.0.into_two_pass(Vec::new())
    }
}

enum GlobalUtrRun<'source> {
    Empty(EmptyGlobalUtr),
    Projected(ProjectedGlobalUtr<'source>),
}

impl GlobalUtrRun<'_> {
    fn into_global(self) -> UtrResult {
        match self {
            Self::Empty(empty) => empty.0.into_global(),
            Self::Projected(projected) => projected.result.into_global(),
        }
    }
}

/// The nearest retained non-overlap start after one utterance, under both
/// order models. The pass's order model chooses which one bounds its hints:
/// a monotonic pass is bounded by any following turn, an interleaved one
/// only by the same speaker's.
#[derive(Debug, Clone, Copy)]
struct FollowingStarts {
    document: Option<u64>,
    same_speaker: Option<u64>,
}

impl FollowingStarts {
    const fn under(self, order: UtrOrderModel) -> Option<u64> {
        match order {
            UtrOrderModel::Interleaved => self.same_speaker,
            UtrOrderModel::Monotonic => self.document,
        }
    }
}

impl UtrOrderModel {
    /// The census's order model: interleaved when two adjacent
    /// participating turns belong to different speakers. The one owner of
    /// that rule for planning and projection alike.
    fn of(census: &[UtrUtteranceInfo], participation: GlobalUtrParticipation) -> Self {
        let interleaves = census.windows(2).any(|pair| {
            pair[0].speaker != pair[1].speaker
                && !pair[0].excluded_from(participation)
                && !pair[1].excluded_from(participation)
        });
        if interleaves {
            Self::Interleaved
        } else {
            Self::Monotonic
        }
    }
}

/// Geometry for a non-overlap hint, admitted from retained source boundaries.
/// Exhaustion is a state, never a fabricated positive interval.
enum UtrTimingCorridor {
    Open { floor_end_ms: u64 },
    Bounded(PositiveUtrInterval),
    Exhausted,
}

impl UtrTimingCorridor {
    fn admit(floor_end_ms: u64, ceiling_start_ms: Option<u64>) -> Self {
        match ceiling_start_ms {
            None => Self::Open { floor_end_ms },
            Some(ceiling) => match PositiveUtrInterval::admit(floor_end_ms, ceiling) {
                Some(interval) => Self::Bounded(interval),
                None => Self::Exhausted,
            },
        }
    }

    /// Fit `proposal` into the corridor, saying whether it was cropped.
    fn fit(self, proposal: PositiveUtrInterval) -> CorridorFit {
        let kept = match self {
            Self::Open { floor_end_ms } => proposal.after(floor_end_ms),
            Self::Bounded(corridor) => PositiveUtrInterval::admit(
                proposal.start_ms().max(corridor.start_ms()),
                proposal.end_ms().min(corridor.end_ms()),
            ),
            Self::Exhausted => None,
        };
        match kept {
            None => CorridorFit::Exhausted,
            Some(kept) if kept == proposal => CorridorFit::Within(kept),
            Some(kept) => CorridorFit::Cropped {
                kept,
                proposed: proposal,
            },
        }
    }

    /// The fitted interval, if any: for the property test of the geometry.
    #[cfg(test)]
    fn intersect(self, proposal: PositiveUtrInterval) -> Option<PositiveUtrInterval> {
        match self.fit(proposal) {
            CorridorFit::Within(kept) | CorridorFit::Cropped { kept, .. } => Some(kept),
            CorridorFit::Exhausted => None,
        }
    }
}

/// What fitting a hint into its corridor did: kept it whole, cropped it
/// (recorded, so a narrowed hint is never silent), or left nothing.
enum CorridorFit {
    /// The hint lies inside the corridor.
    Within(PositiveUtrInterval),
    /// The hint was narrowed to the corridor.
    Cropped {
        /// What was kept.
        kept: PositiveUtrInterval,
        /// What correspondence proposed.
        proposed: PositiveUtrInterval,
    },
    /// Nothing of the hint lies inside the corridor.
    Exhausted,
}

impl<'a> PreparedGlobalUtr<'a> {
    fn plan_controlled<C: WorkControl + ?Sized>(
        input: GlobalUtrInput<'a, '_>,
        participation: GlobalUtrParticipation,
        match_mode: MatchMode,
        control: &C,
    ) -> Result<Self, C::Error> {
        let census = &input.source.census;
        let PlannedGlobalSearch { plan, chain } = plan_global_utr_alignment_for(
            census,
            input.tokens,
            match_mode,
            participation,
            control,
        )?;
        let anchors = AnchorIndex::from_plan(&plan);
        let mut following_starts = vec![
            FollowingStarts {
                document: None,
                same_speaker: None,
            };
            census.len()
        ];
        let chain = chain.into_projection();
        let mut ceiling: Option<u64> = None;
        let mut speaker_ceilings = std::collections::BTreeMap::<&str, u64>::new();
        for ordinal in (0..census.len()).rev() {
            let info = &census[ordinal];
            following_starts[ordinal] = FollowingStarts {
                document: ceiling,
                same_speaker: speaker_ceilings.get(info.speaker.as_str()).copied(),
            };
            // Only a chain anchor bounds: its start never contradicts the
            // chain's other starts.
            if let Some(anchor) = chain.at(ordinal) {
                ceiling =
                    Some(ceiling.map_or(anchor.start_ms, |previous| previous.min(anchor.start_ms)));
                speaker_ceilings
                    .entry(info.speaker.as_str())
                    .and_modify(|previous| *previous = (*previous).min(anchor.start_ms))
                    .or_insert(anchor.start_ms);
            }
        }
        Ok(Self {
            source: input.source,
            plan,
            anchors,
            following_starts,
            chain,
        })
    }

    /// Consume exactly the source-bound pass; raw tokens are no longer present.
    fn project(self) -> ProjectedGlobalUtr<'a> {
        let Self {
            mut source,
            plan,
            anchors,
            following_starts,
            chain,
        } = self;
        let mut summary = UtrProjectionSummary {
            injected: 0,
            skipped: 0,
            unmatched: 0,
            decisions: Vec::new(),
            anchors,
        };

        // Both floors are kept; the pass's order model chooses the one that
        // bounds each hint. A written hint updates only its own census row.
        let mut document_floor_ms = 0;
        let mut speaker_floors = std::collections::BTreeMap::<&str, u64>::new();
        let order = plan.strategy;
        for (utt_idx, ((info, destination), evidence)) in source
            .census
            .iter_mut()
            .zip(&mut source.destinations)
            .zip(&plan.utterances)
            .enumerate()
        {
            let decision = |strategy, reason, needs_review| DecisionRecord {
                line_idx: destination.line,
                speaker: info.speaker.clone(),
                strategy: DecisionStrategy::Utr(strategy),
                reason,
                needs_review,
            };
            // Not in the recording: not recovery's to time, so neither
            // counted (skipped, injected or unmatched) nor reviewed, whatever
            // its evidence says (an overlap-marked note is "excluded" in a
            // two-pass first pass).
            match info.presence {
                RecordingPresence::InRecording => {}
                RecordingPresence::NotInRecording(_) => continue,
            }
            let speaker_floor_ms = speaker_floors
                .get(info.speaker.as_str())
                .copied()
                .unwrap_or(0);
            let floor_end_ms = match order {
                UtrOrderModel::Interleaved => speaker_floor_ms,
                UtrOrderModel::Monotonic => document_floor_ms,
            };
            let ceiling_start_ms = following_starts[utt_idx].under(order);
            let overlaps = info.has_lazy_overlap || info.has_ca_overlap;
            if info.retained_timing.is_some() {
                summary.skipped += 1;
                // Only a chain anchor raises the floor; a timed utterance out
                // of the chain keeps its timing and bounds nothing.
                if let Some(anchor) = chain.at(utt_idx) {
                    document_floor_ms = document_floor_ms.max(anchor.end_ms);
                    speaker_floors
                        .insert(info.speaker.as_str(), speaker_floor_ms.max(anchor.end_ms));
                }
                continue;
            }
            match evidence {
                UtrUtteranceAlignmentEvidence::Matched {
                    proposal: UtrTimingProposal::Positive { interval },
                    admitted_matches: matches,
                    alignable_words,
                    ..
                } => {
                    let fit = if overlaps {
                        CorridorFit::Within(*interval)
                    } else {
                        UtrTimingCorridor::admit(floor_end_ms, ceiling_start_ms).fit(*interval)
                    };
                    let projected = match fit {
                        CorridorFit::Within(kept) => Some(kept),
                        CorridorFit::Cropped { kept, proposed } => {
                            summary.decisions.push(decision(
                                batchalign_transform::decisions::UtrStrategy::ProjectionCropped,
                                format!(
                                    "words={alignable_words} proposed_ms=[{},{}] \
                                     kept_ms=[{},{}] floor_end_ms={floor_end_ms} \
                                     ceiling_start_ms={:?}",
                                    proposed.start_ms(),
                                    proposed.end_ms(),
                                    kept.start_ms(),
                                    kept.end_ms(),
                                    ceiling_start_ms,
                                ),
                                true,
                            ));
                            Some(kept)
                        }
                        CorridorFit::Exhausted => None,
                    };
                    if let Some(projected) = projected {
                        destination.utterance.edit_tiers().main.content.bullet =
                            Some(projected.into_hint().into());
                        info.retained_timing = Some(lexical::ObservedWordTiming {
                            start_ms: projected.start_ms(),
                            end_ms: projected.end_ms(),
                        });
                        summary.injected += 1;
                        if !overlaps {
                            document_floor_ms = document_floor_ms.max(projected.end_ms());
                            speaker_floors.insert(
                                info.speaker.as_str(),
                                speaker_floor_ms.max(projected.end_ms()),
                            );
                        }
                    } else {
                        summary.unmatched += 1;
                        let (min_asr, max_asr) = matches.token_extent();
                        summary.decisions.push(decision(
                            batchalign_transform::decisions::UtrStrategy::ProjectionExhausted,
                            format!(
                                "words={alignable_words} asr_range=[{},{}] \
                                 start_ms={} end_ms={} floor_end_ms={floor_end_ms} \
                                 ceiling_start_ms={:?} \
                                 reason=monotonic_projection_exhausted",
                                min_asr.index(),
                                max_asr.index(),
                                interval.start_ms(),
                                interval.end_ms(),
                                ceiling_start_ms,
                            ),
                            true,
                        ));
                    }
                }
                UtrUtteranceAlignmentEvidence::Matched {
                    proposal: UtrTimingProposal::NonPositive { start_ms, end_ms },
                    admitted_matches: matches,
                    alignable_words,
                    ..
                } => {
                    // A zero- or negative-duration span, produced by Whisper for
                    // very short words (single 20ms frame backchannels like "mhm",
                    // "yeah"). Creating a •T_T• utterance bullet would be actively
                    // harmful: the FA postprocess bounds word timings to the
                    // utterance range, clamping every word timing to the empty
                    // [T,T] interval and dropping them, so the zero-duration
                    // bullet then perpetuates across every subsequent `align`
                    // re-run. Leave the utterance untimed; FA will assign a valid
                    // bullet from the word-level forced alignment instead.
                    summary.unmatched += 1;
                    let (min_asr, max_asr) = matches.token_extent();
                    summary.decisions.push(decision(
                        batchalign_transform::decisions::UtrStrategy::ZeroDurationSkipped,
                        format!(
                            "words={alignable_words} asr_range=[{},{}] \
                             start_ms={start_ms} end_ms={end_ms} \
                             reason=zero_or_negative_duration",
                            min_asr.index(),
                            max_asr.index()
                        ),
                        false,
                    ));
                }
                UtrUtteranceAlignmentEvidence::InteriorOnly {
                    alignable_words,
                    missing_endpoints,
                    ..
                } => {
                    summary.unmatched += 1;
                    // A bounded search window, when the proof yields one, is
                    // forced alignment's to use; it is never a hint.
                    let search = match plan.search_envelopes.get(utt_idx) {
                        Some(Some(_)) => "bounded_search_window",
                        Some(None) | None => "no_search_window",
                    };
                    summary.decisions.push(decision(
                        batchalign_transform::decisions::UtrStrategy::IncompleteBoundary,
                        format!(
                            "words={alignable_words} missing_endpoints={missing_endpoints:?} \
                             interior_anchors_retained {search}"
                        ),
                        true,
                    ));
                }
                UtrUtteranceAlignmentEvidence::SelectedOnly {
                    alignable_words,
                    reason,
                    ..
                }
                | UtrUtteranceAlignmentEvidence::Refused {
                    alignable_words,
                    reason,
                    ..
                } => {
                    summary.unmatched += 1;
                    let (strategy, reason) = match reason {
                        UtrCorrespondenceRefusal::Ambiguous => (
                            batchalign_transform::decisions::UtrStrategy::AmbiguousCorrespondence,
                            "ambiguous".to_owned(),
                        ),
                        UtrCorrespondenceRefusal::BudgetExhausted(refusal) => (
                            batchalign_transform::decisions::UtrStrategy::CorrespondenceBudgetExhausted,
                            format!(
                                "budget_exhausted budget={:?} region=[{}]",
                                refusal.budget(),
                                refusal.region().describe()
                            ),
                        ),
                        UtrCorrespondenceRefusal::Inconsistent(inconsistency) => (
                            batchalign_transform::decisions::UtrStrategy::CorrespondenceSearchInconsistent,
                            format!(
                                "search_inconsistent inconsistency={:?} region=[{}]",
                                inconsistency.inconsistency,
                                inconsistency.region().describe()
                            ),
                        ),
                    };
                    summary.decisions.push(decision(
                        strategy,
                        format!(
                            "words={alignable_words} reason={reason} no_admitted_correspondence"
                        ),
                        true,
                    ));
                }
                UtrUtteranceAlignmentEvidence::RetainedUnsearched { .. } => {
                    // Only built for an utterance with retained timing, which
                    // the retained-timing branch above has already counted
                    // and kept. Reaching here means the census and the plan
                    // disagree about that timing; the utterance stays as it
                    // is and is counted unmatched rather than guessed at.
                    summary.unmatched += 1;
                    tracing::error!(
                        utterance = utt_idx,
                        "UTR plan marks an untimed utterance as retained; left untimed"
                    );
                }
                UtrUtteranceAlignmentEvidence::Uninspected {
                    alignable_words,
                    inspection_refusal,
                    ..
                } => {
                    summary.unmatched += 1;
                    summary.decisions.push(decision(
                        batchalign_transform::decisions::UtrStrategy::InspectionBudgetExhausted,
                        format!("words={alignable_words} inspection_budget={inspection_refusal:?} no_admitted_correspondence; lexical_absence_not_established"), true));
                }
                UtrUtteranceAlignmentEvidence::Unmatched {
                    alignable_words, ..
                }
                | UtrUtteranceAlignmentEvidence::ExcludedMarkedOverlap {
                    alignable_words, ..
                } => {
                    // `+<` utterances skipped in pass 1 count as unmatched here;
                    // the two-pass caller handles them in pass 2.
                    summary.unmatched += 1;
                    summary.decisions.push(decision(
                        batchalign_transform::decisions::UtrStrategy::Unmatched,
                        format!("words={alignable_words} no_asr_match"),
                        true,
                    ));
                }
                UtrUtteranceAlignmentEvidence::NoAlignableWords { .. } => {
                    summary.unmatched += 1;
                    summary.decisions.push(decision(
                        batchalign_transform::decisions::UtrStrategy::Unmatched,
                        "words=0 no_asr_match".to_string(),
                        true,
                    ));
                }
            }
        }
        ProjectedGlobalUtr {
            source,
            result: CompletedGlobalUtr { plan, summary },
        }
    }
}

/// Extract alignable words, bullet presence, `+<` linker status, and CA
/// overlap marker info for every utterance in the order UTR sees them.
impl UtrUtteranceInfo {
    /// The word population owned by this utterance's unit projection.
    pub(super) fn words(&self) -> &[String] {
        self.units.words()
    }

    /// Whether a global pass with this participation leaves the utterance
    /// out of its flattened word sequence: the one owner of that rule, used
    /// both to build the payload and to label the evidence.
    fn excluded_from(&self, participation: GlobalUtrParticipation) -> bool {
        participation == GlobalUtrParticipation::ExcludeMarkedOverlap && self.is_marked_overlap()
    }

    /// Whether this is a marked overlap recovery may handle on its own: speech
    /// with a `+<` linker or a bottom CA overlap. An utterance not in the
    /// recording never is, whatever it is marked with.
    pub(super) const fn is_marked_overlap(&self) -> bool {
        match self.presence {
            RecordingPresence::NotInRecording(_) => false,
            RecordingPresence::InRecording => self.has_lazy_overlap || self.has_ca_overlap,
        }
    }
}

/// The census of one pass: every utterance's words, and their lexical units
/// in `units`, the projection the pass's tokens were prepared with.
pub(super) fn collect_utr_utterance_info(
    chat_file: &ChatFile,
    units: UtrLexicalUnits,
) -> Vec<UtrUtteranceInfo> {
    chat_file
        .lines()
        .iter()
        .filter_map(|line| match line {
            Line::Utterance(utterance) => Some(observe_utr_utterance(utterance, units)),
            _ => None,
        })
        .collect()
}

fn observe_utr_utterance(
    utt: &talkbank_model::model::Utterance,
    units: UtrLexicalUnits,
) -> UtrUtteranceInfo {
    let presence = RecordingPresence::of(utt);
    // Off-record rows keep their ordinals but supply no words or timing.
    let mut words = Vec::new();
    let retained_timing = match presence {
        RecordingPresence::NotInRecording(_) => None,
        RecordingPresence::InRecording => {
            collect_fa_words(&utt.main.content.content, &mut words);
            utt.main
                .content
                .bullet
                .as_ref()
                .and_then(talkbank_model::BulletState::as_parsed)
                .map(|bullet| lexical::ObservedWordTiming {
                    start_ms: bullet.timing.start_ms,
                    end_ms: bullet.timing.end_ms,
                })
        }
    };
    let has_lazy_overlap = super::overlaps_previous_utterance(utt);
    let overlap_info = overlap_markers::extract_overlap_info(&utt.main.content.content);

    // Collect bottom region indices for index-aware matching.
    let bottom_indices: Vec<_> = overlap_info
        .regions
        .iter()
        .filter(|r| {
            r.kind == talkbank_model::alignment::helpers::OverlapRegionKind::Bottom && r.has_begin()
        })
        .map(|r| r.index)
        .collect();

    // Collect per-top-region onset fractions with their indices.
    let top_onsets: Vec<_> = overlap_info
        .regions
        .iter()
        .filter(|r| {
            r.kind == talkbank_model::alignment::helpers::OverlapRegionKind::Top && r.has_begin()
        })
        .filter_map(|r| {
            let word_pos = r.begin_at_word?;
            if overlap_info.total_words == 0 {
                return None;
            }
            let fraction = word_pos as f64 / overlap_info.total_words as f64;
            Some((r.index, fraction))
        })
        .collect();

    UtrUtteranceInfo {
        units: units.project_words(words),
        retained_timing,
        presence,
        has_lazy_overlap,
        has_ca_overlap: overlap_info.has_bottom_overlap(),
        overlap_onset_fraction: overlap_info.top_onset_fraction(),
        speaker: utt.main.speaker.to_string(),
        bottom_indices,
        top_onsets,
    }
}

/// Plan the per-utterance ASR token ranges for one UTR pass.
///
/// This first tries the cheap exact-subsequence fast path. If every transcript
/// word appears in ASR order *and* that embedding is unique, UTR can avoid DP.
/// Any missing word or repeated-token ambiguity falls back to the global
/// Hirschberg alignment.
pub(super) fn plan_global_utr_alignment(
    chat_file: &ChatFile,
    asr_tokens: &PreparedUtrTokens,
    dp_match_mode: MatchMode,
    participation: GlobalUtrParticipation,
) -> UtrAlignmentPlan {
    let utt_infos = collect_utr_utterance_info(chat_file, asr_tokens.units());
    uninterrupted(plan_global_utr_alignment_for(
        &utt_infos,
        asr_tokens,
        dp_match_mode,
        participation,
        &Uninterrupted,
    ))
    .plan
}

/// The alignment observations and the exact anchor chain that bounded them.
struct PlannedGlobalSearch {
    plan: UtrAlignmentPlan,
    chain: regions::AnchorChain,
}

/// Plan against utterance information already collected, so a caller that
/// also projects the plan uses ONE census for both and the plan's utterance
/// population is the projection's by construction.
///
/// The census is partitioned into anchored regions and each region is
/// planned on its own, within its own budget (see `regions`).
fn plan_global_utr_alignment_for<C: WorkControl + ?Sized>(
    utt_infos: &[UtrUtteranceInfo],
    asr_tokens: &PreparedUtrTokens,
    dp_match_mode: MatchMode,
    participation: GlobalUtrParticipation,
    control: &C,
) -> Result<PlannedGlobalSearch, C::Error> {
    control.check()?;
    let order = UtrOrderModel::of(utt_infos, participation);
    let chain = regions::AnchorChain::of(utt_infos);
    let regions = chain.partition();
    let plan = |region: &regions::UtrRegion, contested: &ContestedTokens| {
        let lexical = lexical::UtrLexicalStream::within_region(asr_tokens, region);
        plan_region(
            order,
            region.searched(utt_infos),
            &lexical,
            dp_match_mode,
            participation,
            contested,
            control,
        )
    };
    let uncontested = ContestedTokens::none();
    let first: Vec<_> = regions
        .iter()
        .map(|region| plan(region, &uncontested))
        .collect::<Result<_, _>>()?;
    // Neighbouring regions share the anchor between them: tokens inside its
    // span are in both windows. A token claimed by owned words of both is
    // one the regional search cannot assign, so the regions that claimed it
    // are planned again with that claim withdrawn. Rare, and only those
    // regions pay for it.
    let contested = ContestedTokens::between(&first);
    let plans = if contested.is_empty() {
        first
    } else {
        regions
            .iter()
            .zip(first)
            .map(|(region, local)| {
                if contested.touches(&local) {
                    plan(region, &contested)
                } else {
                    Ok(local)
                }
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok(PlannedGlobalSearch {
        plan: UtrAlignmentPlan::assemble(order, plans),
        chain,
    })
}

/// Provider tokens whose correspondence the regional decomposition cannot
/// assign: admitted by owned words of two different regions.
///
/// Regions partition the transcript, but neighbouring regions' ASR windows
/// overlap on the anchor between them. In an interleaved file an untimed turn
/// before the anchor (in one region) and one after it (in the next) may each
/// claim the same token inside the anchor's span, and each region's claim is
/// common to every optimum of ITS problem only. Which claim the whole file
/// would admit, if either, the decomposition cannot say, so neither is
/// admitted: both utterances keep their other evidence, and each region
/// records the claims it withdrew. Within a region a token is claimed at most
/// once already.
struct ContestedTokens(std::collections::BTreeSet<UtrAsrTokenOrdinal>);

impl ContestedTokens {
    /// No token is contested: the first planning pass.
    const fn none() -> Self {
        Self(std::collections::BTreeSet::new())
    }

    /// The tokens two or more of `plans` claim with their owned words.
    fn between(plans: &[evidence::LocalRegionPlan<'_>]) -> Self {
        let mut claimed_by = std::collections::BTreeMap::<UtrAsrTokenOrdinal, usize>::new();
        let mut contested = std::collections::BTreeSet::new();
        for (region, plan) in plans.iter().enumerate() {
            for token in plan.owned_claims() {
                match claimed_by.insert(token, region) {
                    Some(other) if other != region => {
                        contested.insert(token);
                    }
                    Some(_) | None => {}
                }
            }
        }
        Self(contested)
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn contains(&self, token: UtrAsrTokenOrdinal) -> bool {
        self.0.contains(&token)
    }

    /// Whether `plan`'s owned words claim any contested token.
    fn touches(&self, plan: &evidence::LocalRegionPlan<'_>) -> bool {
        plan.owned_claims().any(|token| self.contains(token))
    }
}

/// Plan one region's searched census (owned utterances and trailing context)
/// against the region's tokens, in the region's local numbering.
///
/// The order model is the file's: an interleaved file's regions all use the
/// joint composition (on a single-speaker region it admits exactly the
/// monotonic orders), so regions bound the work without changing the model.
/// A region with no tokens matches nothing under either model.
fn plan_region<'c, C: WorkControl + ?Sized>(
    order: UtrOrderModel,
    searched: regions::SearchedCensus<'c>,
    lexical: &lexical::UtrLexicalStream<'_>,
    dp_match_mode: MatchMode,
    participation: GlobalUtrParticipation,
    contested: &ContestedTokens,
    control: &C,
) -> Result<evidence::LocalRegionPlan<'c>, C::Error> {
    control.check()?;
    match order {
        UtrOrderModel::Interleaved if !lexical.is_empty() => {
            return lexical.plan_interleaving(
                searched,
                dp_match_mode,
                participation,
                contested,
                control,
            );
        }
        UtrOrderModel::Interleaved | UtrOrderModel::Monotonic => {}
    }
    let payload: Vec<_> = searched
        .infos()
        .iter()
        .enumerate()
        .filter(|(_, info)| !info.excluded_from(participation))
        .flat_map(|(utterance_index, info)| {
            UtrPayloadWord::of_utterance(UtrUtteranceOrdinal(utterance_index), info)
        })
        .collect();
    plan_utr_alignment_controlled(
        &payload,
        lexical,
        searched,
        dp_match_mode,
        participation,
        contested,
        control,
    )
}

/// One lexical unit of the alignment payload, addressed in the census.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UtrPayloadWord {
    text: String,
    address: UtrWordAddress,
}

impl UtrPayloadWord {
    /// An utterance's units, addressed: the one route from the census into
    /// a payload.
    fn of_utterance(
        utterance_index: UtrUtteranceOrdinal,
        info: &UtrUtteranceInfo,
    ) -> impl Iterator<Item = Self> + '_ {
        Self::of_units(utterance_index, &info.units)
    }

    /// The same, from an utterance's units alone.
    fn of_units(
        utterance_index: UtrUtteranceOrdinal,
        units: &token_text::UtrChatUnits,
    ) -> impl Iterator<Item = Self> + '_ {
        units.iter().map(move |(unit_index, text, of_word)| Self {
            text: text.to_owned(),
            address: UtrWordAddress {
                utterance_index,
                unit_index,
                of_word,
            },
        })
    }
}

#[cfg(test)]
fn plan_utr_alignment<'c>(
    payload: &[UtrPayloadWord],
    lexical: &lexical::UtrLexicalStream<'_>,
    searched: regions::SearchedCensus<'c>,
    dp_match_mode: MatchMode,
    participation: GlobalUtrParticipation,
    contested: &ContestedTokens,
) -> evidence::LocalRegionPlan<'c> {
    uninterrupted(plan_utr_alignment_controlled(
        payload,
        lexical,
        searched,
        dp_match_mode,
        participation,
        contested,
        &Uninterrupted,
    ))
}

fn plan_utr_alignment_controlled<'c, C: WorkControl + ?Sized>(
    payload: &[UtrPayloadWord],
    lexical: &lexical::UtrLexicalStream<'_>,
    searched: regions::SearchedCensus<'c>,
    dp_match_mode: MatchMode,
    participation: GlobalUtrParticipation,
    contested: &ContestedTokens,
    control: &C,
) -> Result<evidence::LocalRegionPlan<'c>, C::Error> {
    control.check()?;
    let region = searched.span();
    let all_words = payload
        .iter()
        .map(|word| word.text.clone())
        .collect::<Vec<_>>();
    let asr_texts = lexical.texts();
    let embeddings = matches!(dp_match_mode, MatchMode::CaseInsensitive)
        .then(|| search::CompleteExactEmbeddings::observe(&all_words, &asr_texts))
        .flatten();
    // The monotonic producers observe common correspondences only, never
    // every optimum's candidates, so they bound no ambiguous endpoint.
    let per_utterance = match embeddings.as_ref() {
        Some(complete) => complete
            .envelopes(payload, searched, lexical)
            .map_values(|envelope| UtteranceSelection {
                envelope,
                endpoints: lexical::EndpointExtents::UNOBSERVED,
            }),
        None => searched.map(|_| UtteranceSelection::UNSEARCHED),
    };

    // This fast path deliberately uses case-folded comparison, so it is only
    // valid for the case-insensitive DP policy. An exact caller must reach the
    // exact DP relation instead of being silently weakened here.
    if let Some(complete) = embeddings
        && complete.earliest == complete.latest
    {
        let reference_indices = UniqueEmbedding {
            indices: complete.earliest,
        };
        let admitted = lexical.unique_embedding_matches(payload, &reference_indices);
        return Ok(build_alignment_plan(
            UtrAlignmentStrategy::UniqueExactSubsequence,
            payload,
            lexical,
            UtrMatchSelection {
                selected: Ok(reference_indices.indices.into_iter().enumerate().collect()),
                admission: CorrespondenceProof::Complete(ReconciledCommonMatches::from_proof(
                    admitted, contested,
                )),
                per_utterance,
            },
            participation,
        ));
    }

    let alignment = dp_align::CorrespondenceAnalysis::observe_controlled(
        &all_words,
        &asr_texts,
        dp_match_mode,
        control,
    )?;
    let admission = match alignment.admission() {
        dp_align::CorrespondenceAdmission::Complete(common) => CorrespondenceProof::Complete(
            ReconciledCommonMatches::from_proof(lexical.common_matches(common, payload), contested),
        ),
        dp_align::CorrespondenceAdmission::BudgetExhausted(budget) => {
            let refusal = UtrBudgetRefusal {
                region,
                budget: UtrSearchBudget::monotonic(*budget),
            };
            tracing::warn!(
                region = %region.describe(),
                budget = ?refusal.budget,
                "UTR correspondence proof refused for this region; other regions are unaffected"
            );
            CorrespondenceProof::BudgetExhausted(refusal)
        }
    };
    let matched_indices = match alignment.inspection() {
        dp_align::InspectionAdmission::Complete(complete) => Ok(complete
            .path()
            .iter()
            .filter_map(|item| match item {
                dp_align::AlignResult::Match {
                    payload_idx,
                    reference_idx,
                    ..
                } => Some((*payload_idx, *reference_idx)),
                dp_align::AlignResult::ExtraPayload { .. }
                | dp_align::AlignResult::ExtraReference { .. } => None,
            })
            .collect()),
        dp_align::InspectionAdmission::BudgetExhausted(refusal) => Err(*refusal),
    };
    let mut plan = build_alignment_plan(
        UtrAlignmentStrategy::GlobalDp,
        payload,
        lexical,
        UtrMatchSelection {
            selected: matched_indices,
            admission,
            per_utterance,
        },
        participation,
    );
    interior::bound_interior_only_searches(&mut plan, lexical);
    control.check()?;
    Ok(plan)
}

/// Attempt the exact-subsequence fast path for UTR.
///
/// The fast path is accepted only when the transcript words have exactly one
/// monotonic embedding into the ASR stream. Repeated-token ambiguity therefore
/// forces a DP fallback instead of silently accepting an arbitrary greedy path.
struct UniqueEmbedding {
    indices: Vec<usize>,
}

/// Return the earliest monotonic exact-subsequence match indices for the
/// payload words.
fn greedy_forward_match_indices(payload: &[String], reference: &[String]) -> Option<Vec<usize>> {
    let mut reference_idx = 0;
    let mut matches = Vec::with_capacity(payload.len());

    for payload_word in payload {
        while reference_idx < reference.len()
            && !payload_word.eq_ignore_ascii_case(&reference[reference_idx])
        {
            reference_idx += 1;
        }
        if reference_idx == reference.len() {
            return None;
        }
        matches.push(reference_idx);
        reference_idx += 1;
    }

    Some(matches)
}

/// Return the latest monotonic exact-subsequence match indices for the payload
/// words.
fn greedy_reverse_match_indices(payload: &[String], reference: &[String]) -> Option<Vec<usize>> {
    let mut reference_idx = reference.len();
    let mut matches = vec![0; payload.len()];

    for (payload_idx, payload_word) in payload.iter().enumerate().rev() {
        let mut found = None;
        while reference_idx > 0 {
            reference_idx -= 1;
            if payload_word.eq_ignore_ascii_case(&reference[reference_idx]) {
                found = Some(reference_idx);
                break;
            }
        }
        matches[payload_idx] = found?;
    }

    Some(matches)
}

struct UtrMatchSelection<'c> {
    selected: Result<Vec<(usize, usize)>, dp_align::InspectionBudget>,
    admission: CorrespondenceProof,
    /// What the producer knows about each searched utterance, carried with
    /// the census it describes.
    per_utterance: regions::PerSearched<'c, UtteranceSelection>,
}

/// A producer's per-utterance facts beyond its correspondences: where forced
/// alignment may search for the utterance, and the extents of its endpoint
/// words when the producer observed every optimum.
struct UtteranceSelection {
    envelope: Option<search::FaSearchEnvelope>,
    endpoints: lexical::EndpointExtents,
}

impl UtteranceSelection {
    /// Nothing searched: no envelope, no endpoint extents.
    const UNSEARCHED: Self = Self {
        envelope: None,
        endpoints: lexical::EndpointExtents::UNOBSERVED,
    };
}

/// Regional common matches after withdrawing claims on source tokens shared
/// across regions. Only the retained matches can supply measured boundaries.
struct ReconciledCommonMatches {
    retained: Vec<AdmittedUtrWordMatch>,
    withdrawn: Vec<UtrAsrTokenOrdinal>,
}

impl ReconciledCommonMatches {
    const fn empty() -> Self {
        Self {
            retained: Vec::new(),
            withdrawn: Vec::new(),
        }
    }

    fn from_proof(mut matches: Vec<AdmittedUtrWordMatch>, contested: &ContestedTokens) -> Self {
        let mut withdrawn = Vec::new();
        if !contested.is_empty() {
            matches.retain(|matched| {
                let token = matched.matched().token.token_index;
                if contested.contains(token) {
                    withdrawn.push(token);
                    return false;
                }
                true
            });
        }
        Self {
            retained: matches,
            withdrawn,
        }
    }

    fn retained(&self) -> impl Iterator<Item = &AdmittedUtrWordMatch> {
        self.retained.iter()
    }
}

enum CorrespondenceProof {
    Complete(ReconciledCommonMatches),
    /// The region's proof work exceeded a budget; carries which region and
    /// which budget, so every refusal it causes can name both.
    BudgetExhausted(UtrBudgetRefusal),
    /// The region's search contradicted its own admission; not a budget.
    Inconsistent(evidence::UtrSearchInconsistency),
}

fn build_alignment_plan<'c>(
    strategy: UtrAlignmentStrategy,
    payload: &[UtrPayloadWord],
    asr_tokens: &lexical::UtrLexicalStream<'_>,
    selection: UtrMatchSelection<'c>,
    participation: GlobalUtrParticipation,
) -> evidence::LocalRegionPlan<'c> {
    let UtrMatchSelection {
        selected,
        admission,
        per_utterance,
    } = selection;
    let searched = per_utterance.searched().infos().len();
    let (common, refusal) = match admission {
        CorrespondenceProof::Complete(admitted) => (admitted, UtrCorrespondenceRefusal::Ambiguous),
        CorrespondenceProof::BudgetExhausted(refusal) => (
            ReconciledCommonMatches::empty(),
            UtrCorrespondenceRefusal::BudgetExhausted(refusal),
        ),
        CorrespondenceProof::Inconsistent(inconsistency) => (
            ReconciledCommonMatches::empty(),
            UtrCorrespondenceRefusal::Inconsistent(inconsistency),
        ),
    };
    let mut by_utterance = vec![Vec::new(); searched];
    let mut admitted_by_utterance = vec![Vec::new(); searched];
    let ReconciledCommonMatches {
        retained,
        withdrawn,
    } = common;
    for matched in retained {
        admitted_by_utterance[matched.matched().word.utterance_index()].push(matched);
    }
    let (selected, inspection_refusal) = match selected {
        Ok(selected) => (selected, None),
        Err(refusal) => (Vec::new(), Some(refusal)),
    };
    for (payload_idx, reference_idx) in selected {
        let payload_word = &payload[payload_idx];
        by_utterance[payload_word.address.utterance_index.index()].push(asr_tokens.matched_word(
            reference_idx,
            payload_word.address,
            &payload_word.text,
        ));
    }

    evidence::LocalRegionPlan::from_searched(
        strategy,
        withdrawn,
        per_utterance,
        |utterance_index,
         info,
         UtteranceSelection {
             envelope,
             endpoints,
         }| {
            let evidence = utterance_evidence(
                UtrUtteranceOrdinal(utterance_index),
                info,
                match inspection_refusal {
                    Some(refusal) => Err(refusal),
                    None => Ok(std::mem::take(&mut by_utterance[utterance_index])),
                },
                std::mem::take(&mut admitted_by_utterance[utterance_index]),
                refusal,
                endpoints,
                participation,
            );
            (evidence, envelope)
        },
    )
}

/// One searched utterance's correspondence evidence, from its selected and
/// admitted matches, the region's refusal (if any) and its endpoint extents.
fn utterance_evidence(
    utterance_index: UtrUtteranceOrdinal,
    info: &UtrUtteranceInfo,
    matches: Result<Vec<UtrWordMatch>, dp_align::InspectionBudget>,
    admitted: Vec<AdmittedUtrWordMatch>,
    refusal: UtrCorrespondenceRefusal,
    endpoints: lexical::EndpointExtents,
    participation: GlobalUtrParticipation,
) -> UtrUtteranceAlignmentEvidence {
    let alignable_words = info.words().len();
    if info.excluded_from(participation) && matches.as_ref().map_or(true, Vec::is_empty) {
        return UtrUtteranceAlignmentEvidence::ExcludedMarkedOverlap {
            utterance_index,
            alignable_words,
        };
    }
    if info.words().is_empty() {
        return UtrUtteranceAlignmentEvidence::NoAlignableWords { utterance_index };
    }
    let (matches, inspection_refusal) = match matches {
        Ok(matches) => (matches, None),
        Err(refusal) => (Vec::new(), Some(refusal)),
    };
    // A region refusal refuses correspondence, never timing: an utterance
    // that already has its bullet keeps it and says so.
    let unsearched = match refusal {
        UtrCorrespondenceRefusal::BudgetExhausted(refusal) => {
            Some(evidence::UtrUnsearchedRegion::BudgetExhausted(refusal))
        }
        UtrCorrespondenceRefusal::Inconsistent(inconsistency) => {
            Some(evidence::UtrUnsearchedRegion::Inconsistent(inconsistency))
        }
        UtrCorrespondenceRefusal::Ambiguous => None,
    };
    if let (Some(unsearched), Some(_)) = (unsearched, info.retained_timing) {
        return UtrUtteranceAlignmentEvidence::RetainedUnsearched {
            utterance_index,
            alignable_words,
            unsearched,
            inspection_refusal,
        };
    }
    let matches = NonEmptyUtrWordMatches::from_vec(matches);
    let inspection = match (matches, inspection_refusal) {
        (Some(matches), None) => evidence::UtrInspectionMatches::Selected { matches },
        (_, Some(inspection_refusal)) => {
            evidence::UtrInspectionMatches::BudgetExhausted { inspection_refusal }
        }
        (None, None) => {
            return match refusal {
                UtrCorrespondenceRefusal::BudgetExhausted(_)
                | UtrCorrespondenceRefusal::Inconsistent(_) => {
                    UtrUtteranceAlignmentEvidence::Refused {
                        utterance_index,
                        alignable_words,
                        reason: refusal,
                        inspection_refusal: None,
                    }
                }
                UtrCorrespondenceRefusal::Ambiguous => UtrUtteranceAlignmentEvidence::Unmatched {
                    utterance_index,
                    alignable_words,
                },
            };
        }
    };
    let Some(admitted_matches) = NonEmptyAdmittedUtrWordMatches::from_vec(admitted) else {
        return match inspection {
            evidence::UtrInspectionMatches::Selected { matches } => {
                UtrUtteranceAlignmentEvidence::SelectedOnly {
                    utterance_index,
                    alignable_words,
                    matches,
                    reason: refusal,
                }
            }
            evidence::UtrInspectionMatches::BudgetExhausted { inspection_refusal } => match refusal
            {
                UtrCorrespondenceRefusal::BudgetExhausted(_)
                | UtrCorrespondenceRefusal::Inconsistent(_) => {
                    UtrUtteranceAlignmentEvidence::Refused {
                        utterance_index,
                        alignable_words,
                        reason: refusal,
                        inspection_refusal: Some(inspection_refusal),
                    }
                }
                UtrCorrespondenceRefusal::Ambiguous => UtrUtteranceAlignmentEvidence::Uninspected {
                    utterance_index,
                    alignable_words,
                    inspection_refusal,
                },
            },
        };
    };
    match admitted_matches.admit_endpoints(&info.units, endpoints) {
        lexical::BoundaryAdmission::Bound(admitted_matches) => {
            let proposal = admitted_matches.proposal();
            UtrUtteranceAlignmentEvidence::Matched {
                utterance_index,
                alignable_words,
                inspection,
                admitted_matches,
                proposal,
            }
        }
        lexical::BoundaryAdmission::Interior {
            matches: admitted_matches,
            missing,
        } => UtrUtteranceAlignmentEvidence::InteriorOnly {
            utterance_index,
            alignable_words,
            inspection,
            admitted_matches,
            missing_endpoints: missing,
        },
    }
}

fn lexical_relation(chat_text: &str, asr_text: &str) -> UtrLexicalRelation {
    if chat_text == asr_text {
        UtrLexicalRelation::Exact
    } else if chat_text.eq_ignore_ascii_case(asr_text) {
        UtrLexicalRelation::CaseInsensitive
    } else {
        let similarity = strsim::jaro_winkler(&chat_text.to_lowercase(), &asr_text.to_lowercase());
        UtrLexicalRelation::Fuzzy {
            similarity_millionths: (similarity * 1_000_000.0).round() as u32,
        }
    }
}

/// Cache key for a full-file UTR ASR result.
///
/// The versioned identity includes the selected ASR provider. Legacy keys
/// lacked provider provenance and are deliberately not replayed.
#[must_use]
pub fn utr_asr_cache_key(
    audio_identity: super::AudioIdentity<'_>,
    engine: &crate::options::UtrEngine,
    lang: &str,
) -> crate::chat_ops::CacheKey {
    let input = format!(
        "utr_asr_v2|{}|{audio_identity}|{lang}",
        engine.as_wire_name()
    );
    crate::chat_ops::CacheKey::from_content(&input)
}

/// Cache key for a segment-level UTR ASR result (partial-window mode).
///
/// Includes the selected ASR provider and window. Legacy provider-agnostic
/// keys cannot safely establish which backend produced their response.
#[must_use]
pub fn utr_asr_segment_cache_key(
    audio_identity: super::AudioIdentity<'_>,
    engine: &crate::options::UtrEngine,
    start_ms: u64,
    end_ms: u64,
    lang: &str,
) -> crate::chat_ops::CacheKey {
    let input = format!(
        "utr_asr_segment_v2|{}|{audio_identity}|{start_ms}|{end_ms}|{lang}",
        engine.as_wire_name()
    );
    crate::chat_ops::CacheKey::from_content(&input)
}

/// A window edge can come from a submitted timing or the recording extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunBoundary {
    /// The nearest timed utterance's bullet edge on that side.
    TimedNeighbour(u64),
    /// No timed utterance on that side, so the window runs to the edge of the
    /// audio. Not a measurement of speech, and not an invented one either: it
    /// is the extent of the file.
    FileEdge(u64),
}

/// Which way a window edge is pushed to leave room around the speech.
#[derive(Debug, Clone, Copy)]
enum Padding {
    /// Move the edge earlier, never before the start of the file.
    Earlier(u64),
    /// Move the edge later, never past the end of the recording.
    Later(u64),
}

impl RunBoundary {
    fn position(self) -> u64 {
        match self {
            Self::TimedNeighbour(ms) | Self::FileEdge(ms) => ms,
        }
    }

    /// This edge, moved outward to leave room, kept inside the recording.
    ///
    /// The padding and the bound live here rather than at the call site because
    /// BOTH edges must be clamped and for a while only the end was, which is
    /// what let a run whose bullet starts past the end of the audio produce an
    /// inverted window. One owner means the two edges cannot disagree again.
    ///
    /// Asks the [`Recording`] rather than writing `.min(total_audio_ms)`: the
    /// recording owns its own bound, and a bare `.min()` cannot say whether it
    /// did anything.
    fn padded(self, by: Padding, recording: &Recording) -> u64 {
        let from = self.position();
        let moved = match by {
            Padding::Earlier(ms) => from.saturating_sub(ms),
            Padding::Later(ms) => from.saturating_add(ms),
        };
        match recording.overshoot_of(FileMs::new(moved)) {
            None => moved,
            // Past the end of the audio, so the edge becomes the end of the
            // audio. Nothing is measured here; this is the file's own extent.
            Some(_) => recording.duration().get(),
        }
    }
}

/// The exact parsed edges of a timed spoken utterance.
pub(super) struct TimedUtrNeighbours {
    pub(super) start_ms: u64,
    pub(super) end_ms: u64,
}

/// Admit runs in one forward scan. A timed utterance closes the open run
/// before becoming the preceding neighbour for the next one.
enum UntimedRunCursor {
    BetweenRuns(RunBoundary),
    Open(RunBoundary),
}

impl UntimedRunCursor {
    fn observe(self, timing: Option<TimedUtrNeighbours>) -> (Self, Option<UntimedRun>) {
        match timing {
            None => match self {
                Self::BetweenRuns(left) | Self::Open(left) => (Self::Open(left), None),
            },
            Some(timing) => (
                Self::BetweenRuns(RunBoundary::TimedNeighbour(timing.end_ms)),
                self.finish(RunBoundary::TimedNeighbour(timing.start_ms)),
            ),
        }
    }

    fn finish(self, right: RunBoundary) -> Option<UntimedRun> {
        match self {
            Self::BetweenRuns(_) => None,
            Self::Open(left) => Some(UntimedRun { left, right }),
        }
    }
}

struct UntimedRun {
    left: RunBoundary,
    right: RunBoundary,
}

impl UntimedRun {
    fn lies_between_anchors(&self, recording: &Recording) -> bool {
        let end = self.right.position();
        self.left.position() < end && end <= recording.duration().get()
    }

    fn padded(self, recording: &Recording, padding_ms: u64) -> (u64, u64) {
        (
            self.left.padded(Padding::Earlier(padding_ms), recording),
            self.right.padded(Padding::Later(padding_ms), recording),
        )
    }
}

pub(crate) enum UtrWindowPlan {
    Windows(PlannedUtrWindows),
    NoUsableWindows,
}

/// The sorted, disjoint padded schedule always has a first window.
pub(crate) struct PlannedUtrWindows {
    first: FaWindow,
    rest: Vec<FaWindow>,
    coverage: GapCoverage,
}

enum GapCoverage {
    AllRunsBounded,
    UnlocatedRun,
}

impl PlannedUtrWindows {
    pub(crate) fn bounds(&self) -> (FaWindow, &[FaWindow]) {
        (self.first, &self.rest)
    }

    pub(super) fn admit_local(self) -> Result<LocalUtrWindows, LocalWindowRefusal> {
        match self.coverage {
            GapCoverage::UnlocatedRun => return Err(LocalWindowRefusal::UnlocatedRun),
            GapCoverage::AllRunsBounded => {}
        }
        let covered_ms = std::iter::once(&self.first)
            .chain(&self.rest)
            .map(|window| window.len().0)
            .sum::<u64>();
        if covered_ms >= self.first.recording().duration().get() {
            return Err(LocalWindowRefusal::WholeExtent);
        }
        Ok(LocalUtrWindows(self))
    }
}

/// A local schedule covering every missing run with less than the full audio.
pub(crate) struct LocalUtrWindows(PlannedUtrWindows);

impl LocalUtrWindows {
    pub(crate) fn bounds(&self) -> (FaWindow, &[FaWindow]) {
        self.0.bounds()
    }
}

#[derive(Debug)]
pub(crate) enum LocalWindowRefusal {
    UntimedOverlap,
    UnlocatedRun,
    WholeExtent,
    NoUsableWindows,
    InvalidWindow(WindowFault),
}

/// Identify bounded audio windows covering untimed speech. Off-record
/// utterances supply neither work nor neighbouring timing.
pub fn find_untimed_windows(
    chat_file: &ChatFile,
    recording: &Recording,
    padding_ms: u64,
) -> Result<Vec<FaWindow>, WindowFault> {
    let spoken_bullets = chat_file.lines().iter().filter_map(|line| match line {
        Line::Utterance(utterance)
            if RecordingPresence::of(utterance) == RecordingPresence::InRecording =>
        {
            Some(
                utterance
                    .main
                    .content
                    .bullet
                    .as_ref()
                    .and_then(talkbank_model::BulletState::as_parsed)
                    .map(|bullet| TimedUtrNeighbours {
                        start_ms: bullet.timing.start_ms,
                        end_ms: bullet.timing.end_ms,
                    }),
            )
        }
        _ => None,
    });
    Ok(
        match plan_untimed_windows(spoken_bullets, recording, padding_ms)? {
            UtrWindowPlan::Windows(windows) => {
                std::iter::once(windows.first).chain(windows.rest).collect()
            }
            UtrWindowPlan::NoUsableWindows => Vec::new(),
        },
    )
}

pub(super) fn plan_untimed_windows(
    spoken_bullets: impl Iterator<Item = Option<TimedUtrNeighbours>>,
    recording: &Recording,
    padding_ms: u64,
) -> Result<UtrWindowPlan, WindowFault> {
    let mut cursor = UntimedRunCursor::BetweenRuns(RunBoundary::FileEdge(0));
    let mut padded = Vec::new();
    let mut coverage = GapCoverage::AllRunsBounded;
    let mut observe = |run: UntimedRun| {
        // Padding or merging may conceal a backward, empty or off-media gap.
        if !run.lies_between_anchors(recording) {
            coverage = GapCoverage::UnlocatedRun;
        }
        padded.push(run.padded(recording, padding_ms));
    };
    for bullet in spoken_bullets {
        let (next, run) = cursor.observe(bullet);
        cursor = next;
        if let Some(run) = run {
            observe(run);
        }
    }
    if let Some(run) = cursor.finish(RunBoundary::FileEdge(recording.duration().get())) {
        observe(run);
    }

    // Timing order can differ from CHAT order. Merge the sorted padded
    // intervals before admission, retaining the existing refusal policy.
    padded.sort_by_key(|&(start, _)| start);
    let mut ordered = padded.into_iter();
    let Some((mut left, mut right)) = ordered.next() else {
        return Ok(UtrWindowPlan::NoUsableWindows);
    };
    let mut first = None;
    let mut rest = Vec::new();
    let mut dropped = 0;
    let mut admit = |start, end| {
        match FaWindow::within(recording, FileMs::new(start), FileMs::new(end)) {
            Ok(window) => match first {
                Some(_) => rest.push(window),
                None => first = Some(window),
            },
            Err(WindowFault::Empty { .. }) => dropped += 1,
            Err(fault @ (WindowFault::Inverted { .. } | WindowFault::PastRecording { .. })) => {
                return Err(fault);
            }
        }
        Ok(())
    };
    for (start, end) in ordered {
        if start <= right {
            right = right.max(end);
        } else {
            admit(left, right)?;
            (left, right) = (start, end);
        }
    }
    admit(left, right)?;

    if dropped > 0 {
        debug!(
            dropped,
            kept = usize::from(first.is_some()) + rest.len(),
            "Dropped degenerate untimed windows (zero-length after clamping)"
        );
    }
    Ok(match first {
        Some(first) => UtrWindowPlan::Windows(PlannedUtrWindows {
            first,
            rest,
            coverage,
        }),
        None => UtrWindowPlan::NoUsableWindows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_parser::TreeSitterParser;

    fn parse_chat(text: &str) -> ChatFile {
        let parser = TreeSitterParser::new().unwrap();
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    fn recording(duration_ms: u64) -> Recording {
        Recording::of_duration(super::super::coordinates::Ms(duration_ms))
            .expect("test recordings are non-empty")
    }

    fn test_utt_infos(word_counts: &[usize]) -> Vec<UtrUtteranceInfo> {
        word_counts
            .iter()
            .enumerate()
            .map(|(utterance_index, count)| {
                let words: Vec<String> = (0..*count)
                    .map(|word_index| format!("u{utterance_index}-w{word_index}"))
                    .collect();
                UtrUtteranceInfo {
                    units: UtrLexicalUnits::SpaceDelimitedWords.project_words(words),
                    retained_timing: None,
                    has_lazy_overlap: false,
                    has_ca_overlap: false,
                    overlap_onset_fraction: None,
                    speaker: "PAR".to_string(),
                    presence: RecordingPresence::InRecording,
                    bottom_indices: Vec::new(),
                    top_onsets: Vec::new(),
                }
            })
            .collect()
    }

    /// Plan a payload over an untimed census, which is one region spanning
    /// the whole stream, through the same assembly production uses.
    fn plan_untimed_payload(
        payload: &[UtrPayloadWord],
        asr_tokens: &[AsrTimingToken],
        utt_infos: &[UtrUtteranceInfo],
        mode: MatchMode,
    ) -> UtrAlignmentPlan {
        let regions = regions::AnchorChain::of(utt_infos).partition();
        assert_eq!(regions.len(), 1, "an untimed census is one region");
        let prepared = PreparedUtrTokens::spaced(asr_tokens);
        let lexical = lexical::UtrLexicalStream::from_tokens(&prepared);
        let local = plan_utr_alignment(
            payload,
            &lexical,
            regions[0].searched(utt_infos),
            mode,
            GlobalUtrParticipation::AllUtterances,
            &ContestedTokens::none(),
        );
        UtrAlignmentPlan::assemble(UtrOrderModel::Monotonic, [local])
    }

    fn make_asr_tokens(words_with_times: &[(&str, u64, u64)]) -> Vec<AsrTimingToken> {
        words_with_times
            .iter()
            .map(|(text, start, end)| AsrTimingToken {
                text: text.to_string(),
                start_ms: *start,
                end_ms: *end,
            })
            .collect()
    }

    /// Guards: A positive proposal writes the correct destination; zero duration stays in the evidence and leaves its destination untimed.
    /// Kind: transcript
    /// Not a type: Provider endpoints can be positive or coincide for different words in the same reply.
    /// State: Authored CHAT and two forms of provider timing.
    /// Concurrency: A single owner projects into its local CHAT.
    #[test]
    fn projection_preserves_positive_and_nonpositive_proposals() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tCHI Target_Child\n@ID:\teng|test|CHI|||||Target_Child|||\n*CHI:\thello world .\n*CHI:\tmhm .\n@End\n";
        let parser = TreeSitterParser::new().expect("parser");
        let errors = talkbank_model::ErrorCollector::new();
        let mut chat = batchalign_transform::parse_source_with_parser(&parser, chat_text)
            .admit(talkbank_model::model::TranscriptName::Anonymous, &errors)
            .expect("complete source admission")
            .into_valid_file()
            .into_unchecked();
        let tokens = make_asr_tokens(&[
            ("hello", 100, 500),
            ("world", 500, 900),
            ("mhm", 1_000, 1_000),
        ]);
        let result = inject_spaced(&mut chat, &tokens);
        let UtrAlignmentEvidence::Global { plan } = result.alignment() else {
            panic!("the global projection must retain the plan");
        };
        assert!(matches!(
            plan.utterances[1],
            UtrUtteranceAlignmentEvidence::Matched {
                proposal: UtrTimingProposal::NonPositive {
                    start_ms: 1_000,
                    end_ms: 1_000
                },
                ..
            }
        ));
        assert_eq!(
            (result.injected(), result.skipped(), result.unmatched()),
            (1, 0, 1)
        );
        assert_eq!(utterance_bullets(&chat), vec![Some((100, 900)), None]);
        assert!(result.decisions().iter().any(|decision| matches!(
            decision.strategy,
            batchalign_transform::decisions::DecisionStrategy::Utr(
                batchalign_transform::decisions::UtrStrategy::ZeroDurationSkipped
            )
        )));
    }

    /// A hint narrowed by its corridor is reported as cropped, never as kept
    /// whole; one inside it is kept whole.
    #[test]
    fn a_narrowed_hint_is_reported_cropped() {
        let proposal = PositiveUtrInterval::admit(100, 500).expect("positive");
        assert!(matches!(
            UtrTimingCorridor::admit(200, Some(400)).fit(proposal),
            CorridorFit::Cropped { kept, proposed }
                if (kept.start_ms(), kept.end_ms()) == (200, 400) && proposed == proposal
        ));
        assert!(matches!(
            UtrTimingCorridor::admit(0, Some(1_000)).fit(proposal),
            CorridorFit::Within(kept) if kept == proposal
        ));
    }

    #[test]
    fn timing_corridor_intersection_is_positive_bounded_and_never_extended() {
        for floor in [0, 100, 200, u64::MAX - 1, u64::MAX] {
            for ceiling in [None, Some(0), Some(100), Some(200), Some(u64::MAX)] {
                for (start, end) in [(0, 100), (100, 200), (u64::MAX - 1, u64::MAX)] {
                    let proposal = PositiveUtrInterval::admit(start, end).expect("positive");
                    let actual = UtrTimingCorridor::admit(floor, ceiling).intersect(proposal);
                    let expected_start = start.max(floor);
                    let expected_end = ceiling.map_or(end, |bound| end.min(bound));
                    if expected_start < expected_end {
                        let interval = actual.expect("nonempty intersection survives");
                        assert_eq!(
                            (interval.start_ms(), interval.end_ms()),
                            (expected_start, expected_end),
                        );
                    } else {
                        assert_eq!(actual, None, "exhausted or contradictory corridor");
                    }
                }
            }
        }
    }

    /// Every utterance's terminal bullet, in document order.
    fn utterance_bullets(chat: &ChatFile) -> Vec<Option<(u64, u64)>> {
        chat.lines()
            .iter()
            .filter_map(|line| match line {
                Line::Utterance(utt) => Some(
                    utt.main
                        .content
                        .bullet
                        .as_ref()
                        .and_then(talkbank_model::BulletState::as_parsed)
                        .map(|bullet| (bullet.timing.start_ms, bullet.timing.end_ms)),
                ),
                _ => None,
            })
            .collect()
    }

    /// The address of a one-unit word.
    fn test_word_address(utterance_index: usize, word_index: usize) -> UtrWordAddress {
        UtrWordAddress {
            utterance_index: UtrUtteranceOrdinal(utterance_index),
            unit_index: evidence::UtrUnitOrdinal(word_index),
            of_word: evidence::UtrUnitOfWord::units_of(
                evidence::UtrWordOrdinal(word_index),
                std::num::NonZeroUsize::MIN,
            )
            .next()
            .unwrap_or_else(|| unreachable!("a word of one unit has that unit")),
        }
    }

    fn test_token_address(token_index: usize) -> UtrAsrTokenAddress {
        UtrAsrTokenAddress {
            token_index: UtrAsrTokenOrdinal(token_index),
            unit_index: evidence::UtrAsrUnitOrdinal(0),
        }
    }

    /// Captured old-batchalign output for the trimmed 407 regression fixture.
    ///
    /// The fixture stores one row per utterance from the legacy reference
    /// output so the regression test can verify both coverage and timing
    /// neighborhood, not only the presence of a bullet.
    #[derive(Debug, serde::Deserialize)]
    struct ExpectedUtrFixture {
        /// Speaker code from the captured reference output.
        speaker: String,
        /// Expected utterance start time in milliseconds, when one existed.
        start_ms: Option<u64>,
        /// Expected utterance end time in milliseconds, when one existed.
        end_ms: Option<u64>,
        /// Main-tier text from the captured reference output.
        text: String,
    }

    /// Return `true` when two utterance spans land in the same timing
    /// neighborhood.
    ///
    /// Exact equality is too brittle for ASR-derived regression fixtures, but
    /// a restored global-DP UTR pass should still land on substantially the same
    /// interval. The spans must therefore either overlap or both endpoints must
    /// be within a small tolerance.
    fn spans_roughly_agree(actual: (u64, u64), expected: (u64, u64)) -> bool {
        const ENDPOINT_TOLERANCE_MS: u64 = 1_500;

        let overlaps = actual.0 <= expected.1 && expected.0 <= actual.1;
        let start_close = actual.0.abs_diff(expected.0) <= ENDPOINT_TOLERANCE_MS;
        let end_close = actual.1.abs_diff(expected.1) <= ENDPOINT_TOLERANCE_MS;

        overlaps || (start_close && end_close)
    }

    /// Guards: Empty recognition counts only spoken utterances and retains
    /// the global evidence in either strategy without applying any hints.
    /// Kind: transcript
    /// Not a type: A valid submitted CHAT file can mix recorded speech with a diary note.
    /// State: Authored CHAT and an empty provider response.
    /// Concurrency: Each strategy owns its document.
    #[test]
    fn empty_recognition_counts_only_speech() {
        let input = include_str!("../../../../../test-fixtures/fa_two_untimed_with_media.cha");
        let input = input
            .replace("@Media:\ttest, audio", "@Media:\ttest, audio, unlinked")
            .replace("@End", "*CHI:\tfield note . [+ diary]\n@End");
        let mut global_chat = parse_chat(&input);
        let mut two_pass_chat = global_chat.clone();
        let before = global_chat.unvalidated_text().into_unvalidated_string();
        let tokens = PreparedUtrTokens::spaced(&[]);
        let global = GlobalUtr.inject(&mut global_chat, &tokens);
        let two_pass = TwoPassOverlapUtr::new().inject(&mut two_pass_chat, &tokens);
        for (chat, result) in [(&global_chat, &global), (&two_pass_chat, &two_pass)] {
            assert_eq!(
                (result.injected(), result.skipped(), result.unmatched()),
                (0, 0, 2)
            );
            assert_eq!(chat.unvalidated_text().into_unvalidated_string(), before);
        }
        let UtrAlignmentEvidence::Global { plan } = global.alignment() else {
            panic!("empty recognition must still produce global evidence");
        };
        let UtrAlignmentEvidence::TwoPass {
            first_pass,
            overlap_recoveries,
        } = two_pass.alignment()
        else {
            panic!("two-pass must retain the empty first-pass evidence");
        };
        assert_eq!(first_pass, plan);
        assert!(overlap_recoveries.is_empty());
    }

    /// Guards: Submitted bullets are preserved while recovered bullets are written to their own rows.
    /// Kind: transcript
    /// Not a type: Independently timed provider words can disagree with the supplied utterance boundaries.
    /// State: Authored mixed-timing CHAT and fixed provider endpoints.
    /// Concurrency: Projection edits only the test's document.
    #[test]
    fn projection_preserves_supplied_bullets_and_targets_untimed_rows() {
        // Use a file with mixed timed/untimed utterances
        let input =
            include_str!("../../../../../test-fixtures/fa_mixed_timed_untimed_interleaved.cha");
        let mut chat = parse_chat(input);

        // Build ASR tokens matching the fixture's actual words:
        // utt 0 (timed): "the cat is here"
        // utt 1 (untimed): "she is looking outside"
        // utt 2 (timed): "there is a path"
        // utt 3 (untimed): "I do not know"
        // utt 4 (untimed): "but there is a building"
        // utt 5 (timed): "okay so now"
        let tokens = make_asr_tokens(&[
            // utt 0 (timed): cursor advance
            ("the", 10000, 10500),
            ("cat", 10600, 11000),
            ("is", 11200, 11500),
            ("here", 12000, 13000),
            // utt 1 (untimed): "she is looking outside"
            ("she", 15500, 16000),
            ("is", 16200, 16500),
            ("looking", 16800, 17500),
            ("outside", 17800, 18500),
            // utt 2 (timed): cursor advance
            ("there", 20500, 21000),
            ("is", 21200, 21500),
            ("a", 21800, 22000),
            ("path", 22200, 23000),
            // utt 3 (untimed): "I do not know"
            ("I", 26000, 26500),
            ("do", 26800, 27000),
            ("not", 27200, 27500),
            ("know", 27800, 28500),
            // utt 4 (untimed): "but there is a building"
            ("but", 30000, 30500),
            ("there", 30800, 31200),
            ("is", 31500, 31800),
            ("a", 32000, 32200),
            ("building", 32500, 33500),
            // utt 5 (timed): cursor advance
            ("okay", 40500, 41000),
            ("so", 41200, 41500),
            ("now", 41800, 42500),
        ]);

        let result = inject_spaced(&mut chat, &tokens);
        assert_eq!(result.skipped, 3, "3 already-timed utterances");
        assert_eq!(result.injected, 3, "3 untimed utterances should get timing");
        assert_eq!(result.unmatched, 0);

        assert_eq!(
            utterance_bullets(&chat),
            vec![
                Some((10000, 15000)),
                Some((15500, 18500)),
                Some((20000, 25000)),
                Some((26000, 28500)),
                Some((30000, 33500)),
                Some((40000, 45000)),
            ]
        );
    }

    #[test]
    fn test_plan_utr_alignment_uses_unique_exact_subsequence_fast_path() {
        let payload = vec![
            UtrPayloadWord {
                text: "the".to_string(),
                address: test_word_address(0, 0),
            },
            UtrPayloadWord {
                text: "cat".to_string(),
                address: test_word_address(0, 1),
            },
            UtrPayloadWord {
                text: "sat".to_string(),
                address: test_word_address(1, 0),
            },
            UtrPayloadWord {
                text: "down".to_string(),
                address: test_word_address(1, 1),
            },
        ];
        let asr_tokens = make_asr_tokens(&[
            ("noise", 0, 10),
            ("the", 10, 20),
            ("cat", 20, 30),
            ("sat", 30, 40),
            ("down", 40, 50),
            ("tail", 50, 60),
        ]);
        let utt_infos = test_utt_infos(&[2, 2]);

        let plan = plan_untimed_payload(
            &payload,
            &asr_tokens,
            &utt_infos,
            MatchMode::CaseInsensitive,
        );

        assert_eq!(
            plan.regions[0].strategy,
            UtrAlignmentStrategy::UniqueExactSubsequence
        );
        assert_eq!(plan.token_extents(), vec![Some((1, 2)), Some((3, 4))]);
        assert_eq!(
            plan.utterances[0],
            UtrUtteranceAlignmentEvidence::Matched {
                utterance_index: UtrUtteranceOrdinal(0),
                alignable_words: 2,
                inspection: evidence::UtrInspectionMatches::Selected {
                    matches: NonEmptyUtrWordMatches {
                        first: UtrWordMatch {
                            word: payload[0].address,
                            token: test_token_address(1),
                            chat_text: "the".to_string(),
                            asr_text: "the".to_string(),
                            relation: UtrLexicalRelation::Exact,
                        },
                        rest: vec![UtrWordMatch {
                            word: payload[1].address,
                            token: test_token_address(2),
                            chat_text: "cat".to_string(),
                            asr_text: "cat".to_string(),
                            relation: UtrLexicalRelation::Exact,
                        }],
                    }
                },
                admitted_matches: match NonEmptyAdmittedUtrWordMatches::from_vec(
                    lexical::UtrLexicalStream::from_tokens(&PreparedUtrTokens::spaced(&asr_tokens))
                        .unique_embedding_matches(
                            &payload[..2],
                            &UniqueEmbedding {
                                indices: vec![1, 2]
                            },
                        ),
                )
                .expect("nonempty producer proof")
                .admit_endpoints(
                    &token_text::UtrChatUnits::spaced(&["a".to_owned(), "b".to_owned()]),
                    lexical::EndpointExtents::UNOBSERVED,
                ) {
                    lexical::BoundaryAdmission::Bound(matches) => matches,
                    lexical::BoundaryAdmission::Interior { .. } => panic!("both endpoints proved"),
                },
                proposal: UtrTimingProposal::Positive {
                    interval: PositiveUtrInterval::admit(10, 30).expect("positive fixture"),
                },
            }
        );
    }

    #[test]
    fn test_plan_utr_alignment_falls_back_to_dp_when_exact_match_is_ambiguous() {
        let payload = vec![
            UtrPayloadWord {
                text: "hello".to_string(),
                address: test_word_address(0, 0),
            },
            UtrPayloadWord {
                text: "world".to_string(),
                address: test_word_address(0, 1),
            },
        ];
        let asr_tokens = make_asr_tokens(&[
            ("hello", 0, 10),
            ("noise", 10, 20),
            ("hello", 20, 30),
            ("world", 30, 40),
        ]);
        let utt_infos = test_utt_infos(&[2]);

        let plan = plan_untimed_payload(
            &payload,
            &asr_tokens,
            &utt_infos,
            MatchMode::CaseInsensitive,
        );

        assert_eq!(plan.regions[0].strategy, UtrAlignmentStrategy::GlobalDp);
        let range = plan.token_extents()[0].expect("DP fallback should still time the utterance");
        assert_eq!(range.1, 3, "Range should reach the aligned final token");
    }

    #[test]
    fn exact_dp_mode_does_not_use_the_case_insensitive_fast_path() {
        let payload = vec![UtrPayloadWord {
            text: "Hello".to_string(),
            address: test_word_address(0, 0),
        }];
        let asr_tokens = make_asr_tokens(&[("hello", 10, 20)]);
        let utt_infos = test_utt_infos(&[1]);

        let plan = plan_untimed_payload(&payload, &asr_tokens, &utt_infos, MatchMode::Exact);

        assert!(matches!(
            plan.utterances[0],
            UtrUtteranceAlignmentEvidence::Unmatched { .. }
        ));
    }

    #[test]
    fn global_plan_retains_a_proposal_for_an_already_timed_utterance() {
        let input = include_str!("../../../../../test-fixtures/fa_two_timed_utterances.cha");
        let chat = parse_chat(input);
        // Tokens agree with the fixture's bullets (0_5000, 5000_10000): each
        // timed utterance anchors a region, and a token is searched only in
        // the regions whose onset window holds it.
        let tokens = make_asr_tokens(&[
            ("hello", 100, 300),
            ("world", 500, 900),
            ("I", 5_100, 5_200),
            ("want", 5_300, 5_500),
            ("cookie", 5_600, 5_900),
        ]);

        let plan = plan_global_utr_alignment(
            &chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
            MatchMode::CaseInsensitive,
            GlobalUtrParticipation::AllUtterances,
        );

        assert_eq!(plan.token_extents(), vec![Some((0, 1)), Some((2, 4))]);
        assert!(matches!(
            plan.utterances[0],
            UtrUtteranceAlignmentEvidence::Matched {
                proposal: UtrTimingProposal::Positive {
                    interval
                },
                ..
            } if interval.start_ms() == 100 && interval.end_ms() == 900
        ));
    }

    #[test]
    fn global_plan_distinguishes_excluded_overlap_from_unmatched() {
        let input = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant, INV Investigator\n@ID:\teng|test|PAR|||||Participant|||\n@ID:\teng|test|INV|||||Investigator|||\n*PAR:\thello .\n*INV:\t+< mhm .\n@End\n";
        let chat = parse_chat(input);
        let tokens = make_asr_tokens(&[("hello", 100, 300), ("mhm", 200, 250)]);

        let plan = plan_global_utr_alignment(
            &chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
            MatchMode::CaseInsensitive,
            GlobalUtrParticipation::ExcludeMarkedOverlap,
        );

        assert!(matches!(
            plan.utterances[1],
            UtrUtteranceAlignmentEvidence::ExcludedMarkedOverlap {
                utterance_index: UtrUtteranceOrdinal(1),
                alignable_words: 1
            }
        ));
    }

    #[test]
    fn global_plan_keeps_fuzzy_and_exact_relations_distinct() {
        let input = "@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n*PAR:\tgonna now .\n@End\n";
        let chat = parse_chat(input);
        let tokens = make_asr_tokens(&[("gona", 100, 300), ("now", 400, 600)]);

        let plan = plan_global_utr_alignment(
            &chat,
            &crate::chat_ops::fa::utr::PreparedUtrTokens::spaced(&tokens),
            MatchMode::Fuzzy { threshold: 0.85 },
            GlobalUtrParticipation::AllUtterances,
        );
        let UtrUtteranceAlignmentEvidence::Matched { inspection, .. } = &plan.utterances[0] else {
            panic!("fuzzy plan should match the utterance");
        };
        let matches = inspection.selected().expect("tiny inspection completes");

        assert!(matches!(
            matches.first.relation,
            UtrLexicalRelation::Fuzzy { .. }
        ));
        assert_eq!(matches.rest[0].relation, UtrLexicalRelation::Exact);
    }

    /// Regression test: a real-world trimmed UTR fixture from a hand-edited
    /// transcript failure report.
    ///
    /// This is the real token-starvation case: earlier utterances used
    /// to consume ASR tokens that later utterances needed. The regression must
    /// therefore prove two things:
    ///
    /// 1. coverage matches the legacy output, except where the legacy hint
    ///    was a crop our recovery deliberately declines, and
    /// 2. recovered bullets still land in the same timing neighborhood.
    ///
    /// The legacy output is evidence, not gold. Two of its hints were built
    /// from interior words alone, in utterances whose endpoint word the ASR
    /// stream does not contain in any reading: U5 "and dad's driving" (no
    /// "and" was recognised before "Dad's") and U11 "and she's blowing
    /// bubblegum" (the provider wrote "bubble" "gumm"). A hint there is the
    /// hull of the interior tokens, which excludes the endpoint's speech; our
    /// recovery gives those utterances no hint, keeps their interior anchors,
    /// and lets forced alignment search an order corridor instead
    /// (`interior_only_regression_utterances_get_windows_containing_the_legacy_span`).
    /// They are pinned here by utterance and missing endpoint: any other
    /// legacy-timed utterance without a hint is a coverage regression, and so
    /// is either of these two gaining or losing a hint without this list
    /// changing.
    /// Guards: On a trimmed real transcript that once starved later utterances of ASR tokens, global UTR times every utterance the legacy output timed except two pinned interior-only crops, and each hint stays near its legacy span.
    /// Kind: measurement
    /// Not a type: Coverage and timing neighbourhood are measured against captured legacy output on real provider tokens; the declined endpoints depend on what the ASR stream actually contains.
    /// State: Transcript, tokens and legacy timings are compiled-in fixtures; the transcript is admitted through the named-file boundary and UTR runs in memory.
    /// Concurrency: none
    #[test]
    fn test_utr_real_world_trimmed_regression() {
        let chat_input =
            include_str!("../../../../../test-fixtures/utr_real_world_regression_input.cha");
        let tokens_json =
            include_str!("../../../../../test-fixtures/utr_real_world_regression_tokens.json");
        let expected_json =
            include_str!("../../../../../test-fixtures/utr_real_world_regression_expected.json");

        let parser = TreeSitterParser::new().expect("parser");
        let mut chat = batchalign_transform::parse_source_with_parser(&parser, chat_input)
            .admit(
                talkbank_model::model::TranscriptName::Named(
                    talkbank_model::model::FileStem::from_path(std::path::Path::new(
                        "utr_real_world_regression_input.cha",
                    ))
                    .expect("fixture name"),
                ),
                &talkbank_model::NullErrorSink,
            )
            .expect("complete named fixture admission")
            .into_valid_file()
            .into_unchecked();
        let tokens: Vec<AsrTimingToken> = serde_json::from_str(tokens_json).unwrap();

        let expected: Vec<ExpectedUtrFixture> = serde_json::from_str(expected_json).unwrap();

        let result = inject_spaced(&mut chat, &tokens);

        // Collect actual timing
        let mut actual_timing: Vec<Option<(u64, u64)>> = Vec::new();
        for line in chat.lines() {
            if let Line::Utterance(utt) = line {
                actual_timing.push(
                    utt.main
                        .content
                        .bullet
                        .as_ref()
                        .and_then(talkbank_model::BulletState::as_parsed)
                        .map(|b| (b.timing.start_ms, b.timing.end_ms)),
                );
            }
        }

        assert_eq!(
            actual_timing.len(),
            expected.len(),
            "utterance count should match"
        );

        // Check each utterance
        let mut timed_count = 0;
        let mut coverage_regressions = Vec::new();
        let mut timing_regressions = Vec::new();
        for (i, (actual, exp)) in actual_timing.iter().zip(expected.iter()).enumerate() {
            let old_had_timing = exp.start_ms.is_some();
            let new_has_timing = actual.is_some();

            if new_has_timing {
                timed_count += 1;
            }

            if old_had_timing && !new_has_timing {
                coverage_regressions.push(format!(
                    "  U{} {}: expected {}-{}, ba3 has NONE: {}",
                    i + 1,
                    exp.speaker,
                    exp.start_ms.unwrap(),
                    exp.end_ms.unwrap(),
                    &exp.text[..exp.text.len().min(60)]
                ));
                continue;
            }

            if let (Some(actual), Some(start_ms), Some(end_ms)) = (actual, exp.start_ms, exp.end_ms)
                && !spans_roughly_agree(*actual, (start_ms, end_ms))
            {
                timing_regressions.push(format!(
                    "  U{} {}: expected {}-{}, ba3 got {}-{}: {}",
                    i + 1,
                    exp.speaker,
                    start_ms,
                    end_ms,
                    actual.0,
                    actual.1,
                    &exp.text[..exp.text.len().min(60)]
                ));
            }
        }

        // Declined deliberately: (utterance ordinal, the endpoint no reading
        // of the ASR stream contains). See the doc comment.
        let declined = [
            (4, MissingUtrEndpoints::First),
            (10, MissingUtrEndpoints::Last),
        ];
        let UtrAlignmentEvidence::Global { plan } = &result.alignment else {
            panic!("global plan");
        };
        for (index, endpoint) in declined {
            assert!(
                matches!(
                    plan.utterances[index],
                    UtrUtteranceAlignmentEvidence::InteriorOnly { missing_endpoints, .. }
                        if missing_endpoints == endpoint
                ),
                "U{} must be declined for its {endpoint:?} endpoint, got {:?}",
                index + 1,
                plan.utterances[index]
            );
            assert_eq!(actual_timing[index], None, "U{} has no hint", index + 1);
        }
        coverage_regressions.retain(|line| {
            !declined
                .iter()
                .any(|(index, _)| line.starts_with(&format!("  U{} ", index + 1)))
        });

        let old_timed = expected.iter().filter(|e| e.start_ms.is_some()).count();

        // The goal: match or exceed old batchalign's coverage, apart from the
        // declined crops, which are pinned above.
        assert!(
            coverage_regressions.is_empty() && timed_count + declined.len() >= old_timed,
            "UTR regression: old batchalign timed {old_timed}/{total} utterances, \
             ba3 only timed {timed_count}/{total}.\n\
             Regressions ({n_reg}):\n{details}",
            total = expected.len(),
            n_reg = coverage_regressions.len(),
            details = coverage_regressions.join("\n")
        );

        assert!(
            timing_regressions.is_empty(),
            "UTR timing regression on 407 trimmed fixture.\n\
             Expected the restored global-DP path to stay in the same timing \
             neighborhood as the captured reference output.\n\
             Regressions ({n_reg}):\n{details}",
            n_reg = timing_regressions.len(),
            details = timing_regressions.join("\n")
        );

        // Also verify the overall result counters are consistent
        assert_eq!(
            result.injected + result.skipped + result.unmatched,
            expected.len(),
            "result counters should sum to total utterances"
        );
    }

    /// The two legacy-timed utterances the regression above no longer hints
    /// (U5, U11) have interior-only proof: an unproved first or last word,
    /// so no hint. Their neighbours' proved timings still bound where all of
    /// their words can be, and that bound reaches forced alignment as a
    /// search window, never as a bullet. Each window contains the legacy span.
    #[test]
    fn interior_only_regression_utterances_get_windows_containing_the_legacy_span() {
        let parser = TreeSitterParser::new().expect("parser");
        let mut chat = batchalign_transform::parse_source_with_parser(
            &parser,
            include_str!("../../../../../test-fixtures/utr_real_world_regression_input.cha"),
        )
        .admit(
            talkbank_model::model::TranscriptName::Named(
                talkbank_model::model::FileStem::from_path(std::path::Path::new(
                    "utr_real_world_regression_input.cha",
                ))
                .expect("fixture name"),
            ),
            &talkbank_model::NullErrorSink,
        )
        .expect("complete named fixture admission")
        .into_valid_file()
        .into_unchecked();
        let tokens: Vec<AsrTimingToken> = serde_json::from_str(include_str!(
            "../../../../../test-fixtures/utr_real_world_regression_tokens.json"
        ))
        .expect("tokens");
        let expected: Vec<ExpectedUtrFixture> = serde_json::from_str(include_str!(
            "../../../../../test-fixtures/utr_real_world_regression_expected.json"
        ))
        .expect("expected");
        let result = inject_spaced(&mut chat, &tokens);
        let UtrAlignmentEvidence::Global { plan } = &result.alignment else {
            panic!("global plan");
        };
        for index in [4, 10] {
            assert!(matches!(
                plan.utterances[index],
                UtrUtteranceAlignmentEvidence::InteriorOnly { .. }
            ));
            assert_eq!(utterance_bullets(&chat)[index], None, "no hint");
            let window = serde_json::to_value(&plan.search_envelopes[index]).expect("wire");
            assert_eq!(window["scope"]["kind"], "order_corridor");
            let (floor, ceiling) = (
                window["floor"]["ms"].as_u64().expect("floor"),
                window["ceiling"]["ms"].as_u64().expect("bounded ceiling"),
            );
            let legacy = &expected[index];
            assert!(
                floor <= legacy.start_ms.expect("legacy start")
                    && ceiling >= legacy.end_ms.expect("legacy end"),
                "U{} window [{floor},{ceiling}] contains the legacy span",
                index + 1
            );
        }
    }

    /// Guards: A key computed from a recording's carried metadata identity is
    /// byte-for-byte the key builds before 2026-12-04 stored recognition
    /// under, for whole-file and windowed UTR, so paid rows are found and
    /// carried rather than bought again.
    /// Kind: wire
    /// Not a type: The spelling is an external contract with rows already
    /// written to users' caches by earlier builds, which no type in this
    /// build can reach back and constrain.
    /// State: Pure key computation from authored identity parts; no cache,
    /// filesystem or recognizer is touched.
    /// Concurrency: Synchronous and allocation-only; the test owns every
    /// value it hashes.
    #[test]
    fn a_carried_utr_key_is_the_key_earlier_builds_stored() {
        let identity = super::super::MetadataIdentity::for_tests("/media/audio.wav", 1234, 5678);
        let tencent = crate::options::UtrEngine::HkTencent;
        assert_eq!(
            super::utr_asr_cache_key(identity.audio(), &tencent, "yue"),
            crate::chat_ops::CacheKey::from_content(
                "utr_asr_v2|tencent_utr|/media/audio.wav|1234|5678|yue"
            ),
        );
        assert_eq!(
            super::utr_asr_segment_cache_key(identity.audio(), &tencent, 0, 5000, "yue"),
            crate::chat_ops::CacheKey::from_content(
                "utr_asr_segment_v2|tencent_utr|/media/audio.wav|1234|5678|0|5000|yue"
            ),
        );
    }

    /// Guards: Submitted speech defines exact ordered windows, and windows
    /// collapsed by the measured recording bounds cannot reach extraction.
    /// Kind: transcript
    /// Not a type: Valid submitted timings can lie beyond an independently measured recording.
    /// State: Authored mixed-timing CHAT and two measured recording lengths.
    /// Concurrency: The census and recordings are owned by the test.
    #[test]
    fn window_admission_reports_exact_bounds_or_collapsed_runs() {
        let input =
            include_str!("../../../../../test-fixtures/fa_mixed_timed_untimed_interleaved.cha");
        let chat = parse_chat(input);
        let source = super::super::SourceBoundUtrInput::for_test(&chat);
        let UtrWindowPlan::Windows(windows) = source.plan_windows(&recording(60_000), 500).unwrap()
        else {
            panic!("both stretches fit in the recording");
        };
        let (first, rest) = windows.bounds();
        let bounds: Vec<_> = std::iter::once(&first)
            .chain(rest)
            .map(|window| (window.audio_start().get(), window.end().get()))
            .collect();
        assert_eq!(bounds, [(14_500, 20_500), (24_500, 40_500)]);
        assert!(matches!(
            source.plan_windows(&recording(1_000), 500).unwrap(),
            UtrWindowPlan::NoUsableWindows
        ));
    }

    #[test]
    fn test_find_untimed_windows_all_untimed() {
        let input = include_str!("../../../../../test-fixtures/fa_two_untimed_with_media.cha");
        let chat = parse_chat(input);
        let windows = super::find_untimed_windows(&chat, &recording(30000), 500)
            .expect("clamped windows lie inside the recording");
        assert_eq!(windows.len(), 1, "all untimed → one merged window");
        assert_eq!(windows[0].audio_start(), FileMs::new(0), "starts at 0");
        assert_eq!(
            windows[0].end(),
            FileMs::new(30000),
            "ends at total_audio_ms"
        );
    }
}
