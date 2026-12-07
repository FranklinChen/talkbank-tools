//! Splitting an over-budget utterance window at recovered word anchors.
//!
//! # The problem
//!
//! Orchestration limits requests to a configured audio budget. This is a
//! resource policy, not an intrinsic model limit. An utterance exceeding it
//! needs several requests under that policy.
//!
//! # The cure
//!
//! Utterance timing recovery (UTR) has usually heard many of the utterance's
//! words already: each `WordAnchor` says "this word ended at this instant".
//! [`AnchoredSplit::plan`] first cuts at the END of anchored words so
//! each admissible piece is aligned as its own request. Over-budget pieces
//! retain their words and refusal, without discarding their neighbours.
//! An unavailable piece's fully anchored last word can join a following
//! request, only if the preceding words stay unavailable. It is not dispatched
//! alone merely because its anchor has positive duration. Requests then borrow
//! surrounding words and audio within the same budget and supported run.
//! Anchors are source-bound lexical correspondences, not acoustic cut proofs.
//! Ownership stays disjoint even when model context overlaps.
//!
//! ```text
//!  window   |--------------------------- 40 s ---------------------------|
//!  anchors      a0   a1        a2      a3          a4        a5     a6
//!  cuts                         ^ (end of a2)        ^ (end of a4)
//!  pieces   |---- piece 0 -----|------ piece 1 ------|----- piece 2 -----|
//! ```
//!
//! The utterance stays ONE group (injection walks a group's words with one
//! cursor, so a group holding part of an utterance would desynchronize it);
//! the pieces are how that group is EXECUTED. See `crate::fa::units`.
//!
//! # When it refuses, and why that is evidence (A4)
//!
//! If two consecutive cut points (or a window edge and its nearest cut) are
//! farther apart than a declared window bound, no cut at an anchor can keep
//! both sides within that bound. This does not establish a model limit or
//! prove that UTR misplaced the utterance. Resource-driven planning must bind
//! each actual request to loaded-model evidence. Only an unavailable piece is left unaligned; the complete word
//! partition remains owned by the group, including unavailable pieces.
//!
//! # Tricky parts for a newcomer
//!
//! * The input is an [`OverBudgetWindow`], which only an over-budget window
//!   can become, so every split has at least two pieces.
//! * Each piece OWNS its words ([`NonEmptyWords`]), split off the utterance's
//!   list in order, and its window, split off the utterance window in order
//!   ([`FaWindow::split_at`]). Neither split can leave an empty side, so the
//!   pieces partition both the owned words and nominal window by construction.
//!   Their actual request windows may overlap after context expansion.
//! * Only anchors whose end lies strictly inside the window, on a word that
//!   is not the utterance's last, can be cuts.
//! * Equal cut instants (zero-length tokens) collapse to the later word, so
//!   no piece has zero duration.

use batchalign_transform::decisions::RefusedWindow;
#[cfg(test)]
use batchalign_transform::decisions::{SplitWindow, UnusableAnchors};
use talkbank_model::{UtteranceIdx, WordIdx};

use super::FaWord;
use super::coordinates::{FaWindow, FileMs, Ms};
use super::utr::AlignableWords;
#[cfg(test)]
use super::utr::{AnchorDisorder, AnchorLookup};

#[cfg(test)]
mod context;
mod partition;
pub use partition::{AnchoredPart, UnavailablePiece};

/// A window inside its recording that is longer than the engine budget.
///
/// Minted only by [`OverBudgetWindow::exceeding`]. It proves that a declared
/// geometric bound is exceeded, not that the loaded model cannot execute the
/// request. An aggregation target cannot supply resource-admission evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(test)]
pub(super) struct OverBudgetWindow {
    window: FaWindow,
    budget: Ms,
}

#[cfg(test)]
impl OverBudgetWindow {
    /// The window, when it is longer than `budget`.
    pub(super) fn exceeding(window: FaWindow, budget: Ms) -> Option<Self> {
        (window.len() > budget).then_some(Self { window, budget })
    }

    /// The `over_budget` refusal of this window.
    fn over_budget(self) -> RefusedWindow {
        RefusedWindow::OverBudget {
            start_ms: self.window.audio_start().get(),
            end_ms: self.window.end().get(),
            budget_ms: self.budget.0,
        }
    }

    /// The `anchors_unusable` refusal of this window, for `cause`.
    fn anchors_unusable(self, cause: UnusableAnchors) -> RefusedWindow {
        RefusedWindow::AnchorsUnusable {
            start_ms: self.window.audio_start().get(),
            end_ms: self.window.end().get(),
            budget_ms: self.budget.0,
            cause,
        }
    }
}

/// A non-empty run of consecutive words of one utterance, in order.
///
/// The first and last word are held beside the list, set where the list is
/// built, so they are answered without a fallible lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct NonEmptyWords {
    first: WordIdx,
    last: WordIdx,
    words: Vec<FaWord>,
}

impl NonEmptyWords {
    /// Copy a recorded source's nonempty word population without reopening
    /// admission or independently selecting its original word bounds.
    pub(super) fn from_recorded(source: super::grouping::SourceUtterance<'_>) -> Self {
        Self {
            first: source.first_word(),
            last: source.last_word(),
            words: source.words().to_vec(),
        }
    }

    pub(super) const fn first_word(&self) -> WordIdx {
        self.first
    }
    pub(super) const fn last_word(&self) -> WordIdx {
        self.last
    }
    /// The list, when it holds at least one word.
    pub(super) fn from_vec(words: Vec<FaWord>) -> Option<Self> {
        let (first, last) = match (words.first(), words.last()) {
            (Some(first), Some(last)) => (first.utterance_word_index, last.utterance_word_index),
            (None, _) | (Some(_), None) => return None,
        };
        Some(Self { first, last, words })
    }

    /// The words, in order.
    pub(super) fn as_slice(&self) -> &[FaWord] {
        &self.words
    }

    /// How many words.
    pub(super) fn count(&self) -> AlignableWords {
        AlignableWords::of(&self.words)
    }

    /// The list, for a group that holds its words as one vector.
    pub(super) fn into_vec(self) -> Vec<FaWord> {
        self.words
    }

    /// Split after `word`: the words up to and including it, and the rest.
    /// When either side would be empty the list comes back unchanged as the
    /// error, so the caller does not cut there.
    pub(super) fn split_after(mut self, word: WordIdx) -> Result<(Self, Self), Self> {
        let at = self
            .words
            .iter()
            .position(|candidate| candidate.utterance_word_index > word)
            .unwrap_or(self.words.len());
        let head_last = at
            .checked_sub(1)
            .and_then(|position| self.words.get(position))
            .map(|found| found.utterance_word_index);
        let tail_first = self.words.get(at).map(|found| found.utterance_word_index);
        match (head_last, tail_first) {
            (Some(head_last), Some(tail_first)) => {
                // `at` names an element (`tail_first` exists), so it is within
                // the list and `split_off` cannot panic.
                let tail = self.words.split_off(at);
                Ok((
                    Self {
                        first: self.first,
                        last: head_last,
                        words: self.words,
                    },
                    Self {
                        first: tail_first,
                        last: self.last,
                        words: tail,
                    },
                ))
            }
            (None, _) | (_, None) => Err(self),
        }
    }
}

/// One request's worth of an anchored split: its words and the window they
/// are aligned against. Constructible only by [`AnchoredSplit::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchoredPiece {
    /// All words supplied to the model, including borrowed context.
    words: NonEmptyWords,
    /// The nonempty subrange whose answer this piece owns.
    owned: std::ops::Range<usize>,
    ownership_window: FaWindow,
    window: FaWindow,
}

impl AnchoredPiece {
    /// A source/context admission already bound the words, owned range and
    /// both windows. Consumers cannot independently replace any of them.
    pub(super) fn from_resource_context(
        context: super::resource_partition::ResourceContext,
    ) -> Self {
        let (words, owned, ownership_window, window) = context.into_parts();
        Self {
            words,
            owned,
            ownership_window,
            window,
        }
    }
    pub(super) fn new(words: NonEmptyWords, window: FaWindow) -> Self {
        let owned = 0..words.as_slice().len();
        Self {
            words,
            owned,
            ownership_window: window,
            window,
        }
    }

    /// The piece's owned words, not its borrowed model context.
    #[must_use]
    pub fn words(&self) -> &[FaWord] {
        &self.words.as_slice()[self.owned.clone()]
    }

    /// The complete lexical context supplied to the model and cache key.
    #[must_use]
    pub fn request_words(&self) -> &[FaWord] {
        self.words.as_slice()
    }

    /// Owned positions within the model response. Only the planner constructs it.
    pub(crate) fn owned_range(&self) -> std::ops::Range<usize> {
        self.owned.clone()
    }

    /// The original partition's nominal span; not a hard acoustic boundary.
    #[must_use]
    pub const fn ownership_window(&self) -> FaWindow {
        self.ownership_window
    }

    /// The piece's first word, as its index among the utterance's words.
    #[must_use]
    pub fn first_word(&self) -> WordIdx {
        WordIdx::new(self.words.first.raw() + self.owned.start)
    }

    /// The piece's last word, likewise.
    #[must_use]
    pub fn last_word(&self) -> WordIdx {
        WordIdx::new(self.words.first.raw() + self.owned.end - 1)
    }

    /// The piece's audio window: within the engine budget, inside the
    /// utterance's window and so inside the recording.
    #[must_use]
    pub const fn window(&self) -> FaWindow {
        self.window
    }
}

/// Optional trailing context for one already admitted piece. Refusal consumes
/// the candidate and can only issue a smaller extension of this same input.
pub(super) struct TrailingContext<'source> {
    source: &'source AnchoredPiece,
    extra: std::num::NonZeroU64,
    refinement: TrailingRefinement,
}

enum TrailingRefinement {
    Initial,
    Reduced,
}

/// The issued context cannot propose itself again. It can only interpret a
/// refusal and issue a strictly smaller pending context.
pub(super) struct OfferedTrailingContext<'source>(TrailingContext<'source>);

impl<'source> TrailingContext<'source> {
    pub(super) fn bind(source: &'source AnchoredPiece, following: FileMs) -> Option<Self> {
        let following = following.min(FileMs::new(source.window.recording().duration().get()));
        let room = following.since(source.window.end()).0 / 2;
        Some(Self {
            source,
            extra: std::num::NonZeroU64::new(room.min(super::grouping::TRAILING_GAP_EXTENSION_MS))?,
            refinement: TrailingRefinement::Initial,
        })
    }

    pub(super) fn offer(self) -> (AnchoredPiece, OfferedTrailingContext<'source>) {
        let mut proposal = self.source.clone();
        let extension = Ms(self.extra.get());
        proposal.window = proposal.window.extend_by(extension);
        proposal.ownership_window = proposal.ownership_window.extend_by(extension);
        (proposal, OfferedTrailingContext(self))
    }
}

impl<'source> OfferedTrailingContext<'source> {
    /// Only a limit that shortening the audio can address grants another
    /// preparation. A sample ratio estimates the first smaller request.
    /// Further refusals halve the extension, so an estimate that rounds to
    /// almost the same size cannot create a linear chain of decoder work.
    pub(super) fn refine(
        self,
        constraint: crate::types::worker_v2::FaResourceConstraintV2,
    ) -> Option<TrailingContext<'source>> {
        use crate::types::worker_v2::{
            FaConstraintUnitV2 as Unit, FaPreparationRefusalV2 as Refusal,
            FaResourceConstraintV2 as Constraint,
        };
        let Self(context) = self;
        let current = context.extra.get();
        let extra = match (context.refinement, constraint) {
            (
                TrailingRefinement::Initial,
                Constraint::Model {
                    cause:
                        Refusal::ModelConstraint {
                            unit: Unit::AudioSamples,
                            provided,
                            maximum,
                            ..
                        },
                },
            ) if maximum < provided => {
                let base = context.source.window.len().0;
                let proposed = u128::from(base.saturating_add(current));
                let estimated = proposed * u128::from(maximum) / u128::from(provided);
                u64::try_from(estimated).ok()?.saturating_sub(base)
            }
            (
                _,
                Constraint::Model {
                    cause:
                        Refusal::ModelConstraint {
                            unit: Unit::AudioSamples | Unit::EncodedFrames,
                            ..
                        },
                }
                | Constraint::HostMemory { .. },
            ) => current / 2,
            _ => return None,
        };
        // The known prepared piece remains the fallback. This bound proposes
        // a candidate, and does not stand in for preparation of its audio.
        Some(TrailingContext {
            source: context.source,
            extra: std::num::NonZeroU64::new(extra.min(current - 1))?,
            refinement: TrailingRefinement::Reduced,
        })
    }
}

/// An over-budget utterance window, partitioned at anchored words into
/// request pieces and explicitly unavailable pieces.
///
/// The pieces' windows partition the utterance window (the first starts at
/// its start, each later one at the previous one's end, the last ends at its
/// end) and their words partition the utterance's words in order. `last` is a
/// field of its own, so there is always a last piece to pad.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchoredSplit {
    utterance: UtteranceIdx,
    window: FaWindow,
    budget: Ms,
    earlier: Vec<AnchoredPart>,
    last: AnchoredPart,
}

/// The pieces of a split, in order: a nameable type so a group can iterate
/// them without boxing.
pub type Pieces<'s> =
    std::iter::Chain<std::slice::Iter<'s, AnchoredPart>, std::iter::Once<&'s AnchoredPart>>;

/// Why an over-budget window could not be split.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(test)]
pub(super) enum SplitRefusal {
    /// UTR has nothing to say about this utterance.
    NotRecovered,
    /// UTR matched words, but none reliably enough to anchor.
    NoReliableMatch,
    /// UTR's anchors for this utterance were refused as a set.
    AnchorsRefused(AnchorDisorder),
    /// The anchors were read off a different word list than the one grouping
    /// holds. Cannot happen while UTR and grouping share `collect_fa_words`
    /// and nothing edits words between them; refused rather than trusted.
    AnchorsDescribeOtherWords {
        /// Alignable words when UTR matched the utterance.
        anchored: AlignableWords,
        /// Alignable words grouping extracted.
        utterance: AlignableWords,
    },
    /// Anchors exist, but none can be a cut: each lies on the last word or at
    /// or outside the window's edges.
    NoInteriorCut,
}

/// A candidate cut: after `word`, at the instant that word was heard ending.
#[derive(Debug, Clone, Copy)]
#[cfg(test)]
struct Cut {
    word: WordIdx,
    at: FileMs,
}

impl AnchoredSplit {
    /// Retain the original population when re-admitting historical geometry.
    pub(super) fn source_words(&self) -> NonEmptyWords {
        let first = match self.earlier.first() {
            Some(first) => first,
            None => &self.last,
        };
        NonEmptyWords {
            first: first.first_word(),
            last: self.last.last_word(),
            words: self
                .pieces()
                .flat_map(AnchoredPart::words)
                .cloned()
                .collect(),
        }
    }
    /// Plan the pieces for one over-budget utterance, or say why there are
    /// none.
    ///
    /// Consumes the utterance's words: on success the pieces own them. Greedy:
    /// each piece is extended to the furthest cut that keeps it within the
    /// budget.
    #[cfg(test)]
    pub(super) fn plan(
        over: OverBudgetWindow,
        utterance: UtteranceIdx,
        words: NonEmptyWords,
        anchors: AnchorLookup<'_>,
    ) -> Result<Self, SplitRefusal> {
        let OverBudgetWindow { window, budget } = over;
        let anchors = match anchors {
            AnchorLookup::NotRecovered => return Err(SplitRefusal::NotRecovered),
            AnchorLookup::NoReliableMatch => return Err(SplitRefusal::NoReliableMatch),
            AnchorLookup::Refused(disorder) => {
                return Err(SplitRefusal::AnchorsRefused(*disorder));
            }
            AnchorLookup::Anchored(anchors) => anchors,
        };
        let count = words.count();
        if anchors.alignable_words() != count {
            return Err(SplitRefusal::AnchorsDescribeOtherWords {
                anchored: anchors.alignable_words(),
                utterance: count,
            });
        }

        // Interior cuts, strictly increasing in time. Anchors are admitted
        // monotone, so their ends never decrease; an equal end replaces the
        // previous cut with the later word, so no piece is zero-length.
        let mut cuts: Vec<Cut> = Vec::new();
        for anchor in anchors.anchors() {
            let inside = window.audio_start() < anchor.end() && anchor.end() < window.end();
            if count.is_last(anchor.word()) || !inside {
                continue;
            }
            let cut = Cut {
                word: anchor.word(),
                at: anchor.end(),
            };
            match cuts.last_mut() {
                Some(previous) if previous.at == cut.at => *previous = cut,
                Some(_) | None => cuts.push(cut),
            }
        }
        if cuts.is_empty() {
            return Err(SplitRefusal::NoInteriorCut);
        }

        // Greedy: cut at a candidate exactly when the NEXT boundary would put
        // the current piece over budget. A cut is taken only when both the
        // window and the words split there with something on each side; a cut
        // that cannot is skipped. Each resulting piece is admitted separately:
        // a wide gap cannot erase a bounded prefix, interior piece or suffix.
        let mut earlier = Vec::new();
        let mut rest_window = window;
        let mut rest_words = words;
        for (position, cut) in cuts.iter().enumerate() {
            let next_boundary = cuts.get(position + 1).map_or(window.end(), |next| next.at);
            if next_boundary.since(rest_window.audio_start()) <= budget {
                continue;
            }
            let Ok((piece_window, after_window)) = rest_window.split_at(cut.at) else {
                continue;
            };
            match rest_words.split_after(cut.word) {
                Ok((piece_words, after_words)) => {
                    earlier.push(AnchoredPart::admit(piece_words, piece_window, budget));
                    rest_window = after_window;
                    rest_words = after_words;
                }
                Err(unsplit) => rest_words = unsplit,
            }
        }
        earlier.push(AnchoredPart::admit(rest_words, rest_window, budget));
        let mut earlier = context::plan(earlier, anchors, budget);
        let Some(last) = earlier.pop() else {
            return Err(SplitRefusal::NoInteriorCut);
        };

        Ok(Self {
            utterance,
            window,
            budget,
            earlier,
            last,
        })
    }

    /// [`AnchoredSplit::plan`] for a test of a consumer (dispatch, injection)
    /// that needs a real split; panics if the fixture does not split.
    #[cfg(test)]
    pub(crate) fn plan_for_test(
        window: FaWindow,
        budget: Ms,
        words: Vec<FaWord>,
        anchors: AnchorLookup<'_>,
    ) -> Self {
        let over =
            OverBudgetWindow::exceeding(window, budget).expect("fixture window is over budget");
        let words = NonEmptyWords::from_vec(words).expect("fixture words");
        let utterance = words.as_slice()[0].utterance_index;
        Self::plan(over, utterance, words, anchors).expect("fixture anchors split the window")
    }

    /// The utterance the pieces belong to.
    #[must_use]
    pub const fn utterance(&self) -> &UtteranceIdx {
        &self.utterance
    }

    /// The whole utterance window the pieces partition.
    #[must_use]
    pub const fn window(&self) -> FaWindow {
        self.window
    }

    /// The pieces, in word and time order.
    pub fn pieces(&self) -> Pieces<'_> {
        self.earlier.iter().chain(std::iter::once(&self.last))
    }

    /// How many pieces: at least two.
    #[must_use]
    pub const fn piece_count(&self) -> usize {
        self.earlier.len() + 1
    }

    /// Pad the last piece into the silence before the next utterance, as a
    /// single group's window is padded, but never past the budget: half the
    /// gap, at most `max_extension`, at most what keeps the last piece within
    /// the budget, and never past the recording.
    #[cfg(test)]
    pub(super) fn extend_into_trailing_gap(&mut self, next_start: FileMs, max_extension: Ms) {
        let AnchoredPart::Request(last) = &mut self.last else {
            return;
        };
        let gap = next_start.since(last.window.end());
        let headroom = self.budget.0.saturating_sub(last.window.len().0);
        let extension = Ms((gap.0 / 2).min(max_extension.0).min(headroom));
        last.window = last.window.extend_by(extension);
        last.ownership_window = last.ownership_window.extend_by(extension);
        self.window = self.window.extend_by(extension);
    }

    /// The decision recording that this window was aligned in pieces.
    #[cfg(test)]
    pub(super) const fn decision(&self) -> SplitWindow {
        SplitWindow {
            start_ms: self.window.audio_start().get(),
            end_ms: self.window.end().get(),
            budget_ms: self.budget.0,
            pieces: self.piece_count(),
        }
    }
}

#[cfg(test)]
impl SplitRefusal {
    /// The one conversion from a failed split to its evidence form.
    ///
    /// The mapping, all of it durable data:
    /// - `NotRecovered` -> `over_budget`: recovery has nothing to say about
    ///   this utterance, so the window is simply too long.
    /// - `NoReliableMatch`, `AnchorsRefused`, `AnchorsDescribeOtherWords`,
    ///   `NoInteriorCut` -> `anchors_unusable` with the matching cause:
    ///   recovery matched this utterance and its evidence could not be used.
    pub(super) fn into_refused_window(self, over: OverBudgetWindow) -> RefusedWindow {
        match self {
            Self::NotRecovered => over.over_budget(),
            Self::NoReliableMatch => over.anchors_unusable(UnusableAnchors::NoReliableAnchors),
            Self::AnchorsRefused(_) => over.anchors_unusable(UnusableAnchors::AnchorsRefused),
            Self::AnchorsDescribeOtherWords { .. } => {
                over.anchors_unusable(UnusableAnchors::AnchorsDescribeOtherWords)
            }
            Self::NoInteriorCut => over.anchors_unusable(UnusableAnchors::NoInteriorCut),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_ops::fa::coordinates::Recording;
    use crate::chat_ops::fa::utr::{UtteranceAnchors, WordAnchor};

    const BUDGET: Ms = Ms(15_000);

    fn recording() -> Recording {
        Recording::of_duration(Ms(1_000_000)).expect("non-empty")
    }

    fn over(start: u64, end: u64) -> OverBudgetWindow {
        let window =
            FaWindow::within(&recording(), FileMs::new(start), FileMs::new(end)).expect("inside");
        OverBudgetWindow::exceeding(window, BUDGET).expect("fixture windows are over budget")
    }

    fn words(count: usize) -> NonEmptyWords {
        NonEmptyWords::from_vec(
            (0..count)
                .map(|index| FaWord {
                    utterance_index: UtteranceIdx::new(0),
                    utterance_word_index: WordIdx::new(index),
                    text: format!("w{index}"),
                })
                .collect(),
        )
        .expect("fixture words are non-empty")
    }

    fn anchored(word_count: usize, anchors: &[(usize, u64, u64)]) -> UtteranceAnchors {
        UtteranceAnchors::fixture(
            word_count,
            anchors
                .iter()
                .map(|&(word, start, end)| WordAnchor::fixture(word, start, end))
                .collect(),
        )
        .expect("fixture anchors are monotone")
    }

    fn plan(
        window: OverBudgetWindow,
        words: NonEmptyWords,
        anchors: AnchorLookup<'_>,
    ) -> Result<AnchoredSplit, SplitRefusal> {
        AnchoredSplit::plan(window, UtteranceIdx::new(0), words, anchors)
    }

    /// The pieces as (word count, start, end), for comparison.
    fn shape(split: &AnchoredSplit) -> Vec<(usize, u64, u64)> {
        split
            .pieces()
            .map(|piece| {
                (
                    piece.words().len(),
                    piece.window().audio_start().get(),
                    piece.window().end().get(),
                )
            })
            .collect()
    }

    /// An in-budget window cannot be offered for splitting at all.
    #[test]
    fn only_an_over_budget_window_can_be_split() {
        let window =
            FaWindow::within(&recording(), FileMs::new(0), FileMs::new(15_000)).expect("inside");
        assert_eq!(OverBudgetWindow::exceeding(window, BUDGET), None);
    }

    /// Dense anchors: cuts land at anchored word ends, every piece is within
    /// budget, and the pieces partition both the words and the window.
    #[test]
    fn cuts_at_anchor_ends_and_partitions_words_and_window() {
        // 10 words over 0..40 s, one anchor per word, each 4 s long.
        let anchors = anchored(
            10,
            &(0..10)
                .map(|w| (w, w as u64 * 4_000, w as u64 * 4_000 + 3_500))
                .collect::<Vec<_>>(),
        );
        let split = plan(over(0, 40_000), words(10), AnchorLookup::Anchored(&anchors))
            .expect("dense anchors split");

        // Greedy: each piece runs to the furthest anchor end within 15 s of
        // its start (15.5 s is one anchor too far for the first piece).
        assert_eq!(
            shape(&split),
            vec![
                (3, 0, 11_500),
                (3, 11_500, 23_500),
                (3, 23_500, 35_500),
                (1, 35_500, 40_000),
            ]
        );
        let pieces: Vec<&AnchoredPart> = split.pieces().collect();
        assert!(
            pieces
                .iter()
                .all(|piece| matches!(piece, AnchoredPart::Request(_)))
        );
        assert!(pieces.iter().all(|piece| piece.window().len() <= BUDGET));
        let words_in_order: Vec<usize> = pieces
            .iter()
            .flat_map(|piece| piece.words())
            .map(|word| word.utterance_word_index.raw())
            .collect();
        assert_eq!(words_in_order, (0..10).collect::<Vec<_>>());
        for pair in pieces.windows(2) {
            assert_eq!(pair[0].window().end(), pair[1].window().audio_start());
            assert_eq!(pair[0].last_word().raw() + 1, pair[1].first_word().raw());
        }
        assert_eq!(pieces[0].window().audio_start(), FileMs::new(0));
        assert_eq!(pieces[3].window().end(), FileMs::new(40_000));
        assert_eq!(
            split.decision(),
            SplitWindow {
                start_ms: 0,
                end_ms: 40_000,
                budget_ms: 15_000,
                pieces: 4,
            }
        );
    }

    /// Refuse only the uncuttable range, preserving both bounded neighbours.
    #[test]
    fn a_gap_over_budget_is_refused_with_its_position() {
        let anchors = anchored(
            6,
            &[
                (0, 1_000, 2_000),
                (1, 2_000, 3_000),
                // Four minutes with nothing heard.
                (2, 243_000, 244_000),
                (3, 244_000, 245_000),
                (4, 245_000, 246_000),
            ],
        );
        let partition = plan(over(0, 250_000), words(6), AnchorLookup::Anchored(&anchors))
            .expect("an unavailable range does not discard its neighbours");
        let parts: Vec<_> = partition.pieces().collect();
        assert!(matches!(parts[0], AnchoredPart::Request(_)));
        assert!(matches!(parts[2], AnchoredPart::Request(_)));
        assert_eq!(
            shape(&partition),
            vec![(2, 0, 3000), (1, 3000, 244000), (3, 244000, 250000)]
        );
        let AnchoredPart::Unavailable(unavailable) = parts[1] else {
            panic!("uncuttable range")
        };
        assert_eq!(
            unavailable.refusal(),
            RefusedWindow::AnchorGap {
                start_ms: 3_000,
                end_ms: 244_000,
                budget_ms: 15_000,
                gap_start_ms: 3_000,
                gap_end_ms: 244_000,
            }
        );
    }

    /// Recovery saying nothing about the utterance is `over_budget`; recovery
    /// whose matches are unusable is `anchors_unusable` with its cause.
    #[test]
    fn unrecovered_and_unusable_anchors_are_told_apart() {
        let not_recovered = plan(over(0, 20_000), words(3), AnchorLookup::NotRecovered)
            .expect_err("nothing to cut at");
        assert_eq!(
            not_recovered.into_refused_window(over(0, 20_000)),
            RefusedWindow::OverBudget {
                start_ms: 0,
                end_ms: 20_000,
                budget_ms: 15_000,
            }
        );
        let fuzzy_only = plan(over(0, 20_000), words(3), AnchorLookup::NoReliableMatch)
            .expect_err("fuzzy matches are not anchors");
        assert_eq!(
            fuzzy_only.into_refused_window(over(0, 20_000)),
            RefusedWindow::AnchorsUnusable {
                start_ms: 0,
                end_ms: 20_000,
                budget_ms: 15_000,
                cause: UnusableAnchors::NoReliableAnchors,
            }
        );
    }

    /// An anchor on the last word, or at the window's edge, cannot be a cut:
    /// either would leave a piece with no words or no audio.
    #[test]
    fn anchors_on_the_last_word_or_window_edge_are_not_cuts() {
        let anchors = anchored(3, &[(0, 0, 0), (2, 19_000, 20_000)]);
        let refusal = plan(over(0, 20_000), words(3), AnchorLookup::Anchored(&anchors))
            .expect_err("no interior cut");
        assert_eq!(refusal, SplitRefusal::NoInteriorCut);
        assert_eq!(
            refusal.into_refused_window(over(0, 20_000)),
            RefusedWindow::AnchorsUnusable {
                start_ms: 0,
                end_ms: 20_000,
                budget_ms: 15_000,
                cause: UnusableAnchors::NoInteriorCut,
            }
        );
    }

    #[test]
    fn anchors_read_off_another_word_list_are_refused() {
        let anchors = anchored(4, &[(1, 5_000, 6_000)]);
        assert_eq!(
            plan(over(0, 20_000), words(3), AnchorLookup::Anchored(&anchors)),
            Err(SplitRefusal::AnchorsDescribeOtherWords {
                anchored: AlignableWords::of(&[(); 4]),
                utterance: AlignableWords::of(&[(); 3]),
            })
        );
    }

    /// Two anchors ending at the same instant make one cut, after the later
    /// word, so no piece has zero duration.
    #[test]
    fn equal_cut_instants_collapse_to_the_later_word() {
        let anchors = anchored(4, &[(0, 9_000, 10_000), (1, 10_000, 10_000)]);
        let split = plan(over(0, 20_000), words(4), AnchorLookup::Anchored(&anchors))
            .expect("one cut at 10 s");
        assert_eq!(shape(&split), vec![(2, 0, 10_000), (2, 10_000, 20_000)]);
    }

    /// The last piece is padded into the following silence like a single
    /// group, but only as far as the budget allows.
    #[test]
    fn trailing_padding_stops_at_the_budget() {
        let anchors = anchored(4, &[(1, 9_000, 10_000)]);
        let mut split = plan(over(0, 24_000), words(4), AnchorLookup::Anchored(&anchors))
            .expect("one cut at 10 s");
        // Ownership is 14 s, but the request borrows one second before it.
        // Context already fills the budget, so padding has no headroom.
        split.extend_into_trailing_gap(FileMs::new(28_000), Ms(1_500));
        assert_eq!(shape(&split), vec![(2, 0, 10_000), (2, 10_000, 24_000)]);
        assert_eq!(split.window().end(), FileMs::new(24_000));
        let AnchoredPart::Request(last) = &split.last else {
            panic!("last request")
        };
        assert_eq!(last.window().len(), Ms(15_000));
        assert_eq!(last.window().audio_start(), FileMs::new(9_000));
    }

    #[test]
    fn non_empty_words_split_only_with_words_on_both_sides() {
        let (head, tail) = words(3)
            .split_after(WordIdx::new(0))
            .expect("one word, then two");
        assert_eq!((head.first, head.last), (WordIdx::new(0), WordIdx::new(0)));
        assert_eq!((tail.first, tail.last), (WordIdx::new(1), WordIdx::new(2)));
        let whole = words(3)
            .split_after(WordIdx::new(2))
            .expect_err("nothing after the last word");
        assert_eq!(whole.as_slice().len(), 3);
    }

    #[test]
    fn anchored_tail_rescue_keeps_unknown_prefix_unrequested() {
        let anchors = anchored(
            6,
            &[
                (3, 15_750, 16_500),
                (4, 16_500, 17_250),
                (5, 17_250, 18_000),
            ],
        );
        let split =
            plan(over(0, 20_250), words(6), AnchorLookup::Anchored(&anchors)).expect("partition");
        assert_eq!(shape(&split), vec![(3, 0, 15_750), (3, 15_750, 20_250)]);
        let parts: Vec<_> = split.pieces().collect();
        assert!(matches!(parts[0], AnchoredPart::Unavailable(_)));
        assert!(matches!(parts[1], AnchoredPart::Request(_)));
        assert_eq!(parts[1].first_word().raw(), 3);
        assert_eq!(parts[1].last_word().raw(), 5);
    }

    #[test]
    fn anchored_tail_rescue_does_not_crop_unknown_words_into_requests() {
        // The prefix would fit only after a start cut. Do not turn it into
        // a request by treating an unproved preceding word end as observed.
        let anchors = anchored(3, &[(1, 14_750, 15_500)]);
        let split =
            plan(over(0, 20_000), words(3), AnchorLookup::Anchored(&anchors)).expect("partition");
        assert_eq!(shape(&split), vec![(2, 0, 15_500), (1, 15_500, 20_000)]);
        assert!(matches!(
            split.pieces().next(),
            Some(AnchoredPart::Unavailable(_))
        ));
    }

    #[test]
    fn anchored_tail_rescue_requires_a_positive_bounded_observation_and_prefix_words() {
        for (anchor_word, start, end) in [
            (1, 20_000, 20_000),
            (1, 20_000, 40_000),
            (0, 20_000, 21_000),
        ] {
            let anchors = anchored(3, &[(anchor_word, start, end)]);
            let split = plan(over(0, 60_000), words(3), AnchorLookup::Anchored(&anchors))
                .expect("partition");
            assert!(
                split
                    .pieces()
                    .all(|part| matches!(part, AnchoredPart::Unavailable(_)))
            );
            assert_eq!(split.pieces().flat_map(|part| part.words()).count(), 3);
        }
    }
}
