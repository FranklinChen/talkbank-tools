//! Utterance segmentation helpers.
//!
//! Splits a single utterance into multiple utterances based on word-level
//! assignments from a segmentation callback.
//!
//! Also provides types and functions for the server-side utseg orchestrator:
//! payload collection, cache key computation, and result application.
//!
//! ## Outcome model
//!
//! Every utterance visited by `collect_utseg_payloads` + `apply_utseg_results`
//! produces exactly one [`UtsegOutcome`]. It makes correct-by-design behavior
//! (e.g. single-word utterances that trivially need no segmentation) visible
//! as a typed `NotApplicable` outcome rather than invisible silent skip, and
//! making worker-response shape mismatches fail loudly as typed
//! `MisalignmentBug` diagnostics rather than being absorbed by defensive
//! index guards. Chatter owns structural partition admission and rebuilding.
//!
//! The utseg invariant is simpler than morphotag's: there is no tokenizer
//! realignment stage: the Python utseg worker is a per-word classifier
//! whose `assignments` return MUST have the same length as the input
//! `words`. A mismatch is always a worker-contract bug, not an expected
//! divergence class.

// Wildcard matches over closed enums are denied in this file, following
// chatter's per-file ratchet. The generic tier policy now belongs to Chatter's
// source-bound split API rather than a second BA3-specific owner.
#![deny(clippy::wildcard_enum_match_arm)]
// Test code is exempt, matching this crate's existing treatment of the panic
// lints: `other => panic!("unexpected {other:?}")` is how a test says a variant
// should be unreachable, and denying it there would push tests toward asserting
// less rather than more.
#![cfg_attr(test, allow(clippy::wildcard_enum_match_arm))]

use crate::decisions::LineIdx;
use std::collections::HashMap;

use batchalign_types::segmentation::{BoundaryTerminator, SegmentEnds, UtteranceSegmentation};
use serde::{Deserialize, Serialize};
use talkbank_model::ErrorFreeUtterance;
use talkbank_model::alignment::helpers::PositionalDomain;
#[cfg(test)]
use talkbank_model::model::Retrace;
use talkbank_model::model::{
    ChatFile, ContentStructure, DependentTier, Line, Utterance, UtteranceContent, Word, WordText,
    WordTextRefusal,
};
use talkbank_transform::utterance_split::{
    BoundaryTerminator as ChildEnding, EarlierChildEndings, InvalidatedTier, SplitOutcome,
    SplitRefusal, UtteranceSplitPlan,
};

use crate::asr_postprocess::{InitialCapSlot, InitialCapital, initial_cap_slot, initial_capital};
use crate::extract;
use talkbank_model::SpeakerCode;

// ---------------------------------------------------------------------------
// Wire types (match Python's UtsegBatchItem / UtsegResponse)
// ---------------------------------------------------------------------------

/// Input payload for a single utterance segmentation request.
///
/// Matches the Python `UtsegBatchItem` Pydantic model.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UtsegBatchItem {
    /// Tokenized words from the utterance.
    pub words: Vec<String>,
    /// Full utterance text (for constituency parsing).
    pub text: String,
}

/// Response from utterance segmentation inference.
///
/// Each element in `assignments` is a 0-based utterance group ID, parallel
/// to the `words` in the corresponding `UtsegBatchItem`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UtsegResponse {
    /// 0-based utterance group ID per word, parallel to `UtsegBatchItem::words`.
    pub assignments: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Typed outcome model (Wave 5 of the morphotag reconciliation architecture)
// ---------------------------------------------------------------------------

/// One utterance segmentation outcome.
///
/// Carries `utt_ordinal` and `speaker` so it can be converted to a
/// [`DecisionRecord`](crate::decisions::DecisionRecord) without further
/// context. `line_idx` is also available when needed, utseg is indexed
/// by `utt_ordinal` rather than `line_idx` to align with the existing
/// `HashMap<utt_ordinal, assignments>` dispatch map, but the two are
/// trivially interconvertible.
#[derive(Debug, Clone)]
pub struct UtsegOutcome {
    /// 0-based index of the utterance among all `Utterance` lines in the file.
    pub utt_ordinal: usize,
    /// Speaker code for the affected utterance.
    pub speaker: SpeakerCode,
    /// What happened on this utterance.
    pub kind: UtsegOutcomeKind,
}

/// The three possible utseg outcomes per utterance.
///
/// Expected absence and response mismatches have distinct variants.
#[derive(Debug, Clone)]
pub enum UtsegOutcomeKind {
    /// The utterance did not require segmentation.
    ///
    /// Most commonly this is a single-word utterance, a one-word
    /// utterance trivially occupies one segment, so utseg skips the
    /// worker call entirely. It is CORRECT behavior, not a silent skip.
    NotApplicable {
        /// Why this utterance was not dispatched.
        reason: UtsegNotApplicableReason,
    },
    /// Worker returned exactly N assignments for N input words. This checks
    /// response shape only; source-bound structural admission is still required.
    Aligned {
        /// The agreed word count on both sides.
        n_words: usize,
        /// Number of segments the utterance was split into.
        /// `1` means "all words assigned the same group" (no split).
        n_segments: usize,
    },
    /// Worker returned a response whose `assignments` length does not
    /// match the dispatched `words` length. This is always a
    /// worker-contract bug: the Python classifier is supposed to emit
    /// one assignment per input word.
    MisalignmentBug(UtsegMisalignmentDiagnostic),
}

/// Why an utterance was not dispatched to the utseg worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UtsegNotApplicableReason {
    /// The utterance had a single alignable word. Segmentation into one
    /// segment is trivial; the worker call is skipped for efficiency.
    SingleWord,
    /// The utterance had zero alignable words (filler-only, empty, etc.).
    /// Nothing to segment.
    Empty,
}

impl UtsegNotApplicableReason {
    /// Stable label for tracing and structured decision evidence.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SingleWord => "single_word",
            Self::Empty => "empty",
        }
    }
}

/// Diagnostic for an utseg misalignment bug, the worker did not return
/// the contract-required number of assignments.
#[derive(Debug, Clone)]
pub struct UtsegMisalignmentDiagnostic {
    /// Number of words sent to the worker.
    pub expected_assignments: usize,
    /// Number of assignments the worker actually returned.
    pub actual_assignments: usize,
    /// The words that were sent, helps a developer reproduce the case.
    pub words: Vec<String>,
}

impl UtsegOutcome {
    /// Convert into a [`DecisionRecord`](crate::decisions::DecisionRecord)
    /// for tracing and structured evidence. Aligned outcomes return `None`:
    /// happy-path utterances should not flood the reporting surface.
    #[must_use]
    pub fn to_decision_record(&self, line_idx: usize) -> Option<crate::decisions::DecisionRecord> {
        use crate::decisions::{DecisionRecord, DecisionStrategy, UtsegStrategy};
        match &self.kind {
            UtsegOutcomeKind::Aligned { .. } => None,
            UtsegOutcomeKind::NotApplicable { reason } => Some(DecisionRecord {
                line_idx: LineIdx::new(line_idx),
                speaker: self.speaker.as_str().to_string(),
                strategy: DecisionStrategy::Utseg(UtsegStrategy::NotApplicable),
                reason: format!("reason={}", reason.as_str()),
                needs_review: false,
            }),
            UtsegOutcomeKind::MisalignmentBug(diag) => Some(DecisionRecord {
                line_idx: LineIdx::new(line_idx),
                speaker: self.speaker.as_str().to_string(),
                strategy: DecisionStrategy::Utseg(UtsegStrategy::MisalignmentBug),
                reason: format!(
                    "expected_assignments={} actual_assignments={} words={:?}",
                    diag.expected_assignments, diag.actual_assignments, diag.words,
                ),
                needs_review: true,
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Payload collection
// ---------------------------------------------------------------------------

/// Result of [`collect_utseg_payloads`]: batch items to dispatch plus
/// typed outcomes for every utterance that was not dispatched.
///
/// Mirrors the shape of
/// [`PayloadCollection`](crate::morphosyntax::payloads::PayloadCollection)
/// from Wave 1. Utterances fall into one of two mutually-exclusive sets:
/// `batch_items` (will be sent to the worker) and `not_applicable`
/// (will not be dispatched; correct).
pub struct UtsegPayloadCollection {
    /// Utterances that will be sent to the utseg worker.
    pub batch_items: Vec<(usize, UtsegBatchItem)>,
    /// Utterances that were classified as `NotApplicable` and not dispatched,
    /// each carrying a structured reason.
    pub not_applicable: Vec<UtsegOutcome>,
}

/// Collect utseg payloads from all multi-word utterances in a `ChatFile`.
///
/// Single-word and empty utterances are classified as
/// [`UtsegNotApplicableReason::SingleWord`] / `Empty` and returned as
/// [`UtsegOutcome::NotApplicable`] entries, no worker call, no silent
/// skip.
#[must_use]
pub fn collect_utseg_payloads(chat_file: &ChatFile) -> UtsegPayloadCollection {
    let mut batch_items = Vec::new();
    let mut not_applicable = Vec::new();
    let mut utt_idx = 0usize;

    for line in chat_file.lines().iter() {
        let utt = match line {
            Line::Utterance(u) => u,
            // Only utterances are segmented. An unreadable line or a
            // recovery record cannot occur in an admitted file; they are
            // named so a new kind of line is a compile error here.
            Line::Header(_) | Line::Unreadable(_) | Line::Record(_) => continue,
        };

        let mut words = Vec::new();
        extract::collect_utterance_content(
            &utt.main.content.content,
            PositionalDomain::Mor,
            &mut words,
        );

        let speaker = SpeakerCode::new(utt.main.speaker.as_str());
        match words.len() {
            0 => {
                not_applicable.push(UtsegOutcome {
                    utt_ordinal: utt_idx,
                    speaker,
                    kind: UtsegOutcomeKind::NotApplicable {
                        reason: UtsegNotApplicableReason::Empty,
                    },
                });
            }
            1 => {
                not_applicable.push(UtsegOutcome {
                    utt_ordinal: utt_idx,
                    speaker,
                    kind: UtsegOutcomeKind::NotApplicable {
                        reason: UtsegNotApplicableReason::SingleWord,
                    },
                });
            }
            _ => {
                // Single pass: build both `text` (space-joined) and `word_texts` together
                let mut text = String::new();
                let mut word_texts = Vec::with_capacity(words.len());
                for (i, w) in words.iter().enumerate() {
                    if i > 0 {
                        text.push(' ');
                    }
                    let s = w.text.as_str();
                    text.push_str(s);
                    word_texts.push(s.to_string());
                }

                batch_items.push((
                    utt_idx,
                    UtsegBatchItem {
                        words: word_texts,
                        text,
                    },
                ));
            }
        }

        utt_idx += 1;
    }

    UtsegPayloadCollection {
        batch_items,
        not_applicable,
    }
}

/// Validate one utseg worker response against the dispatched batch item.
///
/// Returns the classified outcome kind. [`UtsegOutcomeKind::MisalignmentBug`]
/// is emitted when the worker's `assignments` vector has a different
/// length than the dispatched `words`, always a worker-contract bug.
#[must_use]
pub fn validate_utseg_response(
    batch_item: &UtsegBatchItem,
    response: &UtsegResponse,
) -> UtsegOutcomeKind {
    let expected = batch_item.words.len();
    let actual = response.assignments.len();
    if expected != actual {
        return UtsegOutcomeKind::MisalignmentBug(UtsegMisalignmentDiagnostic {
            expected_assignments: expected,
            actual_assignments: actual,
            words: batch_item.words.clone(),
        });
    }
    // Count distinct segment IDs in the assignments to report n_segments.
    let mut distinct = std::collections::BTreeSet::new();
    for &a in &response.assignments {
        distinct.insert(a);
    }
    UtsegOutcomeKind::Aligned {
        n_words: expected,
        n_segments: distinct.len(),
    }
}

// ---------------------------------------------------------------------------
// Result application
// ---------------------------------------------------------------------------

/// A dependent tier invalidated while applying an admitted utterance partition.
#[derive(Debug, Clone)]
pub struct UtsegTierInvalidation {
    utterance_ordinal: usize,
    tier_index: usize,
    tier_kind: String,
    reason: talkbank_transform::utterance_split::TierInvalidationReason,
}

impl UtsegTierInvalidation {
    /// Original utterance ordinal, before any split.
    #[must_use]
    pub const fn utterance_ordinal(&self) -> usize {
        self.utterance_ordinal
    }
    /// Position of the original dependent tier.
    #[must_use]
    pub const fn tier_index(&self) -> usize {
        self.tier_index
    }
    /// Label derived from the original typed tier.
    #[must_use]
    pub fn tier_kind(&self) -> &str {
        &self.tier_kind
    }
    /// Why the shared partition owner refused reuse.
    #[must_use]
    pub const fn reason(&self) -> talkbank_transform::utterance_split::TierInvalidationReason {
        self.reason
    }
}

/// Evidence that a proposed split was refused and the source was kept whole.
#[derive(Debug)]
pub struct RetainedSeparatorCut {
    utterance_ordinal: usize,
    content_index: usize,
}

impl RetainedSeparatorCut {
    /// Zero-based utterance ordinal in the exact input, before splicing.
    pub const fn utterance_ordinal(&self) -> usize {
        self.utterance_ordinal
    }

    /// Zero-based main-tier content index of the stranded separator.
    pub const fn content_index(&self) -> usize {
        self.content_index
    }
}

/// What applying a segmentation did to the file, in original source order.
#[derive(Debug)]
pub struct UtsegApplied {
    /// Dependent tiers a split invalidated.
    pub invalidated: Vec<UtsegTierInvalidation>,
    /// Whole source utterances retained because a proposed cut strands a separator.
    pub retained_separator_cuts: Vec<RetainedSeparatorCut>,
}

/// A proposed segmentation that cannot be applied without changing source structure.
#[derive(Debug, thiserror::Error)]
pub enum UtsegApplyRefusal {
    /// A source-bound split could not preserve this utterance.
    #[error("utterance {utterance_ordinal} partition refused: {source}")]
    Partition {
        /// The original source ordinal.
        utterance_ordinal: usize,
        /// The shared CHAT partition owner's typed refusal.
        #[source]
        source: talkbank_transform::utterance_split::SplitRefusal,
    },
    /// The supplied map refers to an utterance the split was not given: one
    /// the source does not have, or one held out of the stage, which was
    /// never collected for it.
    #[error("segmentation references utterance {0}, which the split was not given")]
    UnknownUtterance(usize),
    /// A child's utterance-initial capital is not word text although every
    /// character of it is in the model's word-segment class. The capital is
    /// judged by that class first (a capital outside it is declined, and the
    /// word keeps its spelling), so this names a disagreement between the
    /// class and the word text constructor, never anything in the transcript.
    #[error(
        "utterance {utterance_ordinal}: the initial capital of a split child is not word text: {source}"
    )]
    InitialCapital {
        /// The original source ordinal.
        utterance_ordinal: usize,
        /// The model's refusal of the capitalized text.
        #[source]
        source: WordTextRefusal,
    },
}

/// How the new children of a split are finished, decided once per file from
/// its language declaration.
///
/// Read through the model's one admission of `@Languages` (the same one
/// morphotag and WER normalization read), so an unusable header is refused
/// here as it is there rather than read as its first code. The only
/// constructor is [`Self::for_file`], so a split cannot finish its children
/// under some other file's declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitChildConvention(Convention);

/// The two states a file's declaration leaves a split in.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Convention {
    /// The file declares its languages. A child whose every uttered word is
    /// marked for one other declared language becomes an utterance in that
    /// language (`[- eng]`), as Chatter's E255 requires; children of an
    /// English-primary file that begin a new utterance take an initial
    /// capital, as the pre-CHAT pass writes every utterance it makes. Until
    /// 2026-11-03 no capital followed a post-CHAT split; until 2026-12-08 a
    /// child of `@s:eng` words kept its word markers and was refused.
    Declared(talkbank_model::model::DeclaredLanguages),
    /// No usable declaration: children keep their words as the source spells
    /// them, and no switch is rewritten, since no language is declared to
    /// rewrite to.
    Undeclared,
}

impl SplitChildConvention {
    /// The convention `chat_file`'s language declaration asks for.
    pub fn for_file(chat_file: &ChatFile) -> Self {
        use talkbank_model::LanguageDeclarationError;
        match chat_file.language_declaration() {
            Ok(declared) => Self(Convention::Declared(declared.to_owned())),
            Err(LanguageDeclarationError::Absent) => Self(Convention::Undeclared),
            Err(
                error @ (LanguageDeclarationError::Empty
                | LanguageDeclarationError::Rejected
                | LanguageDeclarationError::Repeated),
            ) => {
                tracing::warn!(%error, "split children keep their spelling because language metadata is unusable");
                Self(Convention::Undeclared)
            }
        }
    }

    /// Finish child `index` of a split (0 begins where the source did): the
    /// one transition from a rebuilt child to a line of the file.
    fn finish(&self, mut child: Utterance, index: usize) -> Result<FinishedChild, WordTextRefusal> {
        match &self.0 {
            Convention::Declared(declared) => {
                let declared = declared.as_ref();
                if index > 0 && declared.primary().as_str() == "eng" {
                    capitalize_child_initial(&mut child)?;
                }
                // A child is a new utterance, so a run of `@s:LANG` words that
                // was a code switch inside its source can be the whole of it.
                if let Some(rewrite) = child.language_switch_rewrite(declared) {
                    rewrite.apply();
                }
            }
            Convention::Undeclared => {}
        }
        Ok(FinishedChild(child))
    }
}

/// A split child finished under its file's [`SplitChildConvention`]: the only
/// form in which a child reaches the target document, so a child that missed
/// its capital or its language rewrite cannot be spliced.
#[derive(Debug, Clone)]
pub struct FinishedChild(Utterance);

/// Every split a segmentation asks for, planned from lent error-free
/// utterances before any line of the target document changes.
///
/// Chatter's split plans take only an [`ErrorFreeUtterance`], so an utterance
/// of a recovered or unjudged model has no route to a split. Planning borrows
/// the admitted owner of those utterances; the children it makes are owned,
/// so the borrow ends here and the target's lines can then be consumed by
/// [`Self::splice`]. A refusal can only happen while planning, so no refusal
/// can leave a partially split document.
pub struct PlannedSplits {
    /// The children of each split utterance, by its ordinal in the target.
    children: HashMap<usize, Vec<FinishedChild>>,
    /// Dependent tiers the splits could not carry, in input order.
    invalidated: Vec<UtsegTierInvalidation>,
    retained_separator_cuts: Vec<RetainedSeparatorCut>,
}

impl PlannedSplits {
    /// Plan the splits `segmentations` names (keyed by an utterance's ordinal
    /// in the target document) from `sources`, each lent utterance paired
    /// with that ordinal.
    ///
    /// For an admitted document the pairing is its own utterances in order;
    /// a localized document pairs its admitted remainder's utterances with
    /// the target ordinals that are not held out. A segmentation keyed to an
    /// ordinal no source carries is refused, never ignored.
    ///
    /// # Errors
    ///
    /// A leading-separator refusal retains its source in the plan. Other
    /// partition refusals stop the plan. [`UtsegApplyRefusal::UnknownUtterance`]
    /// stops it when a segmentation
    /// names an utterance the split was not given.
    pub fn plan<'source>(
        convention: &SplitChildConvention,
        sources: impl IntoIterator<Item = (usize, ErrorFreeUtterance<'source>)>,
        segmentations: &HashMap<usize, UtteranceSegmentation>,
    ) -> Result<Self, UtsegApplyRefusal> {
        let mut children = HashMap::new();
        let mut invalidated = Vec::new();
        let mut retained_separator_cuts = Vec::new();
        // The ordinals a lent source consumed a segmentation for.
        let mut consumed = std::collections::HashSet::new();
        for (ordinal, source) in sources {
            let Some(segmentation) = segmentations.get(&ordinal) else {
                continue;
            };
            consumed.insert(ordinal);
            match split_source(source, segmentation, convention, ordinal)? {
                // One child: the source stands exactly as it is, with every
                // dependent tier, so its line is not replaced.
                FinishedSplit::Unchanged => {}
                FinishedSplit::RetainedSeparatorCut(cut) => {
                    retained_separator_cuts.push(cut);
                }
                FinishedSplit::Split {
                    children: split,
                    losses,
                } => {
                    invalidated.extend(losses.into_iter().map(|loss| UtsegTierInvalidation {
                        utterance_ordinal: ordinal,
                        tier_index: loss.index(),
                        tier_kind: loss.tier().kind().to_owned(),
                        reason: loss.reason(),
                    }));
                    children.insert(ordinal, split);
                }
            }
        }
        // A segmentation no lent source consumed names an utterance the split
        // was not given: report the lowest such ordinal.
        if let Some(&missing) = segmentations
            .keys()
            .filter(|ordinal| !consumed.contains(*ordinal))
            .min()
        {
            return Err(UtsegApplyRefusal::UnknownUtterance(missing));
        }
        Ok(Self {
            children,
            invalidated,
            retained_separator_cuts,
        })
    }

    /// What the splits lost, apart from the children that replace their
    /// sources, which the target's lines then take.
    #[must_use]
    pub fn into_parts(self) -> (UtsegApplied, SplitChildren) {
        (
            UtsegApplied {
                invalidated: self.invalidated,
                retained_separator_cuts: self.retained_separator_cuts,
            },
            SplitChildren(self.children),
        )
    }
}

/// The children of each split utterance, by its ordinal in the target, ready
/// to replace their sources in the target's own lines.
pub struct SplitChildren(HashMap<usize, Vec<FinishedChild>>);

impl SplitChildren {
    /// Where target utterance `ordinal`, which no split replaced, stands in
    /// the spliced output: moved down by the extra children of every split
    /// before it.
    #[must_use]
    pub fn whole_output_ordinal(&self, ordinal: usize) -> usize {
        ordinal
            + self
                .0
                .iter()
                .filter(|(split, _)| **split < ordinal)
                .map(|(_, children)| children.len() - 1)
                .sum::<usize>()
    }

    /// Replace each split utterance of the target's `lines` by its children,
    /// keeping every other line as it is.
    #[must_use]
    pub fn splice(mut self, lines: Vec<Line>) -> Vec<Line> {
        let Ok(lines) = splice_utterances(
            lines,
            |ordinal, utterance| -> Result<_, std::convert::Infallible> {
                Ok(match self.0.remove(&ordinal) {
                    Some(children) => children
                        .into_iter()
                        .map(|FinishedChild(child)| child)
                        .collect(),
                    None => vec![*utterance],
                })
            },
        );
        lines
    }
}

/// A line a document is rebuilt from by [`splice_utterances`]: an owned line
/// the rebuild consumes, or one lent by an admitted document it must not.
pub trait SpliceLine {
    /// How the rebuild receives one of this line's utterances.
    type Utterance;
    /// The utterance this line holds, or the line to keep as it is.
    ///
    /// # Errors
    ///
    /// `Err` carries a non-utterance line, owned, for the rebuilt document.
    fn into_utterance(self) -> Result<Self::Utterance, Line>;
}

impl SpliceLine for Line {
    type Utterance = Box<Utterance>;
    fn into_utterance(self) -> Result<Box<Utterance>, Line> {
        match self {
            Self::Utterance(utterance) => Ok(utterance),
            line @ (Self::Header(_) | Self::Unreadable(_) | Self::Record(_)) => Err(line),
        }
    }
}

impl<'line> SpliceLine for &'line Line {
    type Utterance = &'line Utterance;
    fn into_utterance(self) -> Result<&'line Utterance, Line> {
        match self {
            Line::Utterance(utterance) => Ok(utterance),
            // Only a non-utterance line of a lent document is copied.
            line @ (Line::Header(_) | Line::Unreadable(_) | Line::Record(_)) => Err(line.clone()),
        }
    }
}

/// Rebuild a document's lines: each utterance, in order and numbered by its
/// ordinal among the utterances, becomes what `replace` makes of it (itself,
/// relabeled, or the children of a split); every other line is kept where it
/// stands. The one rebuild utterance segmentation and diarization share.
///
/// # Errors
///
/// The first error `replace` returns.
pub fn splice_utterances<L: SpliceLine, E>(
    lines: impl IntoIterator<Item = L>,
    mut replace: impl FnMut(usize, L::Utterance) -> Result<Vec<Utterance>, E>,
) -> Result<Vec<Line>, E> {
    let lines = lines.into_iter();
    let mut rebuilt = Vec::with_capacity(lines.size_hint().0);
    let mut ordinal = 0usize;
    for line in lines {
        match line.into_utterance() {
            Ok(utterance) => {
                rebuilt.extend(
                    replace(ordinal, utterance)?
                        .into_iter()
                        .map(|child| Line::Utterance(Box::new(child))),
                );
                ordinal += 1;
            }
            Err(kept) => rebuilt.push(kept),
        }
    }
    Ok(rebuilt)
}

/// Apply all proposed splits to an admitted document, consuming it.
///
/// The document's own error-free utterances are planned while borrowed. A
/// proposed leading separator keeps its whole source and is recorded. Once
/// the complete plan has admitted, the document's lines are rebuilt without
/// cloning the file. Other refusals stop before any line changes.
///
/// # Errors
///
/// See [`PlannedSplits::plan`].
pub fn apply_utseg_results(
    admitted: talkbank_model::validation::ValidChatFile,
    segmentations: &HashMap<usize, UtteranceSegmentation>,
) -> Result<(ChatFile, UtsegApplied), UtsegApplyRefusal> {
    use talkbank_model::ErrorFreeDocument;
    let planned = PlannedSplits::plan(
        &SplitChildConvention::for_file(admitted.document()),
        admitted
            .error_free_ref()
            .error_free_utterances()
            .enumerate(),
        segmentations,
    )?;
    let (applied, children) = planned.into_parts();
    let mut file = admitted.into_unchecked();
    file.edit_lines(|lines| children.splice(lines));
    Ok((file, applied))
}

/// What one source utterance became: itself, or finished children.
enum FinishedSplit<'source> {
    /// Every word named the same child; the source stands.
    Unchanged,
    /// The output must keep the source and record the refused separator cut.
    RetainedSeparatorCut(RetainedSeparatorCut),
    /// Two or more children, each finished under the file's convention, and
    /// the dependent tiers the split could not carry.
    Split {
        children: Vec<FinishedChild>,
        losses: Vec<InvalidatedTier<'source>>,
    },
}

/// Admit and execute one source's partition, then finish its children.
///
/// Chatter's plan ends every earlier child as the segmentation states (the
/// terminator its cut predicted, or a period where it stated none) and keeps
/// the parent's own terminator on the last, on the main tier and on the
/// child's `%wor` together; the plan counts the stated ends against the
/// boundaries itself. What is left here is the file's
/// [`SplitChildConvention`]: the capital and the language switch, the one
/// transition between a rebuilt child and a line of the file.
fn split_source<'source>(
    source: ErrorFreeUtterance<'source>,
    segmentation: &UtteranceSegmentation,
    convention: &SplitChildConvention,
    ordinal: usize,
) -> Result<FinishedSplit<'source>, UtsegApplyRefusal> {
    let stated: Vec<ChildEnding>;
    let endings = match segmentation.ends() {
        SegmentEnds::Predicted { cuts, .. } => {
            stated = cuts.iter().copied().map(child_ending).collect();
            EarlierChildEndings::Stated(&stated)
        }
        SegmentEnds::Unstated => EarlierChildEndings::Period,
    };
    // The segmentation constructors keep predicted endings parallel to
    // their cuts. Chatter checks the slot count, runs and indivisible
    // content before deciding whether the admitted cut strands a separator.
    let plan = match UtteranceSplitPlan::for_morphology(source, segmentation.assignments(), endings)
    {
        Ok(plan) => plan,
        Err(SplitRefusal::LeadingSeparator { content_index }) => {
            return Ok(FinishedSplit::RetainedSeparatorCut(RetainedSeparatorCut {
                utterance_ordinal: ordinal,
                content_index,
            }));
        }
        Err(
            source @ (SplitRefusal::SlotCount { .. }
            | SplitRefusal::DisjointGroup { .. }
            | SplitRefusal::IndivisibleContent { .. }
            | SplitRefusal::BoundaryTerminatorCount { .. }),
        ) => {
            return Err(UtsegApplyRefusal::Partition {
                utterance_ordinal: ordinal,
                source,
            });
        }
    };
    match plan.execute() {
        SplitOutcome::Unchanged => Ok(FinishedSplit::Unchanged),
        SplitOutcome::Split(split) => {
            let (children, losses) = split.into_parts();
            let children = children
                .into_iter()
                .enumerate()
                .map(|(index, child)| convention.finish(child, index))
                .collect::<Result<_, _>>()
                .map_err(|source| UtsegApplyRefusal::InitialCapital {
                    utterance_ordinal: ordinal,
                    source,
                })?;
            Ok(FinishedSplit::Split { children, losses })
        }
    }
}

/// The segmenter's terminator at a cut, as Chatter's plan states a child's
/// end: the same three sentence ends, matched exhaustively so a new one on
/// either side breaks compilation here.
const fn child_ending(predicted: BoundaryTerminator) -> ChildEnding {
    match predicted {
        BoundaryTerminator::Period => ChildEnding::Period,
        BoundaryTerminator::Question => ChildEnding::Question,
        BoundaryTerminator::Exclamation => ChildEnding::Exclamation,
    }
}

/// Capitalize the first word of a child that owns the utterance-initial
/// slot, under the pre-CHAT pass's rule, on the main tier and on the `%wor`
/// word that corroborates it (corroboration compares spellings exactly).
fn capitalize_child_initial(child: &mut Utterance) -> Result<(), WordTextRefusal> {
    let Some(content_index) = initial_cap_target(&child.main.content.content) else {
        return Ok(());
    };
    // The `%wor` slot of that content item, read from the projection the
    // partition itself used, before the main tier is changed; only a child
    // that carries a `%wor` tier needs it.
    let wor_slot = child.wor_tier().is_some().then(|| {
        child
            .main
            .wor_projection()
            .source_content()
            .position(|source| source.index() == content_index)
    });
    if let Some(item) = child
        .edit_tiers()
        .main
        .content
        .content
        .as_mut_slice()
        .get_mut(content_index)
    {
        capitalize_content_word(item)?;
    }
    let Some(Some(wor_slot)) = wor_slot else {
        return Ok(());
    };
    for tier in child.edit_tiers().dependent_tiers.iter_mut() {
        if let DependentTier::Wor(wor) = &mut tier.tier {
            // `rewrite_words` is the one in-place change of a tier's lexical
            // words; count them to reach the slot to capitalize. Its rewrite
            // cannot fail, so the slot's outcome is carried out of it.
            let mut lexical = 0usize;
            let mut capitalized = Ok(());
            wor.rewrite_words(|mut word| {
                if lexical == wor_slot {
                    capitalized = capitalize_word(&mut word);
                }
                lexical += 1;
                word
            });
            capitalized?;
        }
    }
    Ok(())
}

/// The index of the content item whose word takes the utterance-initial
/// capital, walking the items as the pre-CHAT pass walks its words: past a
/// retrace copy and past a non-owner, stopping without a capital at a letter
/// form, and at the first container this rule does not enter.
fn initial_cap_target(content: &[UtteranceContent]) -> Option<usize> {
    for (index, item) in content.iter().enumerate() {
        let word = match item.structure() {
            // The produced form: the spoken word of a replacement, not its
            // target.
            ContentStructure::Word(word) => word.words().next()?,
            // Retrace copies precede the word the speaker concluded with,
            // which is where the capital belongs; a leaf is not a word.
            ContentStructure::Retrace(_) | ContentStructure::Leaf(_) => continue,
            // A structure holding words of its own: the rule does not reach
            // inside it, so the child keeps its spelling.
            ContentStructure::Group(_) => return None,
        };
        // The word's CHAT spelling is what the pre-CHAT pass sees for the
        // same word (`&-um`, `xxx`, `www@k`), so the same decision applies.
        match initial_cap_slot(&word.to_chat()) {
            InitialCapSlot::NotOwner => continue,
            InitialCapSlot::Letters => return None,
            InitialCapSlot::Owner => return Some(index),
        }
    }
    None
}

/// Capitalize the word a content item holds: the three word spellings
/// [`initial_cap_target`] can name (the model has no mutable counterpart of
/// `structure`), and nothing else.
fn capitalize_content_word(item: &mut UtteranceContent) -> Result<(), WordTextRefusal> {
    if let UtteranceContent::Word(word) = item {
        capitalize_word(word)
    } else if let UtteranceContent::AnnotatedWord(annotated) = item {
        capitalize_word(&mut annotated.inner)
    } else if let UtteranceContent::ReplacedWord(replaced) = item {
        capitalize_word(&mut replaced.word)
    } else {
        Ok(())
    }
}

/// Uppercase the first character of a word's leading text element under the
/// pre-CHAT pass's rule ([`initial_capital`]): a word whose spelling opens with
/// anything but plain text (a shortening, a prosody mark), or that already
/// starts with something other than a lowercase letter, is left as it is.
///
/// # Errors
///
/// The model's refusal when it will not hold a capital its own word-segment
/// class admits, which leaves the word unchanged; see
/// [`UtsegApplyRefusal::InitialCapital`].
fn capitalize_word(word: &mut Word) -> Result<(), WordTextRefusal> {
    // A word that does not begin with a text leaf (a shortening, a prosody
    // mark) keeps its spelling.
    let Some(leading) = word.leading_text_mut() else {
        return Ok(());
    };
    let capitalized = match initial_capital(AsRef::<str>::as_ref(leading.text())) {
        InitialCapital::Capitalized(capitalized) => capitalized,
        InitialCapital::AsWritten => return Ok(()),
    };
    // Admitted before the word changes, so a refusal leaves it as it was.
    // Replacing the leading text leaf with another cannot break the word's
    // written form, so Chatter's replacement has nothing to refuse.
    leading.replace(WordText::new(capitalized)?);
    Ok(())
}

/// The shared CHAT owner also provides the morphology-domain content projection.
pub use talkbank_transform::utterance_split::build_word_to_content_map;

/// A test fixture's copy, validated: the owner that lends the error-free
/// utterances a split reads. A fixture that is not valid fails here.
#[cfg(test)]
fn admitted_fixture(chat: &ChatFile) -> talkbank_model::validation::ValidChatFile {
    chat.clone()
        .validate_construction(
            talkbank_model::RuleSelection::new(),
            &talkbank_model::NullErrorSink,
            talkbank_model::model::TranscriptName::Anonymous,
        )
        .expect("utseg test fixtures are valid CHAT")
}

/// The production split of a fixture's first utterance, for a test: an
/// unstated segmentation (every cut a period) under the fixture's own
/// language convention.
#[cfg(test)]
fn split_utterance(chat: &ChatFile, assignments: &[usize]) -> Vec<Utterance> {
    split_segmented(
        chat,
        &UtteranceSegmentation::unstated(assignments.to_vec()),
        &SplitChildConvention::for_file(chat),
    )
}

#[cfg(test)]
fn split_segmented(
    chat: &ChatFile,
    segmentation: &UtteranceSegmentation,
    convention: &SplitChildConvention,
) -> Vec<Utterance> {
    use talkbank_model::ErrorFreeDocument;
    let valid = admitted_fixture(chat);
    let source = valid
        .error_free_ref()
        .error_free_utterances()
        .next()
        .expect("fixture has an utterance");
    match split_source(source, segmentation, convention, 0).expect("admitted test partition") {
        FinishedSplit::Unchanged | FinishedSplit::RetainedSeparatorCut(_) => {
            vec![source.utterance().clone()]
        }
        FinishedSplit::Split { children, .. } => children
            .into_iter()
            .map(|FinishedChild(child)| child)
            .collect(),
    }
}

/// `apply_utseg_results` over a valid fixture's admitted copy, written back
/// into `chat` when it succeeds.
#[cfg(test)]
fn apply_to_fixture(
    chat: &mut ChatFile,
    segmentations: &HashMap<usize, UtteranceSegmentation>,
) -> Result<UtsegApplied, UtsegApplyRefusal> {
    let (split, applied) = apply_utseg_results(admitted_fixture(chat), segmentations)?;
    *chat = split;
    Ok(applied)
}

#[cfg(test)]
fn as_retrace(item: &UtteranceContent) -> Option<&Retrace> {
    match item {
        UtteranceContent::Retrace(retrace) => Some(retrace),
        UtteranceContent::AnnotatedRetrace(annotated) => Some(&annotated.inner),
        UtteranceContent::OrphanAnnotation(_)
        | UtteranceContent::Word(_)
        | UtteranceContent::AnnotatedWord(_)
        | UtteranceContent::ReplacedWord(_)
        | UtteranceContent::Event(_)
        | UtteranceContent::AnnotatedEvent(_)
        | UtteranceContent::Pause(_)
        | UtteranceContent::Group(_)
        | UtteranceContent::AnnotatedGroup(_)
        | UtteranceContent::Quotation(_)
        | UtteranceContent::AnnotatedQuotation(_)
        | UtteranceContent::PhoGroup(_)
        | UtteranceContent::SinGroup(_)
        | UtteranceContent::Action(_)
        | UtteranceContent::AnnotatedAction(_)
        | UtteranceContent::Freecode(_)
        | UtteranceContent::Separator(_)
        | UtteranceContent::OverlapPoint(_)
        | UtteranceContent::InternalBullet(_)
        | UtteranceContent::LongFeatureBegin(_)
        | UtteranceContent::LongFeatureEnd(_)
        | UtteranceContent::UnderlineBegin(_)
        | UtteranceContent::UnderlineEnd(_)
        | UtteranceContent::NonvocalBegin(_)
        | UtteranceContent::NonvocalEnd(_)
        | UtteranceContent::NonvocalSimple(_)
        | UtteranceContent::OtherSpokenEvent(_)
        | UtteranceContent::Unreadable(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talkbank_model::model::{DependentTier, UtteranceContent, WriteChat};
    use talkbank_parser::TreeSitterParser;

    fn parse_chat(text: &str) -> ChatFile {
        let parser = TreeSitterParser::new().unwrap();
        talkbank_parser_tests::test_error::strict_parse(parser.parse_chat_file(text))
            .expect("fixture parses without errors")
            .into_document()
    }

    fn get_utterance(chat: &ChatFile, idx: usize) -> &Utterance {
        let mut utt_idx = 0;
        for line in chat.lines().as_slice() {
            if let Line::Utterance(utt) = line {
                if utt_idx == idx {
                    return utt.as_ref();
                }
                utt_idx += 1;
            }
        }
        panic!("Utterance {idx} not found");
    }

    fn count_utterances(chat: &ChatFile) -> usize {
        chat.lines()
            .iter()
            .filter(|l| matches!(l, Line::Utterance(_)))
            .count()
    }

    /// A split's new child begins an English utterance, so it takes the
    /// utterance-initial capital the pre-CHAT pass gives every utterance it
    /// makes. Until 2026-11-03 this test pinned the lowercase `and he likes
    /// cake`, the defect.
    /// Guards: An English file's second split child takes an utterance-initial capital while a non-English file keeps it as spoken (the lowercase `and he likes cake` defect of 2026-11-03).
    /// Kind: policy
    /// Not a type: SplitChildConvention already names the two states; whether the rendered child words carry the capital is only visible in the words themselves.
    /// State: none
    /// Concurrency: none
    #[test]
    fn test_split_two_groups() {
        let chat_text =
            include_str!("../../../test-fixtures/eng_i_eat_cookies_and_he_likes_cake.cha");
        let chat = parse_chat(chat_text);
        let result = split_utterance(&chat, &[0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(result.len(), 2);

        let out0 = result[0].to_chat_string();
        let out1 = result[1].to_chat_string();
        assert!(out0.contains("I eat cookies"), "First split: {out0}");
        assert!(out1.contains("And he likes cake"), "Second split: {out1}");

        // A file without a usable declaration keeps its children as spoken.
        let as_spoken = split_segmented(
            &chat,
            &UtteranceSegmentation::unstated(vec![0, 0, 0, 1, 1, 1, 1]),
            &SplitChildConvention(Convention::Undeclared),
        );
        assert!(
            as_spoken[1].to_chat_string().contains("and he likes cake"),
            "{}",
            as_spoken[1].to_chat_string()
        );
    }

    /// The capital skips what the pre-CHAT rule skips (here a retrace copy;
    /// the filler binds to the preceding child, as any non-word does) and
    /// lands on the word the speaker concluded with.
    /// Guards: The child-initial capital passes over a retrace copy and a filler and lands on the word the speaker concluded with, as the pre-CHAT pass does.
    /// Kind: policy
    /// Not a type: Which content item owns the capital depends on the authored sequence of retrace, filler and word, so the target is known only after walking real content.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_child_capital_skips_retrace_copies() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tPAR Participant\n\
            @ID:\teng|test|PAR|||||Participant|||\n\
            *PAR:\tokay &-um the [/] the dog ran .\n@End\n";
        let chat = parse_chat(chat_text);
        // Mor-domain words: okay, the (kept), dog, ran; the filler and the
        // retrace copy hold no slot.
        let result = split_utterance(&chat, &[0, 1, 1, 1]);
        assert_eq!(result.len(), 2);
        let second = result[1].to_chat_string();
        assert!(second.contains("the [/] The dog ran"), "{second}");
    }

    /// True if a segment ENDS with a retrace, which means the split separated
    /// the retrace from the material it points at.
    ///
    /// A question about the MODEL, not about rendered text. This used to scan
    /// the segment's CHAT string for a marker followed by a terminator, and any
    /// annotation sitting between the two hid the dangle:
    /// `now <the red> [/] [* p:w] .` is stranded and the scan called it
    /// clean. So when chatter v0.10.0 introduced `AnnotatedRetrace` and the
    /// pre-assignment stopped matching it, the regression was invisible to the
    /// very test written to catch it.
    ///
    /// Asks `as_retrace`, the same owner the production path asks. It first
    /// spelled the predicate out again as a `matches!`, which was the exact
    /// construct that function's docstring condemns, so the guard against this
    /// bug class carried the bug class: a `matches!` is not exhaustive, and a
    /// third retrace spelling would have made this helper answer "not a
    /// retrace" while compiling cleanly.
    fn ends_with_dangling_retrace(utt: &Utterance) -> bool {
        utt.main
            .content
            .content
            .iter()
            .next_back()
            .and_then(as_retrace)
            .is_some()
    }

    /// utseg must never split an utterance between a retrace marker and the
    /// material it points at. The plain-retrace case is guarded where the
    /// partition lives, in Chatter's `talkbank-transform` split tests; this is
    /// the annotated form, which those tests do not author.
    ///
    /// chatter v0.10.0 gave an annotated retrace its own content node,
    /// `AnnotatedRetrace`, so `<that first> [/] [* p:w]` stopped matching
    /// `UtteranceContent::Retrace(_)`. The pre-assignment above then skipped
    /// it, the generic back-fill attached it to the PRECEDING word, and the
    /// stranding this whole block exists to prevent came back for exactly the
    /// utterances that carry an error code. The crate still COMPILED, because
    /// the arm that lost the case was a `matches!`.
    /// Guards: An error-coded retrace (`<the red> [/] [* p:w]`) travels with its material instead of ending the earlier child, the regression that returned when chatter 0.10 added AnnotatedRetrace.
    /// Kind: boundary
    /// Not a type: The retrace match is exhaustive, but an arm answering "not a retrace" for the annotated variant still compiles; only executing the split shows which child the node joined.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_does_not_strand_annotated_retrace() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tPAR0 Participant\n\
            @ID:\teng|test|PAR0|||||Participant|||\n\
            *PAR0:\tnow <the red> [/] [* p:w] the red ball .\n@End\n";
        let chat = parse_chat(chat_text);
        let result = split_utterance(&chat, &[0, 1, 1, 1]);
        assert_eq!(result.len(), 2, "expected a split into two segments");
        for (i, seg) in result.iter().enumerate() {
            let s = seg.to_chat_string();
            println!("segment {i}: {s}");
            assert!(
                !ends_with_dangling_retrace(seg),
                "utseg split stranded an annotated retrace in segment {i}: {s}"
            );
        }
    }

    #[test]
    fn test_collect_utseg_payloads() {
        // 3 utterances: 1 single-word, 2 multi-word
        let chat_text = include_str!("../../../test-fixtures/eng_three_utterances.cha");
        let chat = parse_chat(chat_text);
        let collected = collect_utseg_payloads(&chat);
        let payloads = &collected.batch_items;

        // Single-word utterance "hello" should be classified NotApplicable.
        assert_eq!(payloads.len(), 2);
        assert_eq!(collected.not_applicable.len(), 1);
        match &collected.not_applicable[0].kind {
            UtsegOutcomeKind::NotApplicable { reason } => {
                assert_eq!(*reason, UtsegNotApplicableReason::SingleWord);
            }
            other => panic!("expected NotApplicable(SingleWord), got {other:?}"),
        }
        assert_eq!(payloads[0].0, 1); // utt_ordinal of "I eat cookies"
        assert_eq!(payloads[0].1.words, vec!["I", "eat", "cookies"]);
        assert_eq!(payloads[0].1.text, "I eat cookies");
        assert_eq!(payloads[1].0, 2); // utt_ordinal of "he likes cake too"
        assert_eq!(payloads[1].1.words, vec!["he", "likes", "cake", "too"]);
    }

    /// Guards: A segmentation naming utterance 99 of a shorter file is refused as UnknownUtterance, though ordinal 0 was admissible.
    /// Kind: boundary
    /// Not a type: The segmentation map is keyed by bare usize ordinals, so an absent ordinal is constructible; keys minted by payload collection would make it unrepresentable.
    /// State: none
    /// Concurrency: none
    #[test]
    fn an_unknown_source_ordinal_is_refused_beside_a_known_one() {
        let source = include_str!("../../../test-fixtures/live_fixture/eng_multi_utt.cha");
        let mut chat = crate::parse_and_validate(
            source,
            talkbank_model::ParseValidateOptions::default().with_validation(),
        )
        .expect("valid existing CHAT")
        .into_document();
        let assignments = HashMap::from([
            (0, UtteranceSegmentation::unstated(vec![0, 0, 1, 1])),
            (99, UtteranceSegmentation::unstated(vec![0])),
        ]);
        assert!(matches!(
            apply_to_fixture(&mut chat, &assignments),
            Err(UtsegApplyRefusal::UnknownUtterance(99))
        ));
    }

    /// After utseg splits, no utterance should start with a Separator node.
    ///
    /// Rev.AI returns "dishes , or she didn't order them" and Stanza puts
    /// the boundary after "dishes". The comma is correctly modeled as
    /// `UtteranceContent::Separator(Separator::Comma)` by `build_chat.rs`.
    /// But after the split, it lands as the first content item of the second
    /// utterance, which is invalid CHAT. Leading separators must be stripped.
    ///
    /// Bug report: a user, 2026-04-02, 25-3.cha, `*INV: , or she didn't...`
    /// Guards: A comma at a split point stays with the earlier child, so no output utterance begins with a separator (user report of 2026-04-02, `*INV: , or she didn't`).
    /// Kind: boundary
    /// Not a type: The comma is a real slot of the assignment domain; which side of the cut it binds to is a partition decision seen only in the children's content.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_keeps_a_separator_with_its_preceding_child() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tINV Investigator\n\
            @ID:\teng|test|INV|||||Investigator|||\n\
            *INV:\tshe's washing dishes , or she didn't order them .\n@End\n";
        let mut chat = parse_chat(chat_text);

        // The extraction domain includes the comma slot. Keep it with the
        // preceding child rather than inventing a shorter assignment vector.
        let mut segmentations = HashMap::new();
        segmentations.insert(
            0,
            UtteranceSegmentation::unstated(vec![0, 0, 0, 0, 1, 1, 1, 1, 1]),
        );

        apply_to_fixture(&mut chat, &segmentations).expect("admitted segmentation");

        // Verify the split produced two utterances
        let utt_count = count_utterances(&chat);
        assert!(
            utt_count >= 2,
            "expected at least 2 utterances, got {utt_count}"
        );

        // No utterance's first content item should be a Separator
        for (i, line) in chat.lines().iter().enumerate() {
            if let Line::Utterance(u) = line
                && let Some(first) = u.main.content.content.first()
            {
                assert!(
                    !matches!(first, UtteranceContent::Separator(_)),
                    "utterance at line {i} starts with a Separator node \
                         (must have retained source ownership): {}",
                    u.to_chat_string()
                );
            }
        }
    }

    /// A split never hands a child a span nobody measured.
    ///
    /// The parent bullet measures the WHOLE parent: `1000_5000` below covers
    /// all seven words. The split puts three words in one child and four in
    /// the other, and nothing observed where the first ended and the second
    /// began. Writing `1000_5000` onto the second child says that child began
    /// at 1000, while the first child's own three words are the evidence that
    /// it did not.
    ///
    /// This replaces `utseg_split_preserves_parent_bullet_on_last_child`,
    /// whose expectation was the defect rather than the fix. That test came
    /// from a real regression (2026-04-26): `split_utterance` built each
    /// child's `MainTier` with `MainTier::new(...)`, which sets
    /// `TierContent.bullet = None`, so every child lost the parent's timing,
    /// 854 of 885 MOST corpus files ended with none at all (223,277 to
    /// 152,192 bullets, -31.8%), and files whose only timing came from
    /// to-be-split utterances tripped E544. The repair restored a bullet by
    /// giving one child a span that was never that child's, which is a
    /// fabricated measurement. The original regression is pinned where the
    /// evidence actually exists, by
    /// `utseg_split_derives_each_child_main_bullet_from_partitioned_wor`:
    /// with `%wor` timing, every child keeps its own measured hull.
    ///
    /// Both halves are asserted here on purpose. An implementation that never
    /// writes a parent bullet passes the first; one that always writes it
    /// passes the second; only the rule itself passes both.
    /// Guards: Split children of a parent timed only as a whole get no main bullet, a sole unchanged child keeps 1000_5000, and eight assignments for seven slots are refused.
    /// Kind: policy
    /// Not a type: Once written, an inherited parent span and a measured child span are the same bullet type, so only the split's output shows which one a child received.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_gives_no_child_a_span_that_was_never_measured() {
        // Bullet syntax: NAK-delimited "start_end" appended after the
        // terminator. \u{15} is NAK (0x15). Real example from MOST:
        // `*PAR0: ... . 0_668430` (the 0_668430 is the bullet).
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            @Media:\ttest, audio\n\
            *CHI:\tI eat cookies and he likes cake . \u{15}1000_5000\u{15}\n\
            @End\n";
        let chat = parse_chat(chat_text);
        let parent = get_utterance(&chat, 0).clone();

        // Sanity-check the fixture: the parent utterance carries a bullet.
        assert!(
            parent.main.content.bullet.is_some(),
            "fixture pre-condition: parent must have a bullet"
        );

        // Seven words across two children: the parent's span describes the
        // pair, and neither one of them.
        let split = split_utterance(&chat, &[0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(split.len(), 2, "expected 2 children from the split");
        for (index, child) in split.iter().enumerate() {
            assert!(
                child.main.content.bullet.is_none(),
                "child {index} must carry no main-tier bullet: nothing measured its \
                 span. Output: {}",
                child.to_chat_string()
            );
        }

        // An eighth assignment cannot name a phantom child. A genuinely
        // unchanged seven-word plan retains the parent's actual measurement.
        let mut eight = chat.clone();
        assert!(matches!(
            apply_to_fixture(
                &mut eight,
                &HashMap::from([(
                    0,
                    UtteranceSegmentation::unstated(vec![0, 0, 0, 0, 0, 0, 0, 1])
                )]),
            ),
            Err(UtsegApplyRefusal::Partition {
                source: talkbank_transform::utterance_split::SplitRefusal::SlotCount {
                    expected: 7,
                    actual: 8,
                },
                ..
            }),
        ));
        let sole = split_utterance(&chat, &[0; 7]);
        assert_eq!(sole.len(), 1, "the unchanged parent is retained");
        let kept = sole[0]
            .main
            .content
            .bullet
            .as_ref()
            .expect("a sole child holds the parent's whole content, and its span");
        assert_eq!(
            kept.as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .start_ms,
            1000
        );
        assert_eq!(
            kept.as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .end_ms,
            5000
        );
    }

    /// A partitioned `%wor` tier describes its child main tier, including the
    /// terminator the cut predicted on an earlier child and the capital its
    /// first word took; only the final child inherits the parent's question
    /// mark.
    /// Guards: Each child's %wor terminator equals its main-tier terminator, and the capitalized first word is spelled alike on both tiers.
    /// Kind: boundary
    /// Not a type: The model stores a terminator on the main tier and again on %wor, so the two copies can disagree until %wor derives its terminator from the main tier.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_keeps_child_wor_terminators_in_sync_with_main_tiers() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\tI eat the cookies ?\n\
            %wor:\tI eat the cookies ?\n\
            @End\n";
        let chat = parse_chat(chat_text);

        let result = split_segmented(
            &chat,
            &UtteranceSegmentation::from_boundaries([
                None,
                Some(batchalign_types::segmentation::BoundaryTerminator::Exclamation),
                None,
                None,
            ]),
            &SplitChildConvention::for_file(&chat),
        );
        assert_eq!(result.len(), 2);
        assert!(
            result[0].to_chat_string().contains("I eat !"),
            "{}",
            result[0].to_chat_string()
        );
        let second = result[1].to_chat_string();
        assert!(
            second.contains("The cookies ?") && second.contains("%wor:\tThe"),
            "main and %wor spell the capitalized child alike: {second}"
        );

        for (i, child) in result.iter().enumerate() {
            let child_wor = child
                .dependent_tiers
                .iter()
                .find_map(|tier| match &tier.tier {
                    DependentTier::Wor(wor) => Some(wor),
                    _ => None,
                })
                .expect("each child must retain its corroborated %wor partition");
            assert_eq!(
                child_wor.terminator, child.main.content.terminator,
                "child {i} main and %wor terminators must describe the same utterance"
            );
        }
    }

    /// When a complete `%wor` tier is partitioned, its word bullets are
    /// stronger timing evidence than the enclosing parent main-tier bullet.
    /// Every child must receive the exact hull of its own timed words.
    /// Guards: With complete %wor timing, each child's main bullet is the hull of its own words (24275_25265 and 25265_28145), not the parent's 24000_30000.
    /// Kind: measurement
    /// Not a type: The hull is computed from authored millisecond values, so the expected numbers are arithmetic over input data.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_derives_each_child_main_bullet_from_partitioned_wor() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tPAR Participant\n\
            @ID:\teng|test|PAR|||||Participant|||\n\
            @Media:\ttest, audio\n\
            *PAR:\tDepartment store almost anniversary . \u{15}24000_30000\u{15}\n\
            %wor:\tDepartment \u{15}24275_24945\u{15} store \u{15}24945_25265\u{15} \
            almost \u{15}25265_25585\u{15} anniversary \u{15}27455_28145\u{15} .\n\
            @End\n";
        let chat = parse_chat(chat_text);

        let result = split_utterance(&chat, &[0, 0, 1, 1]);

        assert_eq!(result.len(), 2);
        let first = result[0]
            .main
            .content
            .bullet
            .as_ref()
            .expect("complete child %wor timing must produce a main bullet");
        assert_eq!(
            first
                .as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .start_ms,
            24_275
        );
        assert_eq!(
            first
                .as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .end_ms,
            25_265
        );
        let second = result[1]
            .main
            .content
            .bullet
            .as_ref()
            .expect("complete child %wor timing must produce a main bullet");
        assert_eq!(
            second
                .as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .start_ms,
            25_265
        );
        assert_eq!(
            second
                .as_parsed()
                .expect("fixture has parsed timing")
                .timing
                .end_ms,
            28_145
        );
    }

    /// A single missing `%wor` timing keeps the split out of the complete
    /// per-child state, and then NEITHER child gets a main-tier bullet.
    ///
    /// This fixture is its own evidence that the old expectation was wrong.
    /// The parent bullet is `24000_30000`; the second child's words are
    /// `almost anniversary`, and the one timing `%wor` still carries for them
    /// starts at 27455. The parent-only fallback used to write `24000_30000`
    /// onto that child, so its main tier claimed it began at 24000 while the
    /// dependent tier beside it recorded 27455. A span contradicted by the
    /// timing evidence in its own utterance was never a measurement.
    /// Guards: One untimed %wor word leaves both children without a main bullet instead of giving the second child the contradicted parent span 24000_30000.
    /// Kind: policy
    /// Not a type: Whether partial word timing suffices to bound a child is a chosen rule, triggered by authored %wor with one bullet missing.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_drops_parent_timing_when_partitioned_wor_timing_is_incomplete() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tPAR Participant\n\
            @ID:\teng|test|PAR|||||Participant|||\n\
            @Media:\ttest, audio\n\
            *PAR:\tDepartment store almost anniversary . \u{15}24000_30000\u{15}\n\
            %wor:\tDepartment \u{15}24275_24945\u{15} store \u{15}24945_25265\u{15} \
            almost anniversary \u{15}27455_28145\u{15} .\n\
            @End\n";
        let chat = parse_chat(chat_text);

        let result = split_utterance(&chat, &[0, 0, 1, 1]);

        assert_eq!(result.len(), 2);
        for (index, child) in result.iter().enumerate() {
            assert!(
                child.main.content.bullet.is_none(),
                "child {index} must carry no main-tier bullet: partial timing measures \
                 neither child's span. Output: {}",
                child.to_chat_string()
            );
        }
    }

    /// Equal word counts are not enough to prove that a `%wor` tier still
    /// describes its main tier. A same-count edit must invalidate the timing
    /// evidence rather than assigning another word's times to a child.
    /// Guards: A %wor tier of equal length but different words (`a cookie` against `the cookies`) is dropped from every child and times neither one.
    /// Kind: boundary
    /// Not a type: Corroboration compares the spellings of two authored tiers; whether they agree is data, discovered only by reading both.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_drops_wor_on_lexical_mismatch() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            @Media:\ttest, audio\n\
            *CHI:\tI eat the cookies . \u{15}0_4000\u{15}\n\
            %wor:\tI \u{15}0_500\u{15} eat \u{15}500_1500\u{15} a \u{15}1500_2200\u{15} \
            cookie \u{15}2200_4000\u{15} .\n\
            @End\n";
        let chat = parse_chat(chat_text);

        let result = split_utterance(&chat, &[0, 0, 1, 1]);
        assert_eq!(result.len(), 2);

        for (i, child) in result.iter().enumerate() {
            let has_wor = child
                .dependent_tiers
                .iter()
                .any(|tier| matches!(tier.tier, DependentTier::Wor(_)));
            assert!(
                !has_wor,
                "child {i} must not inherit timing from a lexically stale %wor tier"
            );
        }
        // Dropping the stale tier leaves nothing that measured either child, so
        // neither gets a main-tier bullet. This asserted that the last child
        // kept the parent's `0_4000` until 2026-09-16. That span covers all four
        // words; the split puts `I eat` in one child and `the cookies` in the
        // other, so writing it onto the second one claims that child began at 0,
        // when the first child's own words are the evidence that it did not.
        for (index, child) in result.iter().enumerate() {
            assert!(
                child.main.content.bullet.is_none(),
                "child {index} must carry no main-tier bullet: stale word timing \
                 measured neither child's span. Output: {}",
                child.to_chat_string()
            );
        }
    }

    /// %com and other free-form / utterance-level annotations attach to
    /// the first child. Strictly better than BA2's silent drop.
    /// Guards: A %com tier rides on the first child only, rather than being dropped as BA2 did or copied onto every child.
    /// Kind: policy
    /// Not a type: The tier policy table maps %com to AttachFirst exhaustively; this observes that executing a real split honours that choice.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_attaches_com_to_first_child() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\tI eat the cookies .\n\
            %com:\tchild was excited\n\
            @End\n";
        let chat = parse_chat(chat_text);

        let result = split_utterance(&chat, &[0, 0, 1, 1]);
        assert_eq!(result.len(), 2);

        let first_has_com = result[0]
            .dependent_tiers
            .iter()
            .any(|t| matches!(t.tier, DependentTier::Com(_)));
        let second_has_com = result[1]
            .dependent_tiers
            .iter()
            .any(|t| matches!(t.tier, DependentTier::Com(_)));
        assert!(first_has_com, "first child must inherit the %com");
        assert!(!second_has_com, "second child must not carry %com");
    }

    /// Linker propagation: the FIRST child inherits the parent's
    /// linkers; non-first children get none. Linkers describe the
    /// utterance's relationship to the *prior* (different) utterance,
    /// so only the first split-piece is adjacent to that prior turn.
    /// Guards: A `+,` linker stays on the first child, which alone follows the prior turn, and no later child carries one.
    /// Kind: policy
    /// Not a type: Linkers are a field of every MainTier, so a later child holding them compiles until non-first children are built by a constructor that takes none.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_inherits_linkers_on_first_child() {
        // Parent starts with `+,` (SelfCompletion linker). Real shape
        // from clan-info/examples/Adler/adler15a.cha.
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tINV Investigator\n\
            @ID:\teng|test|INV|||||Investigator|||\n\
            *INV:\t+, with that letter and one more thing .\n\
            @End\n";
        let chat = parse_chat(chat_text);
        let parent = get_utterance(&chat, 0).clone();

        // Sanity: parent has at least one linker.
        assert!(
            !parent.main.content.linkers.is_empty(),
            "fixture sanity: parent must carry at least one linker"
        );
        let parent_linkers_len = parent.main.content.linkers.len();
        assert!(parent_linkers_len > 0);

        let result = split_utterance(&chat, &[0, 0, 0, 1, 1, 1, 1]);
        assert_eq!(result.len(), 2, "expected 2 children");

        assert_eq!(
            result[0].main.content.linkers.len(),
            parent_linkers_len,
            "FIRST child must inherit the parent's linkers"
        );
        assert!(
            result[1].main.content.linkers.is_empty(),
            "non-first child must have no linkers"
        );
    }

    /// A split child made only of `@s:eng` words is a new utterance in
    /// English, so it is written with the utterance precode `[- eng]` and no
    /// word markers; with the markers Chatter refuses it as E255 (the Taiwan
    /// Mandarin M016 utseg output of 2026-12, which was refused whole).
    /// Guards: A Mandarin child keeps its words as they were, an all-`@s:eng` child becomes `[- eng]` with its word markers cleared, and the spliced file validates.
    /// Kind: policy
    /// Not a type: Whether a child's uttered words all resolve to one other declared language is known only by walking the content the model's cut put in that child.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_child_of_switched_words_becomes_an_utterance_in_that_language() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\tzho, eng\n\
            @Participants:\tINV Investigator\n\
            @ID:\tzho|test|INV|||||Investigator|||\n\
            *INV:\t我 们 走 吧 good@s:eng job@s:eng .\n\
            @End\n";
        let mut chat = parse_chat(chat_text);

        apply_to_fixture(
            &mut chat,
            &HashMap::from([(0, UtteranceSegmentation::unstated(vec![0, 0, 0, 0, 1, 1]))]),
        )
        .expect("admitted partition");

        let written: Vec<String> = (0..count_utterances(&chat))
            .map(|index| get_utterance(&chat, index).to_chat_string())
            .collect();
        assert_eq!(
            written,
            ["*INV:\t我 们 走 吧 .\n", "*INV:\t[- eng] good job .\n"],
            "{written:?}"
        );
        // The spliced file is valid CHAT (no E255): the fixture admission
        // panics otherwise.
        admitted_fixture(&chat);
    }

    /// Language code propagation: utterance-level `[- code]` applies
    /// to all of the utterance's words, so every child carries it.
    /// Guards: An utterance-level `[- spa]` precode is copied onto every child, since it scopes all of the parent's words.
    /// Kind: policy
    /// Not a type: Copying the precode to all children versus the first is a choice about its scope; both outcomes are well-formed main tiers.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_propagates_language_code_to_all_children() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng, spa\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\t[- spa] hola amigo y como estas .\n\
            @End\n";
        let chat = parse_chat(chat_text);
        let parent = get_utterance(&chat, 0).clone();

        let parent_lang = parent
            .main
            .content
            .language_code
            .clone()
            .expect("fixture must parse [- spa] language code");

        let result = split_utterance(&chat, &[0, 0, 1, 1, 1]);
        assert!(result.len() >= 2);

        for (i, child) in result.iter().enumerate() {
            assert_eq!(
                child.main.content.language_code.as_ref(),
                Some(&parent_lang),
                "child {i} must carry the parent's [- spa] language code"
            );
        }
    }

    /// Postcode propagation: utterance-level `[+ exc]` and similar
    /// analysis tags attach to the LAST child only. They describe the
    /// original utterance as a unit; placing them on the last child
    /// (where they serialize after the terminator) keeps each tag
    /// attached exactly once and matches the conventional position.
    /// Guards: A `[+ exc]` postcode appears exactly once, on the last child, where it serializes after the terminator.
    /// Kind: policy
    /// Not a type: Postcodes are a plain field on every child's main tier; only a last-child-only constructor would make an earlier child with postcodes unbuildable.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_inherits_postcodes_on_last_child() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\tone two three four . [+ exc]\n\
            @End\n";
        let chat = parse_chat(chat_text);
        let parent = get_utterance(&chat, 0).clone();

        let parent_postcode_len = parent.main.content.postcodes.len();
        assert!(
            parent_postcode_len > 0,
            "fixture sanity: parent must carry at least one postcode"
        );

        let result = split_utterance(&chat, &[0, 0, 1, 1]);
        assert_eq!(result.len(), 2, "expected 2 children");

        assert!(
            result[0].main.content.postcodes.is_empty(),
            "non-last child must have no postcodes"
        );
        assert_eq!(
            result[1].main.content.postcodes.len(),
            parent_postcode_len,
            "LAST child must inherit the parent's postcodes"
        );
    }

    /// Replaced-word handling: a `ReplacedWord(wanna [: want to])` is one
    /// main-tier slot but contributes N replacement words to `TierDomain::Mor`
    /// (the BERT classifier sees N words). `split_utterance` builds its
    /// word→content mapping with `TierDomain::Mor` too, so the assignment
    /// vector lengths match. The first-assignment-wins logic in
    /// `split_utterance` correctly attributes each `ReplacedWord` to ONE
    /// child group regardless of where the boundary lands relative to
    /// the replacement words.
    ///
    /// Coverage gap discovered 2026-04-27 while writing replacements
    /// docs (`book/src/batchalign/architecture/replacements-handling.md`); analogous
    /// to the FA bug shape from 2026-04-08. The current code is correct
    /// by construction (extract + split both use `TierDomain::Mor`); these
    /// tests pin that invariant against future drift.
    /// Guards: A boundary before `wanna [: want to]` moves the whole replaced word into the second child, capitalized on its spoken form as `Wanna [: want to]`.
    /// Kind: boundary
    /// Not a type: One replaced word fills two Mor-domain slots; the shared domain is one function, but where the capital lands on a replacement is seen only in output.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_split_handles_replaced_word_boundary_before() {
        // Boundary BEFORE the ReplacedWord. Mor walks 4 words: I, want, to, go.
        // assignments=[0, 1, 1, 1] → "I" alone in group 0; "wanna" + "go" in group 1.
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\tI wanna [: want to] go .\n\
            @End\n";
        let chat = parse_chat(chat_text);
        let result = split_utterance(&chat, &[0, 1, 1, 1]);
        assert_eq!(result.len(), 2, "expected 2 children");
        let s0 = result[0].to_chat_string();
        let s1 = result[1].to_chat_string();
        // child 0: just "I", no fragment of the ReplacedWord or "go"
        assert!(
            !s0.contains("wanna") && !s0.contains("want") && !s0.contains("go"),
            "child 0 should be just I, got: {s0}"
        );
        // child 1: ReplacedWord preserved intact, plus "go"
        assert!(
            s1.contains("Wanna [: want to]"),
            "child 1 should keep the ReplacedWord intact, capitalized as its first word, got: {s1}"
        );
        assert!(s1.contains("go"), "child 1 should contain go, got: {s1}");
    }

    /// Guards: A cut between `want` and `to` inside one replacement is refused as IndivisibleContent at content index 1.
    /// Kind: boundary
    /// Not a type: Assignments arrive from the model as a per-slot vector, so a cut inside a multi-slot item is representable input that admission against the content must refuse.
    /// State: none
    /// Concurrency: none
    #[test]
    fn utseg_refuses_inconsistent_split_inside_replacement_targets() {
        let chat_text = "@UTF8\n@Begin\n@Languages:\teng\n\
            @Participants:\tCHI Child\n\
            @ID:\teng|test|CHI|||||Child|||\n\
            *CHI:\tI wanna [: want to] go .\n\
            @End\n";
        let mut chat = parse_chat(chat_text);
        let refused = apply_to_fixture(
            &mut chat,
            &HashMap::from([(0, UtteranceSegmentation::unstated(vec![0, 0, 1, 1]))]),
        );
        assert!(matches!(
            refused,
            Err(UtsegApplyRefusal::Partition {
                source: talkbank_transform::utterance_split::SplitRefusal::IndivisibleContent {
                    content_index: 1
                },
                ..
            })
        ));
    }

    #[test]
    fn snapshot_utseg_batch_item() {
        let item = UtsegBatchItem {
            words: vec!["I".into(), "eat".into(), "cookies".into()],
            text: "I eat cookies".into(),
        };
        insta::assert_json_snapshot!(item, @r#"
        {
          "words": [
            "I",
            "eat",
            "cookies"
          ],
          "text": "I eat cookies"
        }
        "#);
    }

    #[test]
    fn snapshot_utseg_response() {
        let resp = UtsegResponse {
            assignments: vec![0, 0, 0, 1, 1, 1, 1],
        };
        insta::assert_json_snapshot!(resp, @r#"
        {
          "assignments": [
            0,
            0,
            0,
            1,
            1,
            1,
            1
          ]
        }
        "#);
    }

    // ---------------------------------------------------------------------
    // Wave 5 outcome-classification tests
    // ---------------------------------------------------------------------

    #[test]
    fn validate_utseg_response_aligned_matching_counts() {
        let item = UtsegBatchItem {
            words: vec!["I".into(), "eat".into(), "cookies".into()],
            text: "I eat cookies".into(),
        };
        let resp = UtsegResponse {
            assignments: vec![0, 0, 0],
        };
        match validate_utseg_response(&item, &resp) {
            UtsegOutcomeKind::Aligned {
                n_words,
                n_segments,
            } => {
                assert_eq!(n_words, 3);
                assert_eq!(n_segments, 1, "all same group = 1 segment");
            }
            other => panic!("expected Aligned, got {other:?}"),
        }
    }

    #[test]
    fn validate_utseg_response_counts_distinct_segments() {
        let item = UtsegBatchItem {
            words: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            text: "a b c d".into(),
        };
        let resp = UtsegResponse {
            assignments: vec![0, 0, 1, 1],
        };
        match validate_utseg_response(&item, &resp) {
            UtsegOutcomeKind::Aligned { n_segments, .. } => assert_eq!(n_segments, 2),
            other => panic!("expected Aligned(2 segments), got {other:?}"),
        }
    }

    #[test]
    fn validate_utseg_response_length_mismatch_is_misalignment_bug() {
        let item = UtsegBatchItem {
            words: vec!["I".into(), "eat".into(), "cookies".into()],
            text: "I eat cookies".into(),
        };
        // Worker returned 2 assignments for 3 input words, contract violation.
        let resp = UtsegResponse {
            assignments: vec![0, 0],
        };
        match validate_utseg_response(&item, &resp) {
            UtsegOutcomeKind::MisalignmentBug(diag) => {
                assert_eq!(diag.expected_assignments, 3);
                assert_eq!(diag.actual_assignments, 2);
                assert_eq!(diag.words, vec!["I", "eat", "cookies"]);
            }
            other => panic!("expected MisalignmentBug, got {other:?}"),
        }
    }

    #[test]
    fn collect_utseg_emits_not_applicable_for_single_word() {
        let chat_text = include_str!("../../../test-fixtures/eng_three_utterances.cha");
        let chat = parse_chat(chat_text);
        let collected = collect_utseg_payloads(&chat);

        assert_eq!(
            collected.not_applicable.len(),
            1,
            "expected the single-word utterance (\"hello\") to be classified NotApplicable",
        );
        let outcome = &collected.not_applicable[0];
        match &outcome.kind {
            UtsegOutcomeKind::NotApplicable { reason } => {
                assert_eq!(*reason, UtsegNotApplicableReason::SingleWord);
            }
            other => panic!("expected NotApplicable(SingleWord), got {other:?}"),
        }
    }

    #[test]
    fn utseg_outcome_to_decision_record_aligned_is_none() {
        let outcome = UtsegOutcome {
            utt_ordinal: 0,
            speaker: SpeakerCode::new("CHI"),
            kind: UtsegOutcomeKind::Aligned {
                n_words: 3,
                n_segments: 1,
            },
        };
        assert!(outcome.to_decision_record(5).is_none());
    }

    #[test]
    fn utseg_outcome_to_decision_record_misalignment_bug_flags_review() {
        let outcome = UtsegOutcome {
            utt_ordinal: 0,
            speaker: SpeakerCode::new("CHI"),
            kind: UtsegOutcomeKind::MisalignmentBug(UtsegMisalignmentDiagnostic {
                expected_assignments: 3,
                actual_assignments: 2,
                words: vec!["hello".into(), "world".into(), "bye".into()],
            }),
        };
        let record = outcome.to_decision_record(5).expect("record for bug");
        assert!(matches!(
            record.strategy,
            crate::decisions::DecisionStrategy::Utseg(
                crate::decisions::UtsegStrategy::MisalignmentBug
            )
        ));
        assert!(record.needs_review);
        assert!(record.reason.contains("expected_assignments=3"));
        assert!(record.reason.contains("actual_assignments=2"));
    }
}
