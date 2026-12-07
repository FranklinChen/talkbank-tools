//! Source-bound lexical timing obligations, discharged only by final output.
//!
//! Final output admission measures every required word of the source against
//! the aligned document and returns one of two states. Complete: every word
//! has a positive interval. Partial: some do not, and the result carries a
//! typed account of each utterance with untimed words, which words, and why
//! (its audio window was refused, so no request was made; the run measured
//! their intervals and removed them itself while enforcing timing order, with
//! the rule and every removed interval named; requests covered it and
//! produced no positive interval, with what they yielded counted; or nothing
//! this run recorded explains it, said as such). A partial result is still written:
//! the timing that was measured is kept, the untimed words stay in the
//! transcript without bullets, and the file is reported diagnosed with the
//! account as a shortfall. Nothing here can certify a partial result as
//! complete, and a changed lexical structure is still an internal failure.
//!
//! An utterance the transcript marks as not in the recording (`[+ diary]`)
//! owes no timing at all, so its words are not required words and it is
//! never in the untimed account. Whatever the result's state, it carries the
//! separate [`ExclusionAccount`] of every such utterance, which
//! is reported as information and does not diagnose the file (ruling of
//! 2026-10-07: an intentional exclusion must not count against a file). Any
//! timing on one that the input did not give it, under a policy keeping
//! given bullets, is an internal failure.

use crate::api::OffRecordPostcode;
use crate::chat_ops::fa::{
    LexicalSlots, RecordingPresence, SourceBoundDocument, SourceCensus, has_existing_fa_word_timing,
};
use crate::error::{AlignmentCompletionFailure, ServerError};
use crate::pipeline::post_validate::AppliedAlignOutput;
use crate::types::results::{FaResult, FaRunEvidence};
use crate::types::traces::{FaTimingDecisionTrace, RefusedWindowTrace, WordTimingRemovalTrace};
use batchalign_transform::decisions::{DecisionStrategy, FaStrategy, LineIdx};
use std::collections::BTreeMap;
use std::sync::Arc;
use talkbank_model::alignment::WorSlotMembershipPolicy;
use talkbank_model::model::dependent_tier::{WorItem, WorTier};
use talkbank_model::model::{Line, UntranscribedStatus, Utterance};
use talkbank_model::{UtteranceIdx, WordIdx, WrittenTiming};

/// Captured before the working edit, shared by alignment attempts.
#[derive(Clone)]
pub(super) struct RequiredFaTiming(Arc<TimingObligations>);

struct TimingObligations {
    submitted: SourceCensus,
    /// The input bullets the policy lets off-record utterances keep.
    /// An absent binding grants no permission to write a bullet.
    permitted_off_record: BTreeMap<UtteranceIdx, BulletExtent>,
}

/// A bullet's two endpoints as written, compared exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BulletExtent {
    Parsed(WrittenTiming),
    Rejected(String),
}

impl BulletExtent {
    fn of_state(state: &talkbank_model::BulletState) -> Self {
        match state {
            talkbank_model::BulletState::Parsed(bullet) => Self::of(bullet),
            talkbank_model::BulletState::Unparsed { unparsed } => {
                Self::Rejected(unparsed.source().to_owned())
            }
        }
    }
    const fn of(bullet: &talkbank_model::model::Bullet) -> Self {
        Self::Parsed(bullet.timing)
    }
}

/// Owns the exact result whose source correspondence and timing are complete.
/// No mutable result or independent completion flag can leave this owner.
pub(super) struct CompleteFaResult {
    result: WritableFaResult,
    /// The utterances left out on purpose; `None` when there is none.
    exclusions: Option<ExclusionAccount>,
}

/// The result whose source correspondence holds but whose timing does not
/// cover every required word, with the account of what is missing. Built
/// only by [`RequiredFaTiming::admit`], so the account always describes
/// exactly this result.
pub(super) struct PartialFaResult {
    result: WritableFaResult,
    account: UntimedAccount,
    /// The utterances left out on purpose; `None` when there is none.
    exclusions: Option<ExclusionAccount>,
}

/// What final output admission established about the source's timing
/// obligations.
pub(super) enum FaCompletion {
    /// Every required word has a positive interval.
    Complete(CompleteFaResult),
    /// Some required words do not; the account says which and why.
    Partial(PartialFaResult),
}

impl FaCompletion {
    pub(super) const fn exclusions(&self) -> Option<&ExclusionAccount> {
        match self {
            Self::Complete(complete) => complete.exclusions.as_ref(),
            Self::Partial(partial) => partial.exclusions.as_ref(),
        }
    }

    pub(super) fn into_output(self) -> FinalFaOutput<AppliedAlignOutput> {
        let exclusions = self
            .exclusions()
            .map(ExclusionAccount::record)
            .into_iter()
            .collect();
        match self {
            Self::Complete(complete) => complete.result.into_output(Vec::new(), exclusions),
            Self::Partial(partial) => partial
                .result
                .into_output(vec![partial.account.record()], exclusions),
        }
    }
}

/// The construction-admitted output and the run that produced it, inseparable
/// until completion has been measured against its writable timing surface.
/// Only `gate` can construct this phase; a raw in-memory result is not enough.
pub(super) struct WritableFaResult {
    evidence: FaRunEvidence,
    document: AppliedAlignOutput,
}

pub(super) struct FinalFaOutput<D> {
    pub(super) output: super::AlignedOutput<D>,
    pub(super) evidence: FaRunEvidence,
}

impl WritableFaResult {
    pub(super) fn gate(
        FaResult { output, evidence }: FaResult<super::input::ReconciledOutput>,
    ) -> Result<Self, ServerError> {
        let output = output.as_chat_file();
        let document = AppliedAlignOutput::gate(output)
            .map_err(|failure| super::explain_gate_refusal(output, failure))?;
        Ok(Self { evidence, document })
    }

    pub(super) fn into_output(
        self,
        shortfalls: Vec<crate::pipeline::post_validate::Shortfall>,
        exclusions: Vec<crate::pipeline::post_validate::Exclusion>,
    ) -> FinalFaOutput<AppliedAlignOutput> {
        FinalFaOutput {
            output: super::AlignedOutput {
                document: self.document,
                shortfalls,
                exclusions,
            },
            evidence: self.evidence,
        }
    }
}

/// The items of an account, in transcript order and never empty, of which a
/// record names the first [`crate::api::FileOutputDiagnostics::FIRST_FINDINGS`]:
/// each of those carries the locator of its utterance, made by admission
/// while the output document is in hand. The rest are counted and logged,
/// never named, so no locator is made for them, and the record's bound holds
/// by construction rather than by a `take` at each reader. Built only by
/// [`RecordedBuilder`], which fills the named ones first.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Recorded<T> {
    first: Named<T>,
    /// After `first`, at most `FIRST_FINDINGS - 1`.
    rest_named: Vec<Named<T>>,
    /// Every later one, in order.
    unnamed: Vec<T>,
}

/// An item a record names, with where its utterance is.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Named<T> {
    item: T,
    locator: crate::api::UtteranceLocator,
}

impl<T> Recorded<T> {
    /// Every item, in transcript order.
    fn items(&self) -> impl Iterator<Item = &T> {
        self.named().map(|named| &named.item).chain(&self.unnamed)
    }

    /// The items the record names, in transcript order.
    fn named(&self) -> impl Iterator<Item = &Named<T>> {
        std::iter::once(&self.first).chain(&self.rest_named)
    }

    /// How many items there are, at least one.
    const fn len(&self) -> usize {
        1 + self.rest_named.len() + self.unnamed.len()
    }
}

/// An item of an account, which names its own utterance, so a builder
/// cannot be handed one utterance's item with another's index.
trait AtUtterance {
    fn utterance(&self) -> UtteranceIdx;
}

impl AtUtterance for UntimedUtterance {
    fn utterance(&self) -> UtteranceIdx {
        self.utterance
    }
}

impl AtUtterance for ExcludedUtterance {
    fn utterance(&self) -> UtteranceIdx {
        self.utterance
    }
}

/// Collects an account's items in transcript order, locating the first ones
/// in the one document the account describes.
struct RecordedBuilder<'d, T> {
    document: &'d talkbank_model::ChatFile,
    named: Vec<Named<T>>,
    unnamed: Vec<T>,
}

impl<'d, T: AtUtterance> RecordedBuilder<'d, T> {
    const fn new(document: &'d talkbank_model::ChatFile) -> Self {
        Self {
            document,
            named: Vec::new(),
            unnamed: Vec::new(),
        }
    }

    /// Add the next item. It is located only while the record still has
    /// room to name it.
    fn push(&mut self, item: T) -> Result<(), crate::api::UtteranceNotInDocument> {
        if self.named.len() < crate::api::FileOutputDiagnostics::FIRST_FINDINGS {
            let locator = crate::api::UtteranceLocator::of(self.document, item.utterance())?;
            self.named.push(Named { item, locator });
        } else {
            self.unnamed.push(item);
        }
        Ok(())
    }

    /// The account, or `None` when nothing was added. `unnamed` fills only
    /// once `named` is full, so an empty `named` means no item at all.
    fn finish(self) -> Option<Recorded<T>> {
        let mut named = self.named.into_iter();
        named.next().map(|first| Recorded {
            first,
            rest_named: named.collect(),
            unnamed: self.unnamed,
        })
    }
}

/// Every utterance with untimed required words, in transcript order, never
/// empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UntimedAccount {
    /// Required lexical words in the whole file: every word of an utterance
    /// in the recording. A word of an excluded utterance is not required.
    required_words: usize,
    utterances: Recorded<UntimedUtterance>,
}

/// One utterance with untimed required words. `untimed` is never empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UntimedUtterance {
    utterance: UtteranceIdx,
    /// Required lexical words in this utterance.
    words: usize,
    /// The untimed ones, in word order.
    untimed: Vec<WordIdx>,
    cause: UntimedCause,
}

/// Why an utterance's words have no timing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UntimedCause {
    /// Grouping refused the utterance's audio window, so no alignment
    /// request was made for it.
    WindowRefused(RefusedWindowTrace),
    /// Grouping placed it in no request: the audio left for a run of untimed
    /// utterances could not physically contain their words.
    NotPlaced,
    /// No supplied timing or source-bound UTR search evidence; no request.
    LocalizationUnavailable,
    /// The run removed existing word timing during finalization. This comes
    /// from the effect that removed it, before any request count is consulted.
    /// Never empty. Carries whether the run opened the recording: on one that
    /// did not (`RecordingRead::NotRead`, bullets refreshed from a complete
    /// `%wor`), nothing could have measured the words again, so the account
    /// names the recording as what they now need rather than describing the
    /// removal as if a measurement stood behind it.
    Removed {
        /// Every removal, in the order the run applied them.
        removals: Vec<crate::types::traces::WordTimingRemovalTrace>,
        /// Whether this run opened the recording.
        recording: crate::types::results::RecordingRead,
    },
    /// Requests covered it, and the final document has no positive interval
    /// for these words, none of which the run removed. What those requests
    /// yielded is counted, from the run's own group evidence, rather than
    /// summarised as a cause.
    Requested(RequestCoverage),
    /// No grouping decision names it and no request covered it: this run
    /// recorded nothing that explains its untimed words. Said as such
    /// rather than given a plausible cause it did not observe.
    Unrecorded,
}

/// What the requests covering one utterance yielded, counted from the run's
/// group evidence ([`crate::types::results::FaGroupEvidence`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestCoverage {
    /// Requests that returned timing evidence: a worker's answer, the cache,
    /// a replayed response, or reused `%wor`.
    answered: u64,
    /// Requests left unaligned: no worker evidence was obtained (a
    /// request-local failure, or audio that decoded to no sample).
    unaligned: u64,
    /// Requests whose answer was refused: a timing outside the request
    /// window, or timings for another number of words.
    refused: u64,
    /// Word ranges grouping left unrequested: an anchored piece whose
    /// window could not be sent. A range of a group reused whole from `%wor`
    /// is not one: it was answered by the reuse.
    unrequested: u64,
}

impl RequestCoverage {
    /// Add one group's requests, counted once, to an utterance it covers.
    const fn add(&mut self, group: Self) {
        self.answered += group.answered;
        self.unaligned += group.unaligned;
        self.refused += group.refused;
        self.unrequested += group.unrequested;
    }

    /// Count one group's requests, which all cover each of its utterances.
    fn count(&mut self, span: &crate::types::traces::FaGroupSpanTrace) {
        use crate::types::traces::FaGroupSpanTrace;
        match span {
            FaGroupSpanTrace::Single { source, .. } => self.count_request(*source),
            FaGroupSpanTrace::Anchored {
                pieces,
                unrequested,
            } => {
                for piece in pieces {
                    self.count_request(piece.source);
                }
                // Each range by what became of it: one this run could not
                // request is unrequested; one in a group reused whole from
                // `%wor` was answered by the reuse.
                for range in unrequested {
                    use crate::types::traces::UnrequestedRangeSource;
                    match range.source {
                        UnrequestedRangeSource::Unaligned => self.unrequested += 1,
                        UnrequestedRangeSource::WorReuse => self.answered += 1,
                    }
                }
            }
        }
    }

    const fn count_request(&mut self, source: crate::types::traces::FaEvidenceSourceTrace) {
        use crate::types::traces::FaEvidenceSourceTrace;
        match source {
            FaEvidenceSourceTrace::WorReuse
            | FaEvidenceSourceTrace::Cache
            | FaEvidenceSourceTrace::RawEvidenceReplay
            | FaEvidenceSourceTrace::Inference => self.answered += 1,
            FaEvidenceSourceTrace::Unaligned => self.unaligned += 1,
            FaEvidenceSourceTrace::Refused => self.refused += 1,
        }
    }
}

/// Every utterance alignment left out because the transcript marks it as not
/// in the recording, in transcript order, never empty. Built only by
/// [`RequiredFaTiming::admit`], after it checked that the output gave none
/// of them timing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExclusionAccount(Recorded<ExcludedUtterance>);

/// One utterance left out of alignment.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ExcludedUtterance {
    utterance: UtteranceIdx,
    /// Its lexical words, none owed timing.
    words: usize,
    postcode: OffRecordPostcode,
}

impl ExclusionAccount {
    /// The bounded record of this account: the totals and the utterances it
    /// names. The complete account is logged once by the caller.
    pub(crate) fn record(&self) -> crate::api::OutputExclusionRecord {
        crate::api::OutputExclusionRecord::NotInRecording {
            excluded_utterances: self.0.len() as u64,
            excluded_words: self.0.items().map(|utterance| utterance.words as u64).sum(),
            first_excluded: self
                .0
                .named()
                .map(|named| crate::api::ExcludedUtteranceRecord {
                    location: named.locator.clone().into(),
                    words: named.item.words as u64,
                    postcode: named.item.postcode,
                })
                .collect(),
        }
    }
}

impl std::fmt::Display for ExclusionAccount {
    /// Every utterance, for the one full log line.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("not in the recording:")?;
        for excluded in self.0.items() {
            write!(
                f,
                " utterance {} {}",
                excluded.utterance.raw() + 1,
                excluded.postcode
            )?;
        }
        Ok(())
    }
}

impl UntimedAccount {
    /// Every utterance with untimed words, in transcript order.
    pub(crate) fn utterances(&self) -> impl Iterator<Item = &UntimedUtterance> {
        self.utterances.items()
    }

    /// Untimed required words in the whole file, at least one.
    pub(crate) fn untimed_words(&self) -> usize {
        self.utterances()
            .map(|utterance| utterance.untimed.len())
            .sum()
    }

    /// The bounded record of this account: the totals and the first
    /// utterances. The complete account is logged once by the caller.
    pub(crate) fn record(&self) -> crate::api::OutputShortfallRecord {
        crate::api::OutputShortfallRecord::TimingIncomplete {
            required_words: self.required_words as u64,
            untimed_words: self.untimed_words() as u64,
            untimed_utterances: self.utterances.len() as u64,
            first_untimed: self
                .utterances
                .named()
                .map(UntimedUtterance::record)
                .collect(),
        }
    }
}

impl UntimedUtterance {
    /// The record of a named untimed utterance, located where it was named.
    fn record(named: &Named<Self>) -> crate::api::UntimedUtteranceRecord {
        let utterance = &named.item;
        crate::api::UntimedUtteranceRecord {
            location: named.locator.clone().into(),
            words: utterance.words as u64,
            untimed_words: utterance.untimed.len() as u64,
            cause: match &utterance.cause {
                UntimedCause::WindowRefused(window) => {
                    crate::api::UntimedCauseRecord::WindowRefused {
                        window: window.clone(),
                    }
                }
                UntimedCause::NotPlaced => crate::api::UntimedCauseRecord::NotPlaced,
                UntimedCause::LocalizationUnavailable => {
                    crate::api::UntimedCauseRecord::LocalizationUnavailable
                }
                UntimedCause::Removed {
                    removals,
                    recording: crate::types::results::RecordingRead::Read,
                } => crate::api::UntimedCauseRecord::Removed {
                    removals: removals.clone(),
                },
                UntimedCause::Removed {
                    removals,
                    recording: crate::types::results::RecordingRead::NotRead,
                } => crate::api::UntimedCauseRecord::NeedsRecording {
                    removals: removals.clone(),
                },
                UntimedCause::Requested(coverage) => crate::api::UntimedCauseRecord::Requested {
                    answered: coverage.answered,
                    unaligned: coverage.unaligned,
                    refused: coverage.refused,
                    unrequested: coverage.unrequested,
                },
                UntimedCause::Unrecorded => crate::api::UntimedCauseRecord::Unrecorded,
            }
            .into(),
        }
    }
}

impl std::fmt::Display for UntimedAccount {
    /// Every utterance and word, for the one full log line.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} of {} required words untimed",
            self.untimed_words(),
            self.required_words
        )?;
        for utterance in self.utterances() {
            write!(f, "; utterance {} words", utterance.utterance.raw() + 1)?;
            for word in &utterance.untimed {
                write!(f, " {}", word.raw() + 1)?;
            }
            match &utterance.cause {
                UntimedCause::WindowRefused(_) => f.write_str(" (window refused)")?,
                UntimedCause::NotPlaced => f.write_str(" (not placed)")?,
                UntimedCause::LocalizationUnavailable => {
                    f.write_str(" (localization unavailable)")?
                }
                UntimedCause::Removed {
                    removals,
                    recording,
                } => {
                    f.write_str(match recording {
                        crate::types::results::RecordingRead::Read => " (removed:",
                        crate::types::results::RecordingRead::NotRead => {
                            " (removed with no recording read, needs the recording:"
                        }
                    })?;
                    for removal in removals {
                        write!(f, " {removal};")?;
                    }
                    f.write_str(")")?
                }
                UntimedCause::Requested(coverage) => write!(
                    f,
                    " (requested: {} answered, {} unaligned, {} refused, {} unrequested)",
                    coverage.answered, coverage.unaligned, coverage.refused, coverage.unrequested
                )?,
                UntimedCause::Unrecorded => f.write_str(" (no cause recorded)")?,
            }
        }
        Ok(())
    }
}

impl PartialFaResult {
    /// What is untimed, and why.
    pub(super) const fn account(&self) -> &UntimedAccount {
        &self.account
    }
}

/// The final missing slots at a source-checked utterance. Only completion
/// can issue this view, so an edit cannot be matched to another utterance's
/// missing positions.
pub(crate) struct FinalUntimedSlots<'a> {
    index: UtteranceIdx,
    utterance: &'a Utterance,
    missing: &'a [WordIdx],
}

impl<'a> FinalUntimedSlots<'a> {
    pub(crate) fn into_parts(self) -> (UtteranceIdx, &'a Utterance, &'a [WordIdx]) {
        (self.index, self.utterance, self.missing)
    }
}

/// The lexical/timing projection a completion account actually described.
/// Retained in output admission so later cosmetic transforms cannot change
/// that projection while carrying the old complete/partial account to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DurableFaTimingCensus(Arc<[UtteranceProjection]>);

#[derive(Debug, PartialEq, Eq)]
struct UtteranceProjection {
    speaker: talkbank_model::model::SpeakerCode,
    words: LexicalSlots,
    bullet: Option<BulletExtent>,
    wor: Option<WrittenWorSlots>,
    presence: RecordingPresence,
}

/// Admitted sidecar slots in written order. A stretch belongs to a specific
/// gap among these words, but never occupies their lexical index domain.
#[derive(Debug, PartialEq, Eq)]
struct WrittenWorSlots(Box<[WrittenWorSlot<Box<str>>]>);

#[derive(Debug, PartialEq, Eq)]
enum WrittenWorSlot<Text> {
    Word(WordProjection<Text>),
    Stretch(WrittenStretch),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WrittenStretch {
    kind: UntranscribedStatus,
    interval: Option<WrittenTiming>,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize)]
struct WordProjection<Text> {
    text: Text,
    /// Literal output coordinates, in any order: the census is also taken
    /// of an output not yet validated. Provenance is not recoverable from a
    /// CHAT bullet.
    interval: Option<WrittenTiming>,
    #[serde(skip)]
    purpose: WorSlotPurpose,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorSlotPurpose {
    Required,
    Other,
}

impl WrittenWorSlots {
    fn observe(tier: &WorTier) -> impl Iterator<Item = WrittenWorSlot<&str>> {
        tier.items.iter().filter_map(|item| match item {
            WorItem::Word(word) => Some(WrittenWorSlot::Word(WordProjection {
                text: word.cleaned_text(),
                interval: word.inline_bullet.as_ref().map(|bullet| bullet.timing),
                purpose: if WorSlotMembershipPolicy::FilteredLexicalV1.admits(word) {
                    WorSlotPurpose::Required
                } else {
                    WorSlotPurpose::Other
                },
            })),
            WorItem::Untranscribed(stretch) => Some(WrittenWorSlot::Stretch(WrittenStretch {
                kind: stretch.kind(),
                interval: stretch.bullet().map(|bullet| bullet.timing),
            })),
            WorItem::Separator { .. } => None,
        })
    }

    fn of(tier: &WorTier) -> Self {
        Self(
            Self::observe(tier)
                .map(|slot| match slot {
                    WrittenWorSlot::Word(word) => WrittenWorSlot::Word(WordProjection {
                        text: word.text.into(),
                        interval: word.interval,
                        purpose: word.purpose,
                    }),
                    WrittenWorSlot::Stretch(stretch) => WrittenWorSlot::Stretch(stretch),
                })
                .collect(),
        )
    }

    fn is_preserved_in(&self, tier: &WorTier) -> bool {
        self.0
            .iter()
            .map(|slot| match slot {
                WrittenWorSlot::Word(word) => WrittenWorSlot::Word(WordProjection {
                    text: word.text.as_ref(),
                    interval: word.interval,
                    purpose: word.purpose,
                }),
                WrittenWorSlot::Stretch(stretch) => WrittenWorSlot::Stretch(*stretch),
            })
            .eq(Self::observe(tier))
    }

    fn words(&self) -> impl Iterator<Item = &WordProjection<Box<str>>> {
        self.0.iter().filter_map(|slot| match slot {
            WrittenWorSlot::Word(word) => Some(word),
            WrittenWorSlot::Stretch(_) => None,
        })
    }
}

impl UtteranceProjection {
    fn of(utterance: &Utterance) -> Self {
        Self {
            speaker: utterance.main.speaker.clone(),
            words: LexicalSlots::capture(utterance),
            bullet: utterance
                .main
                .content
                .bullet
                .as_ref()
                .map(BulletExtent::of_state),
            wor: utterance.wor_tier().map(WrittenWorSlots::of),
            presence: RecordingPresence::of(utterance),
        }
    }

    fn is_preserved_in(&self, utterance: &Utterance) -> bool {
        self.speaker == utterance.main.speaker
            && self.words.matches(utterance)
            && self.bullet
                == utterance
                    .main
                    .content
                    .bullet
                    .as_ref()
                    .map(BulletExtent::of_state)
            && self.presence == RecordingPresence::of(utterance)
            && match (&self.wor, utterance.wor_tier()) {
                (None, None) => true,
                (Some(written), Some(candidate)) => written.is_preserved_in(candidate),
                (None, Some(_)) | (Some(_), None) => false,
            }
    }

    /// Both diagnostics and the receipt read the emitted `%wor` tier.
    /// Working main-tier timings are never evidence that a slot was written.
    fn missing_slots(&self, count: usize) -> Option<Vec<WordIdx>> {
        let Some(tier) = &self.wor else {
            return Some((0..count).map(WordIdx::new).collect());
        };
        let mut seen = 0;
        let mut missing = Vec::new();
        for slot in tier
            .words()
            .filter(|slot| slot.purpose == WorSlotPurpose::Required)
        {
            if !slot
                .interval
                .as_ref()
                .is_some_and(|interval| interval.try_admit().is_ok())
            {
                missing.push(WordIdx::new(seen));
            }
            seen += 1;
        }
        (seen == count).then_some(missing)
    }
}

impl DurableFaTimingCensus {
    pub(crate) fn of(file: &talkbank_model::ChatFile) -> Self {
        Self(file.utterances().map(UtteranceProjection::of).collect())
    }

    pub(crate) fn is_preserved_in(&self, file: &talkbank_model::ChatFile) -> bool {
        // The checker visits one candidate utterance at a time. Keep the
        // admitted census, without constructing another file-sized copy.
        let mut after = file.utterances();
        self.0.iter().all(|before| {
            after
                .next()
                .is_some_and(|after| before.is_preserved_in(after))
        }) && after.next().is_none()
    }

    /// Project the already checked census. Positional indices are in final
    /// utterance and word-tier order, including a slot for an absent tier.
    pub(super) fn written_word_timings(&self) -> impl serde::Serialize + '_ {
        struct UtteranceTimings<'a>(&'a [UtteranceProjection]);

        #[derive(serde::Serialize)]
        struct UtteranceTiming<'a> {
            speaker: &'a str,
            wor: Option<WrittenWords<'a>>,
        }

        // The existing receipt indexes the lexical iterator. Stretch
        // placement is a write-gate check and does not change that schema.
        struct WrittenWords<'a>(&'a WrittenWorSlots);

        impl serde::Serialize for WrittenWords<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.words())
            }
        }

        impl serde::Serialize for UtteranceTimings<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().map(|utterance| UtteranceTiming {
                    speaker: utterance.speaker.as_str(),
                    wor: utterance.wor.as_ref().map(WrittenWords),
                }))
            }
        }

        UtteranceTimings(&self.0)
    }

    pub(super) fn boundary_origins<'a>(
        &'a self,
        origins: &'a crate::chat_ops::fa::WrittenBoundaryOrigins,
    ) -> Option<impl serde::Serialize + 'a> {
        use crate::chat_ops::fa::BoundaryPair;

        #[derive(serde::Serialize)]
        struct Evidence<'a> {
            schema_version: u8,
            utterances: Utterances<'a>,
        }

        struct Utterances<'a>(
            &'a [UtteranceProjection],
            &'a crate::chat_ops::fa::WrittenBoundaryOrigins,
        );
        struct Tier<'a>(
            &'a WrittenWorSlots,
            Option<&'a std::collections::BTreeMap<usize, BoundaryPair>>,
        );

        #[derive(serde::Serialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum Slot<'a> {
            Recorded {
                #[serde(flatten)]
                pair: &'a BoundaryPair,
            },
            Unrecorded,
            Untimed,
        }

        impl serde::Serialize for Utterances<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.iter().enumerate().map(|(index, utterance)| {
                    utterance
                        .wor
                        .as_ref()
                        .map(|tier| Tier(tier, self.1.slots(UtteranceIdx::new(index))))
                }))
            }
        }

        impl serde::Serialize for Tier<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.collect_seq(self.0.words().enumerate().map(|(word, slot)| {
                    let Some(interval) = slot
                        .interval
                        .as_ref()
                        .filter(|interval| interval.try_admit().is_ok())
                    else {
                        return Slot::Untimed;
                    };
                    match self.1.and_then(|origins| origins.get(&word)) {
                        Some(pair) if pair.matches_written(interval.start_ms, interval.end_ms) => {
                            Slot::Recorded { pair }
                        }
                        _ => Slot::Unrecorded,
                    }
                }))
            }
        }

        origins.is_retained().then_some(Evidence {
            schema_version: 1,
            utterances: Utterances(&self.0, origins),
        })
    }
}

impl RequiredFaTiming {
    /// Bind the obligations to the input as parsed, before any stage edits
    /// the working model. The main-bullet binding decides which bullet an
    /// utterance not in the recording may keep: its given one under `keep`
    /// and `exact`, none under `derive`. One owner, so the bullet completion
    /// permits is the bullet the projection restores.
    ///
    /// # Errors
    /// The binding was made from a different document (an utterance it does
    /// not cover): an internal fault.
    pub(super) fn bind(
        source: &SourceBoundDocument,
        main_bullets: &crate::chat_ops::fa::MainBulletAuthority,
    ) -> Result<Self, crate::chat_ops::fa::KeptBulletError> {
        let submitted = source.submitted_census().clone();
        let mut permitted_off_record = BTreeMap::new();
        for (ordinal, utterance) in submitted.utterances().iter().enumerate() {
            let index = UtteranceIdx::new(ordinal);
            if let RecordingPresence::NotInRecording(_) = utterance.presence()
                && let Some(bullet) = main_bullets.off_record_bullet(index)?
            {
                permitted_off_record.insert(index, BulletExtent::of(&bullet));
            }
        }
        Ok(Self(Arc::new(TimingObligations {
            submitted,
            permitted_off_record,
        })))
    }

    /// Measure `result` against the source's obligations.
    ///
    /// A changed lexical structure is an internal failure (the aligner may
    /// change timing, never words), and so is timing on an utterance not in
    /// the recording. Otherwise the result is complete, or partial with the
    /// account of every untimed word owed timing; both are written, with
    /// the account of the utterances left out on purpose beside them.
    pub(super) fn admit(&self, result: WritableFaResult) -> Result<FaCompletion, ServerError> {
        // Why an utterance is untimed is decided by grouping, which records a
        // refused window, or a run it could not place, as a decision on the
        // utterance's line (grouping's line indices are the output's: no
        // later step adds or removes a line). Read from the typed strategy,
        // every FA strategy named, so a new one decides here whether it
        // explains an untimed utterance. Indexed once: decisions and untimed
        // utterances can each number in the thousands.
        let causes: BTreeMap<LineIdx, UntimedCause> = result
            .evidence
            .decisions
            .iter()
            .filter_map(|decision| {
                let cause = match &decision.strategy {
                    DecisionStrategy::Fa(FaStrategy::WindowRefused(window)) => {
                        UntimedCause::WindowRefused((*window).into())
                    }
                    DecisionStrategy::Fa(FaStrategy::UnplaceableRun) => UntimedCause::NotPlaced,
                    DecisionStrategy::Fa(FaStrategy::LocalizationUnavailable) => {
                        UntimedCause::LocalizationUnavailable
                    }
                    DecisionStrategy::Fa(
                        FaStrategy::GapFilled
                        | FaStrategy::BoundaryAveraged
                        | FaStrategy::LisRemoval
                        | FaStrategy::TimingStripped
                        | FaStrategy::WordsTimingDropped
                        | FaStrategy::NarrowBulletRescued
                        | FaStrategy::KeptBulletWindowWidened
                        | FaStrategy::WordsClampedToKeptBullet
                        | FaStrategy::WordsUntimedForKeptAbsence
                        | FaStrategy::TimingProvenance
                        | FaStrategy::WindowSplitAtAnchors(_)
                        | FaStrategy::SearchCorridor(_),
                    )
                    | DecisionStrategy::Utr(_)
                    | DecisionStrategy::Monotonicity(_)
                    | DecisionStrategy::Coref(_)
                    | DecisionStrategy::Utseg(_) => return None,
                };
                Some((decision.line_idx, cause))
            })
            .collect();
        // Timing removed while ordering utterances. Source-fit drops are
        // admitted separately against the slots still untimed after retry.
        let mut removed: BTreeMap<UtteranceIdx, Vec<WordTimingRemovalTrace>> = BTreeMap::new();
        for located in result
            .evidence
            .timing_decisions
            .iter()
            .filter_map(FaTimingDecisionTrace::word_timing_removal)
        {
            removed
                .entry(UtteranceIdx::new(located.utterance_idx))
                .or_default()
                .push(located.removal);
        }
        // What the requests covering each utterance yielded, from the run's
        // group evidence. An utterance no grouping decision names is
        // explained by these, or by nothing: absence here is `Unrecorded`,
        // never a cause the run did not observe.
        let mut coverage: BTreeMap<UtteranceIdx, RequestCoverage> = BTreeMap::new();
        for evidence in result.evidence.group_evidence() {
            let mut group = RequestCoverage::default();
            group.count(&evidence.group.span);
            for &utterance in &evidence.group.utterances {
                coverage.entry(utterance).or_default().add(group);
            }
        }
        let document = result.document.document();
        let mut utterances = document
            .lines()
            .iter()
            .enumerate()
            .filter_map(|(line, entry)| match entry {
                Line::Utterance(utterance) => Some((line, utterance.as_ref())),
                _ => None,
            })
            .zip(&*result.document.timing_census().0);
        // Both accounts are located in the output document, the one they
        // describe; an index it does not hold is an internal fault
        // (`ServerError::UtteranceLocation`), never an invented position.
        let mut required_words = 0;
        let mut untimed = RecordedBuilder::new(document);
        let mut excluded = RecordedBuilder::new(document);
        let submitted = self.0.submitted.utterances();
        for (ordinal, expected) in submitted.iter().enumerate() {
            let index = UtteranceIdx::new(ordinal);
            let Some(((line, utterance), written)) = utterances.next() else {
                return Err(AlignmentCompletionFailure::SourceChanged { utterance: index }.into());
            };
            if !expected.matches_output(&written.speaker, written.presence, &written.words) {
                return Err(AlignmentCompletionFailure::SourceChanged { utterance: index }.into());
            }
            let word_count = expected.word_count();
            let Some(missing) = written.missing_slots(word_count) else {
                return Err(AlignmentCompletionFailure::SourceChanged { utterance: index }.into());
            };
            match expected.presence() {
                RecordingPresence::InRecording => {
                    required_words += word_count;
                    if !missing.is_empty() {
                        let mut removals = removed.remove(&index).unwrap_or_default();
                        if let Some(kept) =
                            result
                                .evidence
                                .kept_word_cuts
                                .unresolved_removal(FinalUntimedSlots {
                                    index,
                                    utterance,
                                    missing: &missing,
                                })
                        {
                            removals.insert(0, kept);
                        }
                        let utterance_untimed = UntimedUtterance {
                            utterance: index,
                            words: word_count,
                            untimed: missing,
                            cause: match (
                                (!removals.is_empty()).then_some(removals),
                                causes.get(&LineIdx::new(line)),
                                coverage.get(&index),
                            ) {
                                (Some(removals), _, _) => UntimedCause::Removed {
                                    removals,
                                    recording: result.evidence.recording(),
                                },
                                (None, Some(decided), _) => decided.clone(),
                                (None, None, Some(requested)) => {
                                    UntimedCause::Requested(*requested)
                                }
                                (None, None, None) => UntimedCause::Unrecorded,
                            },
                        };
                        untimed.push(utterance_untimed)?;
                    }
                }
                RecordingPresence::NotInRecording(postcode) => {
                    // Nothing in the recording can time it: a timed word, or
                    // a bullet other than the one the input gave under a
                    // keeping policy, is a placement the pipeline invented.
                    if missing.len() != word_count
                        || has_existing_fa_word_timing(utterance)
                        || written.bullet.as_ref() != self.0.permitted_off_record.get(&index)
                    {
                        return Err(AlignmentCompletionFailure::OffRecordUtteranceTimed {
                            utterance: index,
                        }
                        .into());
                    }
                    excluded.push(ExcludedUtterance {
                        utterance: index,
                        words: word_count,
                        postcode,
                    })?;
                }
            }
        }
        if utterances.next().is_some() {
            return Err(AlignmentCompletionFailure::SourceChanged {
                utterance: UtteranceIdx::new(submitted.len()),
            }
            .into());
        }
        let exclusions = excluded.finish().map(ExclusionAccount);
        Ok(match untimed.finish() {
            None => FaCompletion::Complete(CompleteFaResult { result, exclusions }),
            Some(utterances) => FaCompletion::Partial(PartialFaResult {
                result,
                account: UntimedAccount {
                    required_words,
                    utterances,
                },
                exclusions,
            }),
        })
    }
}

#[cfg(test)]
mod tests;
