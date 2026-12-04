//! Dispatch units: how FA groups become worker requests, and how the
//! requests' timings become group timings again.
//!
//! # Why groups and requests are different things
//!
//! A group (`chat_ops::fa::FaGroup`) is the unit of INJECTION: its timings
//! are written back by walking its words with one cursor. A request is the
//! unit of EXECUTION: one window of audio, within the engine budget, and the
//! words aligned against it. For an ordinary group the two coincide. For an
//! anchored group (one over-budget utterance split at recovered word anchors)
//! they do not: it is one group and requests only for admitted pieces.
//! Unavailable pieces own their original words but have no request or cache key.
//!
//! So everything that is about a REQUEST (cache keys, cache admission, worker
//! dispatch, raw evidence, fallback) is per [`DispatchUnit`], and everything
//! that is about the TRANSCRIPT (`%wor` reuse, injection, post-processing)
//! stays per group. [`UnitLedger::assemble`] is the one place unit timings
//! become group timings: full contextual replies are admitted against their
//! request, then only owned words are concatenated, with explicit untimed slots
//! for unavailable ranges. Context words are never injected twice.
//!
//! ```mermaid
//! flowchart LR
//!     groups["groups (FaGroup)"] -->|"DispatchPlan::build"| plan["one PlannedGroup per group,<br/>its units by shape"]
//!     plan -->|"UnitLedger::open"| ledger["per group: Reused, or<br/>one receiving slot per request"]
//!     plan -->|"mint once with slot"| ticket["unique ReplyTicket"]
//!     ticket -->|"cache hit, or prepared worker reply"| retained["consume ticket; complete its slot"]
//!     retained --> ledger
//!     ledger -->|"assemble"| timings["group timings, word order"]
//!     timings --> inject["injection (unchanged)"]
//! ```
//!
//! # The shape is the index
//!
//! The plan holds each group's units in the group's own shape (one unit, or
//! the pieces), and the ledger holds each group's resolution in the same
//! shape: a group reused from `%wor` is `Reused` and has no request slots at
//! all, and every request slot is paired with the unit it awaits. Assembly
//! therefore walks pairs, never parallel arrays. Each request's unique ticket
//! owns its receiving destination through cache lookup and inference. No free
//! ledger/unit pair, ordinal lookup, or duplicate insertion is available.

mod replies;
mod resolution;
pub(in crate::fa) use replies::ReplyTicket;
pub(in crate::fa) use replies::UnitResolution;
use replies::{ReplyProgress, ReplySlot};

mod inference;
use inference::RetainUnitResults;

mod cache;
pub(super) use cache::{
    AdmittedCacheAnswer, CacheEvidenceLayer, CandidateCacheReceipts, collect_candidate_cache,
};

use talkbank_model::WordIdx;
use tracing::{info, warn};

use super::FaCacheUnitAdmission;
use super::preparation::{BoundFaWork, FaPreparationContext, PreparedFaPopulation};
use super::reuse::{PreparedFaGroup, ReusedFaGroup};
use super::transport::{FaInferencePlan, FaWorkerBatch, FaWorkerTransport, plan_fa_inference};
use crate::api::DurationMs;
use crate::chat_ops::CacheKey;
use crate::chat_ops::fa::coordinates::FaWindow;
use crate::chat_ops::fa::resource_partition::{ResourcePart, ResourceUnavailable};
use crate::chat_ops::fa::{
    AnchoredPart, AnchoredPiece, FaGroup, FaWord, GroupUnit, GroupUnits, UnavailablePiece,
    WordTiming, cache_key,
};
use crate::error::ServerError;
use crate::runner::util::{FileStage, ProgressSender, ProgressUpdate};
use crate::types::results::{FaGroupContents, FaGroupEvidence};
use crate::types::traces::{
    FaEvidenceSourceTrace, FaFallbackEventTrace, FaGroupSpanTrace, FaPieceTrace, TimingTrace,
};

/// A group's position in grouping's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GroupOrdinal(usize);

impl GroupOrdinal {
    /// The ordinal as evidence and logs spell it.
    pub(super) const fn index(self) -> usize {
        self.0
    }
}

impl std::fmt::Display for GroupOrdinal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// A request's position in one file's [`DispatchPlan`], for request ids,
/// logs and evidence. Minted only by [`DispatchPlan::build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnitOrdinal(usize);

impl UnitOrdinal {
    /// The ordinal as evidence, request ids and logs spell it.
    pub(crate) const fn index(self) -> usize {
        self.0
    }
}

impl std::fmt::Display for UnitOrdinal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Source-owned request capability. A piece keeps context, owned output range
/// and window together, so dispatch cannot combine independently chosen parts.
#[derive(Debug, Clone, Copy)]
enum UnitRequest<'g> {
    Whole(GroupUnit<'g>),
    Piece(&'g AnchoredPiece),
}

impl<'g> UnitRequest<'g> {
    fn input(self) -> GroupUnit<'g> {
        match self {
            Self::Whole(request) => request,
            Self::Piece(piece) => GroupUnit::from_piece(piece),
        }
    }

    fn words(self) -> &'g [FaWord] {
        match self {
            Self::Whole(request) => request.words(),
            Self::Piece(piece) => piece.request_words(),
        }
    }

    const fn window(self) -> FaWindow {
        match self {
            Self::Whole(request) => request.window(),
            Self::Piece(piece) => piece.window(),
        }
    }
}

/// A cache key plus transcript coordinates. Equal scopes can share model
/// work even when their projections own different ranges of the reply.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct RequestScope(std::sync::Arc<ScopeData>);

#[derive(Debug, PartialEq, Eq, Hash)]
struct ScopeData {
    key: crate::chat_ops::fa::RecordingKey,
    words: Vec<SourceWordPosition>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct SourceWordPosition {
    utterance: talkbank_model::UtteranceIdx,
    word: WordIdx,
}

impl RequestScope {
    fn for_request(request: GroupUnit<'_>, keying: &RequestKeying<'_>) -> Self {
        let words = request.words();
        let texts: Vec<_> = words.iter().map(|word| word.text.clone()).collect();
        Self(std::sync::Arc::new(ScopeData {
            key: keying.key(&texts, request.window()),
            words: words
                .iter()
                .map(|word| SourceWordPosition {
                    utterance: word.utterance_index,
                    word: word.utterance_word_index,
                })
                .collect(),
        }))
    }

    /// The key this request's rows are read and written under.
    pub(super) fn key(&self) -> &CacheKey {
        self.0.key.current()
    }

    /// The same request under the recording's earlier identity, whose rows
    /// are carried forward when the current key has none.
    pub(super) fn carried(&self) -> Option<crate::chat_ops::fa::CarriedKey<'_>> {
        self.0.key.carried()
    }
}

/// A proposal and the scope derived from its own words and window.
/// The cache and preparer cannot take a key from another proposal.
#[derive(Clone)]
pub(super) struct ScopedFaRequest<'g> {
    input: GroupUnit<'g>,
    scope: RequestScope,
}

impl<'g> ScopedFaRequest<'g> {
    pub(super) fn proposed(input: GroupUnit<'g>, context: FaPreparationContext<'_>) -> Self {
        Self {
            input,
            scope: RequestScope::for_request(input, &RequestKeying::of(&context)),
        }
    }

    pub(super) const fn input(&self) -> GroupUnit<'g> {
        self.input
    }

    pub(super) const fn scope(&self) -> &RequestScope {
        &self.scope
    }

    pub(super) fn into_scope(self) -> RequestScope {
        self.scope
    }
}

/// One FA request: some consecutive words of one group, the window they are
/// aligned against, and the request's cache identity.
#[derive(Debug)]
pub struct DispatchUnit<'g> {
    ordinal: UnitOrdinal,
    group: GroupOrdinal,
    request: UnitRequest<'g>,
    scope: RequestScope,
}

impl<'g> DispatchUnit<'g> {
    pub(super) fn supplied(
        source: &'g crate::chat_ops::fa::SuppliedRetrySource,
        context: FaPreparationContext<'_>,
    ) -> Self {
        Self::keyed(
            UnitOrdinal(0),
            GroupOrdinal(0),
            UnitRequest::Whole(source.request()),
            &RequestKeying::of(&context),
        )
    }
    /// Key one request and place it in the plan.
    fn keyed(
        ordinal: UnitOrdinal,
        group: GroupOrdinal,
        request: UnitRequest<'g>,
        key: &RequestKeying<'_>,
    ) -> Self {
        Self {
            ordinal,
            group,
            request,
            scope: RequestScope::for_request(request.input(), key),
        }
    }

    /// This unit's position in its plan.
    pub(crate) const fn ordinal(&self) -> UnitOrdinal {
        self.ordinal
    }

    /// The group whose words this unit aligns.
    pub(super) const fn group(&self) -> GroupOrdinal {
        self.group
    }

    /// The words this request aligns, in order.
    pub(crate) fn words(&self) -> &'g [FaWord] {
        self.request.words()
    }

    #[cfg(test)]
    pub(super) fn owned_range(&self) -> std::ops::Range<usize> {
        match self.request {
            UnitRequest::Whole(_) => 0..self.words().len(),
            UnitRequest::Piece(piece) => piece.owned_range(),
        }
    }

    pub(super) fn input(&self) -> GroupUnit<'g> {
        self.request.input()
    }

    pub(super) fn scoped(&self) -> ScopedFaRequest<'g> {
        ScopedFaRequest {
            input: self.input(),
            scope: self.scope.clone(),
        }
    }

    pub(super) const fn scope(&self) -> &RequestScope {
        &self.scope
    }

    /// The window this request aligns against, within the engine budget.
    pub(crate) fn window(&self) -> FaWindow {
        self.request.window()
    }

    /// The request's content-addressed cache identity.
    pub(crate) fn cache_key(&self) -> &CacheKey {
        self.scope.key()
    }
}

/// The run facts every request's cache key is computed from.
/// Everything an FA request's cache key depends on besides its words and
/// window: the one place a key is computed ([`Self::key`]), so the key
/// formula cannot drift between the preparation, candidate and dispatch
/// sites that each used to spell it out.
pub(super) struct RequestKeying<'a> {
    identity: &'a crate::chat_ops::fa::RecordingIdentity,
    whisper_text: crate::chat_ops::fa::WhisperTextMode,
    engine: crate::types::engines::FaEngineName,
    language: crate::chat_ops::fa::FaKeyLanguage,
}

impl<'a> RequestKeying<'a> {
    /// The keying for `engine` aligning the recording `identity` names in
    /// `language`.
    pub(super) fn new(
        identity: &'a crate::chat_ops::fa::RecordingIdentity,
        whisper_text: crate::chat_ops::fa::WhisperTextMode,
        engine: crate::types::engines::FaEngineName,
        language: &crate::api::LanguageCode3,
    ) -> Self {
        Self {
            identity,
            whisper_text,
            engine,
            language: crate::chat_ops::fa::FaKeyLanguage::for_engine(engine, language),
        }
    }

    /// The keying of one preparation context.
    pub(super) fn of(context: &FaPreparationContext<'a>) -> Self {
        Self::new(
            context.audio.identity(),
            context.params.whisper_text,
            context.params.engine,
            context.worker_lang,
        )
    }

    /// The cache key of `words` aligned in `window`, and the same request's
    /// key under the recording's earlier identity.
    pub(super) fn key(
        &self,
        words: &[String],
        window: crate::chat_ops::fa::coordinates::FaWindow,
    ) -> crate::chat_ops::fa::RecordingKey {
        self.identity.keys(|audio| {
            cache_key(
                words,
                audio,
                window.audio_start().get(),
                window.end().get(),
                self.whisper_text,
                self.engine,
                &self.language,
            )
        })
    }
}

/// One piece's request and the words it starts and ends at, for evidence.
#[derive(Debug)]
struct PlannedPiece<'g> {
    unit: DispatchUnit<'g>,
    first_word: WordIdx,
    last_word: WordIdx,
}

/// One original word range, either an actual request or an explicit non-request.
#[derive(Debug)]
enum PlannedPart<'g> {
    Request(PlannedPiece<'g>),
    Unavailable(Unrequested<'g>),
}

/// Historical declared-capacity evidence and actual resource refusals remain
/// distinct. Neither variant owns a request slot or an execution capability.
#[derive(Debug, Clone, Copy)]
enum Unrequested<'g> {
    Declared(&'g UnavailablePiece),
    Resource(&'g ResourceUnavailable),
}

impl Unrequested<'_> {
    fn words(&self) -> &[FaWord] {
        match self {
            Self::Declared(piece) => piece.words(),
            Self::Resource(piece) => piece.words(),
        }
    }
    fn first_word(&self) -> WordIdx {
        match self {
            Self::Declared(piece) => piece.first_word(),
            Self::Resource(piece) => piece.first_word(),
        }
    }
    fn last_word(&self) -> WordIdx {
        match self {
            Self::Declared(piece) => piece.last_word(),
            Self::Resource(piece) => piece.last_word(),
        }
    }
    fn window_trace(&self) -> crate::types::traces::RefusedWindowTrace {
        match self {
            Self::Declared(piece) => piece.refusal().into(),
            Self::Resource(piece) => crate::types::traces::RefusedWindowTrace::Resource {
                start_ms: piece.window().audio_start().get(),
                end_ms: piece.window().end().get(),
                constraint: piece.constraint().clone(),
            },
        }
    }
}

enum PartInput<'g> {
    Request(&'g AnchoredPiece),
    Unavailable(Unrequested<'g>),
}

fn plan_parts<'g>(
    parts: impl Iterator<Item = PartInput<'g>>,
    mut mint: impl FnMut() -> UnitOrdinal,
    group: GroupOrdinal,
    key: &RequestKeying<'_>,
) -> PlannedUnits<'g> {
    PlannedUnits::Pieces(
        parts
            .map(|part| match part {
                PartInput::Request(piece) => PlannedPart::Request(PlannedPiece {
                    unit: DispatchUnit::keyed(mint(), group, UnitRequest::Piece(piece), key),
                    first_word: piece.first_word(),
                    last_word: piece.last_word(),
                }),
                PartInput::Unavailable(piece) => PlannedPart::Unavailable(piece),
            })
            .collect(),
    )
}

/// A group's requests, in the group's own shape.
#[derive(Debug)]
enum PlannedUnits<'g> {
    /// A single group's one request.
    Whole(DispatchUnit<'g>),
    /// An anchored group's pieces, in word order.
    Pieces(Vec<PlannedPart<'g>>),
}

/// One group and its requests.
#[derive(Debug)]
struct PlannedGroup<'g> {
    group: PlannedGroupInput<'g>,
    units: PlannedUnits<'g>,
}

#[derive(Debug)]
enum PlannedGroupInput<'g> {
    Reused(&'g ReusedFaGroup),
    Requests(&'g FaGroup),
}

impl<'g> PlannedGroupInput<'g> {
    const fn group(&self) -> &'g FaGroup {
        match self {
            Self::Reused(reused) => reused.group(),
            Self::Requests(group) => group,
        }
    }
}

impl<'g> PlannedGroup<'g> {
    /// The group's requests, in word order.
    fn units(&self) -> impl Iterator<Item = &DispatchUnit<'g>> {
        let (whole, pieces) = match &self.units {
            PlannedUnits::Whole(unit) => (Some(unit), [].iter()),
            PlannedUnits::Pieces(pieces) => (None, pieces.iter()),
        };
        whole
            .into_iter()
            .chain(pieces.filter_map(|part| match part {
                PlannedPart::Request(piece) => Some(&piece.unit),
                PlannedPart::Unavailable(_) => None,
            }))
    }
}

/// Every request one file's groups are executed as, held per group in each
/// group's own shape.
#[derive(Debug)]
pub struct DispatchPlan<'g> {
    groups: Vec<PlannedGroup<'g>>,
}

impl<'g> DispatchPlan<'g> {
    /// Lay out every group's requests and key each one.
    ///
    /// A single group is keyed by its own words and window, the same inputs
    /// its cache entries are written under, so they stay reachable.
    pub(super) fn build(
        groups: impl IntoIterator<Item = &'g FaGroup>,
        key: RequestKeying<'_>,
    ) -> Self {
        Self::keyed(groups.into_iter().map(PlannedGroupInput::Requests), key)
    }

    pub(super) fn prepared(groups: &'g [PreparedFaGroup], key: RequestKeying<'_>) -> Self {
        Self::keyed(
            groups.iter().map(|group| match group {
                PreparedFaGroup::Reused(reused) => PlannedGroupInput::Reused(reused),
                PreparedFaGroup::Requests(group) => PlannedGroupInput::Requests(group),
            }),
            key,
        )
    }

    fn keyed(groups: impl Iterator<Item = PlannedGroupInput<'g>>, key: RequestKeying<'_>) -> Self {
        let mut next_ordinal = 0usize;
        let mut mint = || {
            let ordinal = UnitOrdinal(next_ordinal);
            next_ordinal += 1;
            ordinal
        };
        let groups = groups
            .enumerate()
            .map(|(index, group)| {
                let ordinal = GroupOrdinal(index);
                let units = match group.group().units() {
                    GroupUnits::Whole(request) => PlannedUnits::Whole(DispatchUnit::keyed(
                        mint(),
                        ordinal,
                        UnitRequest::Whole(request),
                        &key,
                    )),
                    GroupUnits::Pieces(pieces) => plan_parts(
                        pieces.map(|part| match part {
                            AnchoredPart::Request(piece) => PartInput::Request(piece),
                            AnchoredPart::Unavailable(piece) => {
                                PartInput::Unavailable(Unrequested::Declared(piece))
                            }
                        }),
                        &mut mint,
                        ordinal,
                        &key,
                    ),
                    GroupUnits::Resource(pieces) => plan_parts(
                        pieces.map(|part| match part {
                            ResourcePart::Request(piece) => PartInput::Request(piece),
                            ResourcePart::Unavailable(piece) => {
                                PartInput::Unavailable(Unrequested::Resource(piece))
                            }
                        }),
                        &mut mint,
                        ordinal,
                        &key,
                    ),
                };
                PlannedGroup { group, units }
            })
            .collect();
        Self { groups }
    }

    /// Every unit, in plan order.
    pub(crate) fn units(&self) -> impl Iterator<Item = &DispatchUnit<'g>> {
        self.groups.iter().flat_map(PlannedGroup::units)
    }
}

/// How one group is being resolved, in the group's own shape.
enum GroupResolution<'p, 'g> {
    /// Reused whole from `%wor`: no request is awaited.
    Reused(&'g ReusedFaGroup),
    /// A single group's one request.
    Whole(ReplySlot<'p, 'g>),
    /// An anchored group's pieces, each paired with its bounds.
    Pieces(Vec<PartResolution<'p, 'g>>),
}

/// An unavailable part has no reply slot and cannot receive a worker result.
enum PartResolution<'p, 'g> {
    Request {
        slot: ReplySlot<'p, 'g>,
        piece: &'p PlannedPiece<'g>,
    },
    Unavailable(&'p Unrequested<'g>),
}

/// What has been resolved so far, one entry per group in plan order, each
/// paired with the planned group it resolves. Consumed by
/// [`UnitLedger::assemble`].
pub(super) struct UnitLedger<'p, 'g> {
    groups: Vec<(&'p PlannedGroup<'g>, GroupResolution<'p, 'g>)>,
}

pub(super) struct OpenedLedger<'p, 'g> {
    pub(super) ledger: UnitLedger<'p, 'g>,
    pub(super) replies: Vec<ReplyTicket<'p>>,
    progress: ReplyProgress,
    /// Requests already accounted for by whole-group transcript reuse.
    reused_units: usize,
}

impl<'p, 'g> UnitLedger<'p, 'g> {
    /// Carry the admitted reuse and mint each awaited slot with its only
    /// completion ticket. Reused and unavailable populations mint none.
    pub(super) fn open(plan: &'p DispatchPlan<'g>) -> OpenedLedger<'p, 'g> {
        let progress = ReplyProgress::for_plan(plan);
        let mut replies = Vec::new();
        let groups = plan
            .groups
            .iter()
            .map(|planned| {
                let resolution = match &planned.group {
                    PlannedGroupInput::Reused(reused) => {
                        progress.reused(planned);
                        GroupResolution::Reused(reused)
                    }
                    PlannedGroupInput::Requests(_) => match &planned.units {
                        PlannedUnits::Whole(unit) => {
                            let (slot, reply) = ReplySlot::open(unit, progress.clone());
                            replies.push(reply);
                            GroupResolution::Whole(slot)
                        }
                        PlannedUnits::Pieces(pieces) => GroupResolution::Pieces(
                            pieces
                                .iter()
                                .map(|part| match part {
                                    PlannedPart::Request(piece) => {
                                        let (slot, reply) =
                                            ReplySlot::open(&piece.unit, progress.clone());
                                        replies.push(reply);
                                        PartResolution::Request { slot, piece }
                                    }
                                    PlannedPart::Unavailable(piece) => {
                                        PartResolution::Unavailable(piece)
                                    }
                                })
                                .collect(),
                        ),
                    },
                };
                (planned, resolution)
            })
            .collect();
        OpenedLedger {
            ledger: Self { groups },
            replies,
            reused_units: progress.completed(),
            progress,
        }
    }

    /// Turn every group's resolution into its timings, in word order, with
    /// its evidence. THE place units become groups.
    ///
    /// A reused group takes its timings whole, and each of its requests is
    /// recorded as `wor_reuse`; any other group concatenates its requests'
    /// timings in piece order, which is word order. Every awaited request
    /// must have been resolved, and must have answered for exactly its own
    /// words, since injection walks the group's words with one cursor: a
    /// short or missing piece would shift every timing after it.
    pub(super) fn assemble(self, context: &str) -> Result<Vec<ResolvedGroup>, ServerError> {
        let mut missing: Vec<UnitOrdinal> = Vec::new();
        let mut resolved = Vec::with_capacity(self.groups.len());
        for (planned, resolution) in self.groups {
            let (timings, span) = match resolution {
                GroupResolution::Reused(reused) => {
                    let span = match &planned.units {
                        PlannedUnits::Whole(unit) => {
                            single_span(unit, FaEvidenceSourceTrace::WorReuse)
                        }
                        PlannedUnits::Pieces(pieces) => FaGroupSpanTrace::Anchored {
                            pieces: pieces
                                .iter()
                                .filter_map(|part| match part {
                                    PlannedPart::Request(piece) => {
                                        Some(piece_trace(piece, FaEvidenceSourceTrace::WorReuse))
                                    }
                                    PlannedPart::Unavailable(_) => None,
                                })
                                .collect(),
                            unrequested: pieces
                                .iter()
                                .filter_map(|part| match part {
                                    PlannedPart::Request(_) => None,
                                    PlannedPart::Unavailable(piece) => Some(unrequested_trace(
                                        piece,
                                        crate::types::traces::UnrequestedRangeSource::WorReuse,
                                    )),
                                })
                                .collect(),
                        },
                    };
                    (reused.project_timings(), span)
                }
                GroupResolution::Whole(slot) => {
                    let (unit, answer) = slot.receive();
                    let Some(answer) = answer else {
                        missing.push(unit.ordinal);
                        continue;
                    };
                    let (timings, source) = owned_timings(unit, answer);
                    (timings, single_span(unit, source))
                }
                GroupResolution::Pieces(pieces) => {
                    let mut timings = Vec::new();
                    let mut traces = Vec::with_capacity(pieces.len());
                    let mut unrequested = Vec::new();
                    let missing_before = missing.len();
                    for part in pieces {
                        match part {
                            PartResolution::Unavailable(piece) => {
                                timings.extend(std::iter::repeat_n(None, piece.words().len()));
                                unrequested.push(unrequested_trace(
                                    piece,
                                    crate::types::traces::UnrequestedRangeSource::Unaligned,
                                ));
                            }
                            PartResolution::Request { slot, piece } => {
                                let (unit, answer) = slot.receive();
                                match answer {
                                    None => missing.push(unit.ordinal),
                                    Some(answer) => {
                                        let (owned, source) = owned_timings(unit, answer);
                                        traces.push(piece_trace(piece, source));
                                        timings.extend(owned);
                                    }
                                }
                            }
                        }
                    }
                    // A group with an unresolved request has nothing to
                    // assemble; the missing list below names every such
                    // request and fails the file.
                    if missing.len() > missing_before {
                        continue;
                    }
                    (
                        timings,
                        FaGroupSpanTrace::Anchored {
                            pieces: traces,
                            unrequested,
                        },
                    )
                }
            };
            resolved.push(ResolvedGroup {
                contents: group_contents(planned.group.group(), span),
                timings,
            });
        }
        if missing.is_empty() {
            Ok(resolved)
        } else {
            Err(ServerError::Validation(format!(
                "{context} completed without timings for request(s): {:?}",
                missing.iter().map(|unit| unit.0).collect::<Vec<_>>()
            )))
        }
    }
}

/// The timings a resolution contributes to its group: all of a whole
/// group's, or only a piece's owned words (its borrowed context words are
/// another piece's). The resolution was bound to this request when it was
/// made, so there is nothing left to refuse.
fn owned_timings(
    unit: &DispatchUnit<'_>,
    answer: UnitResolution,
) -> (Vec<Option<WordTiming>>, FaEvidenceSourceTrace) {
    let (timings, source) = answer.into_parts();
    let owned = match unit.request {
        UnitRequest::Whole(_) => timings,
        UnitRequest::Piece(piece) => {
            let owned = piece.owned_range();
            timings
                .into_iter()
                .skip(owned.start)
                .take(owned.len())
                .collect()
        }
    };
    (owned, source)
}

/// A single group's evidence span.
fn single_span(unit: &DispatchUnit<'_>, source: FaEvidenceSourceTrace) -> FaGroupSpanTrace {
    FaGroupSpanTrace::Single {
        source,
        cache_key: unit.cache_key().as_str().to_owned(),
    }
}

/// One piece's evidence.
fn piece_trace(piece: &PlannedPiece<'_>, source: FaEvidenceSourceTrace) -> FaPieceTrace {
    FaPieceTrace {
        start_ms: piece.unit.window().audio_start().get(),
        end_ms: piece.unit.window().end().get(),
        first_word: piece.first_word.raw(),
        last_word: piece.last_word.raw(),
        source,
        cache_key: piece.unit.cache_key().as_str().to_owned(),
        context: match piece.unit.request {
            UnitRequest::Piece(source) => Some(crate::types::traces::FaPieceContextTrace {
                first_word: source.request_words()[0].utterance_word_index.raw(),
                last_word: source.request_words()[source.request_words().len() - 1]
                    .utterance_word_index
                    .raw(),
                ownership_start_ms: source.ownership_window().audio_start().get(),
                ownership_end_ms: source.ownership_window().end().get(),
            }),
            UnitRequest::Whole(_) => None,
        },
    }
}

fn unrequested_trace(
    piece: &Unrequested<'_>,
    source: crate::types::traces::UnrequestedRangeSource,
) -> crate::types::traces::FaUnrequestedPieceTrace {
    crate::types::traces::FaUnrequestedPieceTrace {
        first_word: piece.first_word().raw(),
        last_word: piece.last_word().raw(),
        window: piece.window_trace(),
        source,
    }
}

/// The evidence of one group: what it holds and how it was executed.
fn group_contents(group: &FaGroup, span: FaGroupSpanTrace) -> FaGroupContents {
    FaGroupContents {
        audio_start_ms: DurationMs(group.audio_start_ms()),
        audio_end_ms: DurationMs(group.audio_end_ms()),
        utterances: group.utterance_indices(),
        words: group.words().map(|w| w.text.clone()).collect(),
        word_ids: group.words().map(|word| word.stable_id()).collect(),
        source_windows: group.source_windows(),
        span,
    }
}

/// One group's assembled timings and its evidence.
#[derive(Debug)]
pub(crate) struct ResolvedGroup {
    timings: Vec<Option<WordTiming>>,
    contents: FaGroupContents,
}

impl ResolvedGroup {
    #[cfg(test)]
    pub(super) fn timings(&self) -> &[Option<WordTiming>] {
        &self.timings
    }

    /// Freeze the producer trace before moving each original timing into
    /// CHAT projection. The trace remains pre-injection by construction.
    pub(crate) fn into_projection(self) -> (Vec<Option<WordTiming>>, FaGroupEvidence) {
        let pre_injection_timings = self
            .timings
            .iter()
            .map(|timing| timing.as_ref().map(TimingTrace::from_word_timing))
            .collect();
        (
            self.timings,
            FaGroupEvidence {
                group: self.contents,
                pre_injection_timings,
            },
        )
    }
}

/// Everything resolution produced for a file's groups.
pub(super) struct ResolvedGroups {
    groups: Vec<ResolvedGroup>,
    /// Engine fallbacks taken by any request.
    pub(super) fallback_events: Vec<FaFallbackEventTrace>,
}

/// Everything resolution needs about the file and the run.
pub(super) struct FaDispatchInputs<'a, 'document> {
    /// Resource-planned groups and their matching immutable worker inputs.
    pub(super) population: PreparedFaPopulation<'a>,
    /// Progress sink.
    pub(super) progress: Option<&'document ProgressSender>,
    /// Which path is resolving, for errors and logs.
    pub(super) context: &'static str,
}

/// Source geometry cannot be paired with another population's timing arrays.
pub(super) struct ResolvedFaPopulation<'a> {
    resolved: ResolvedGroups,
    retry: super::supplied_retry::FaRetryInputs<'a>,
}

pub(super) struct InjectedFaPopulation<'a> {
    pub(super) applied: crate::chat_ops::fa::FaApplied,
    pub(super) evidence: Vec<FaGroupEvidence>,
    pub(super) fallback_events: Vec<FaFallbackEventTrace>,
    pub(super) retry: super::supplied_retry::FaRetryInputs<'a>,
}

impl<'a> ResolvedFaPopulation<'a> {
    pub(super) fn inject(
        self,
        chat: &mut crate::chat_ops::ChatFile,
        projection: crate::chat_ops::fa::FaProjection,
        write_wor: bool,
    ) -> Result<InjectedFaPopulation<'a>, ServerError> {
        let ResolvedGroups {
            groups,
            fallback_events,
        } = self.resolved;
        let (applied, evidence) =
            crate::chat_ops::fa::apply_resolved_fa_groups(chat, groups, projection, write_wor)
                .map_err(super::kept_bullets_failed)?;
        Ok(InjectedFaPopulation {
            applied,
            evidence,
            fallback_events,
            retry: self.retry,
        })
    }
}

/// Resolve every group's timings: `%wor` reuse for whole groups, then cache
/// and worker inference per request, then assembly. Shared by the full and
/// incremental FA paths.
pub(super) async fn resolve_group_timings<'a>(
    inputs: FaDispatchInputs<'a, '_>,
) -> Result<ResolvedFaPopulation<'a>, ServerError> {
    let FaDispatchInputs {
        population,
        progress,
        context,
    } = inputs;
    let PreparedFaPopulation {
        context: preparation,
        groups,
        work,
        cached: mut candidate_cache,
    } = population;
    let FaPreparationContext {
        audio,
        worker_lang,
        services,
        params: fa_params,
    } = preparation;
    let plan = DispatchPlan::prepared(
        &groups,
        RequestKeying::new(
            audio.identity(),
            fa_params.whisper_text,
            fa_params.engine,
            worker_lang,
        ),
    );
    // The final plan already carries transcript coverage for its exact shape.
    let OpenedLedger {
        ledger,
        replies,
        progress: reply_progress,
        reused_units,
    } = UnitLedger::open(&plan);
    let BoundFaWork { requests, retry } = work.bind(&replies);
    let total_units = reply_progress.total();
    if let Some(tx) = progress {
        let _ = tx.send(ProgressUpdate::new(
            FileStage::CheckingCache,
            Some(0),
            Some(total_units as i64),
        ));
    }

    // Cache delivery consumes its own matched and geometry-admitted hits.
    let misses = candidate_cache.deliver(replies, preparation).await?;
    let mut fallback_events = Vec::new();

    {
        let sink = RetainUnitResults::new(reply_progress, services, &mut fallback_events, progress);
        let resolved_without_inference = sink.completed();
        info!(
            context,
            groups = groups.len(),
            requests = sink.total(),
            reused = reused_units,
            cache_hits = resolved_without_inference - reused_units,
            misses = misses.len(),
            "FA partition (reused from %wor / cache hits / misses)"
        );
        sink.report();

        // Inference consumes the same missed units and retained inputs. The
        // sink alone records each result and releases the next dispatch.
        if let FaInferencePlan::Authorized(authorization) =
            plan_fa_inference(fa_params.cache_policy, misses)?
        {
            FaWorkerTransport::production(services)
                .infer_units(
                    FaWorkerBatch {
                        authorization,
                        worker_lang: worker_lang.into(),
                        engine: fa_params.engine,
                    },
                    requests,
                    sink,
                )
                .await?
                .into_sink();
        }
    }

    if let Some(tx) = progress {
        let _ = tx.send(ProgressUpdate::new(
            FileStage::ApplyingResults,
            Some(total_units as i64),
            Some(total_units as i64),
        ));
    }

    let resolved = ResolvedGroups {
        groups: ledger.assemble(context)?,
        fallback_events,
    };
    drop(plan);
    Ok(ResolvedFaPopulation {
        resolved,
        retry: super::supplied_retry::FaRetryInputs {
            preparation,
            retry,
            cached: candidate_cache,
        },
    })
}

#[cfg(test)]
pub mod test_support {
    use super::*;
    use crate::chat_ops::fa::coordinates::{FileMs, Ms, Recording};
    use crate::chat_ops::fa::{AnchorIndex, AnchoredSplit, UtteranceAnchors, WordAnchor};
    use crate::chat_ops::{UtteranceIdx, WordIdx};

    /// A plan over `groups` with fixed run parameters, for unit tests of the
    /// transport and assembly.
    pub fn plan_for(groups: &[FaGroup]) -> DispatchPlan<'_> {
        plan_for_recording(
            groups,
            &crate::chat_ops::fa::RecordingIdentity::stable_for_tests(),
        )
    }

    /// [`plan_for`], keyed by the recording `identity` names.
    pub fn plan_for_recording<'g>(
        groups: &'g [FaGroup],
        identity: &crate::chat_ops::fa::RecordingIdentity,
    ) -> DispatchPlan<'g> {
        DispatchPlan::build(
            groups,
            RequestKeying::new(
                identity,
                crate::chat_ops::fa::WhisperTextMode::CharSpaced,
                crate::types::engines::FaEngineName::Wave2Vec,
                &crate::api::LanguageCode3::eng(),
            ),
        )
    }

    /// An anchored group of five words over 0..40 s, cut after word 1 and
    /// word 3 into three pieces.
    pub fn anchored_group() -> FaGroup {
        let words: Vec<FaWord> = (0..5)
            .map(|i| FaWord {
                utterance_index: UtteranceIdx::new(1),
                utterance_word_index: WordIdx::new(i),
                text: format!("w{i}"),
            })
            .collect();
        let recording = Recording::of_duration(Ms(100_000)).expect("non-empty");
        let window =
            FaWindow::within(&recording, FileMs::new(0), FileMs::new(40_000)).expect("inside");
        let anchors = AnchorIndex::fixture([(
            UtteranceIdx::new(1),
            UtteranceAnchors::fixture(
                5,
                vec![
                    WordAnchor::fixture(1, 10_000, 13_000),
                    WordAnchor::fixture(3, 24_000, 26_000),
                ],
            ),
        )]);
        let split = AnchoredSplit::plan_for_test(
            window,
            Ms(15_000),
            words,
            anchors.lookup(UtteranceIdx::new(1)),
        );
        FaGroup::anchored_test_fixture(split)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{anchored_group, plan_for};
    use super::*;
    use crate::chat_ops::fa::TimeSpan;
    use crate::chat_ops::{UtteranceIdx, WordIdx};

    fn word(utterance: usize, index: usize, text: &str) -> FaWord {
        FaWord {
            utterance_index: UtteranceIdx::new(utterance),
            utterance_word_index: WordIdx::new(index),
            text: text.to_owned(),
        }
    }

    fn timing(start: u64, end: u64) -> Option<WordTiming> {
        WordTiming::fixture(start, end)
    }

    /// Fixture values enter through live answer admission. Cache tests use
    /// stored evidence through the cache resolver instead of forging a hit.
    fn deliver(
        ticket: ReplyTicket<'_>,
        timings: Vec<Option<WordTiming>>,
        source: FaEvidenceSourceTrace,
    ) {
        ticket
            .observed(timings, source)
            .expect("receiving ledger remains owned");
    }

    fn bound_timing(unit: &DispatchUnit<'_>, start: u64, end: u64) -> Option<WordTiming> {
        timing(start, end).map(|timing| {
            timing
                .bind_request(unit.window())
                .expect("fixture fits request")
        })
    }

    fn split_parts(
        resolved: Vec<ResolvedGroup>,
    ) -> (Vec<Vec<Option<WordTiming>>>, Vec<FaGroupEvidence>) {
        resolved
            .into_iter()
            .map(ResolvedGroup::into_projection)
            .unzip()
    }

    #[test]
    fn source_window_trace_does_not_invent_provenance_for_older_groups() {
        let legacy = serde_json::json!({
            "audio_start_ms": 0,
            "audio_end_ms": 1000,
            "utterance_indices": [0],
            "words": ["hello"],
            "word_ids": ["u0:w0"],
            "span": {
                "kind": "single",
                "source": "inference",
                "cache_key": "key"
            }
        });
        let trace: crate::types::traces::FaGroupTrace = serde_json::from_value(legacy).unwrap();
        assert!(trace.source_windows.is_none());
    }

    /// Guards: Out-of-order cache and inference replies retain word order and per-piece source in the assembled group.
    /// Kind: contract
    /// Not a type: Each ticket owns a destination. Interleaved completion still has to assemble the right relative positions and evidence tags.
    /// State: One single group and one anchored group receive distinct synthetic timing replies through their actual reply channels.
    /// Concurrency: Replies complete in a deliberate non-plan order in one owned ledger, with no worker or cache service.
    #[test]
    fn assemble_reassembles_unit_timings_in_word_order() {
        let groups = vec![
            FaGroup::test_fixture(
                TimeSpan::new(0, 900),
                vec![word(0, 0, "hello"), word(0, 1, "world")],
                vec![UtteranceIdx::new(0)],
            ),
            anchored_group(),
        ];
        let plan = plan_for(&groups);
        let units: Vec<&DispatchUnit<'_>> = plan.units().collect();
        // Resolve out of order, as cache hits and inference interleave.
        let OpenedLedger {
            ledger,
            replies,
            progress,
            ..
        } = UnitLedger::open(&plan);
        assert_eq!((progress.completed(), progress.total()), (0, 4));
        let mut tickets: std::collections::HashMap<_, _> = replies
            .into_iter()
            .map(|reply| (reply.unit().ordinal().index(), reply))
            .collect();
        let replies = [
            (
                3,
                vec![timing(30_000, 31_000)],
                FaEvidenceSourceTrace::Inference,
            ),
            (
                1,
                vec![timing(1_000, 2_000), timing(11_000, 13_000)],
                FaEvidenceSourceTrace::Cache,
            ),
            (
                0,
                vec![timing(100, 400), timing(500, 800)],
                FaEvidenceSourceTrace::Inference,
            ),
            (
                2,
                vec![timing(14_000, 15_000), None],
                FaEvidenceSourceTrace::RawEvidenceReplay,
            ),
        ];
        for (index, timings, source) in replies {
            deliver(
                tickets
                    .remove(&index)
                    .expect("one completion right per request"),
                timings,
                source,
            );
        }

        assert_eq!((progress.completed(), progress.total()), (4, 4));
        let (timings, evidence) = split_parts(
            ledger
                .assemble("test")
                .expect("every unit resolved for its own words"),
        );
        assert_eq!(
            timings,
            vec![
                vec![
                    bound_timing(units[0], 100, 400),
                    bound_timing(units[0], 500, 800)
                ],
                vec![
                    bound_timing(units[1], 1_000, 2_000),
                    bound_timing(units[1], 11_000, 13_000),
                    bound_timing(units[2], 14_000, 15_000),
                    None,
                    bound_timing(units[3], 30_000, 31_000),
                ],
            ]
        );
        match &evidence[1].group.span {
            FaGroupSpanTrace::Anchored {
                pieces,
                unrequested,
            } => {
                assert!(unrequested.is_empty());
                let summary: Vec<_> = pieces
                    .iter()
                    .map(|p| (p.start_ms, p.end_ms, p.first_word, p.last_word))
                    .collect();
                assert_eq!(
                    summary,
                    vec![
                        (0, 13_000, 0, 1),
                        (13_000, 26_000, 2, 3),
                        (26_000, 40_000, 4, 4),
                    ]
                );
                assert!(matches!(pieces[0].source, FaEvidenceSourceTrace::Cache));
                assert!(matches!(pieces[2].source, FaEvidenceSourceTrace::Inference));
            }
            other => panic!("an anchored group records its pieces, got {other:?}"),
        }
        assert!(matches!(
            evidence[0].group.span,
            FaGroupSpanTrace::Single {
                source: FaEvidenceSourceTrace::Inference,
                ..
            }
        ));
    }

    /// Guards: An abandoned reply for one anchored piece refuses assembly even when the other pieces delivered.
    /// Kind: contract
    /// Not a type: An owned ticket can be dropped when external work fails. The receiving ledger must distinguish that event from an explicitly untimed answer.
    /// State: The test drops one real one-shot sender and delivers the neighbouring replies through the ledger.
    /// Concurrency: Delivery and abandonment are serial operations on independent channels from one plan.
    #[test]
    fn assemble_refuses_a_group_with_an_unresolved_piece() {
        let groups = vec![anchored_group()];
        let plan = plan_for(&groups);
        let OpenedLedger {
            ledger, replies, ..
        } = UnitLedger::open(&plan);
        for reply in replies {
            if reply.unit().ordinal().index() == 1 {
                drop(reply); // An actual abandoned response, not a foreign or duplicate write.
            } else {
                let timings = vec![None; reply.unit().words().len()];
                deliver(reply, timings, FaEvidenceSourceTrace::Unaligned);
            }
        }
        let error = ledger
            .assemble("test")
            .expect_err("piece 1 was never resolved");
        assert!(
            error
                .to_string()
                .contains("completed without timings for request(s): [1]")
        );
    }

    /// Binding is the one boundary every answer crosses (worker JSON,
    /// replayed raw evidence, the derived cache), so its refusals are
    /// asserted here; nothing downstream can receive an unbound answer.
    #[test]
    fn binding_admits_only_an_answer_for_exactly_its_request() {
        let groups = vec![anchored_group()];
        let plan = plan_for(&groups);
        let unit = plan.units().next().unwrap();
        let (start, end) = (unit.window().audio_start().get(), unit.window().end().get());
        let words = unit.words().len();
        let bind = |timings| resolution::bind_timings(unit.input(), timings);

        let mut inside = vec![None; words];
        inside[0] = timing(start, end);
        bind(inside).expect("an answer for its request");

        assert_eq!(
            bind(vec![None; words - 1]).unwrap_err(),
            resolution::ReplyRefusal::WordCount {
                answered: words - 1,
                expected: words
            }
        );
        let mut outside = vec![None; words];
        outside[0] = timing(end - 10, end + 10);
        assert_eq!(
            bind(outside).unwrap_err(),
            resolution::ReplyRefusal::OutsideWindow {
                start_ms: end - 10,
                end_ms: end + 10,
                window_start_ms: start,
                window_end_ms: end,
            }
        );
    }

    /// Guards: An unavailable range keeps its original slot, and admitted transcript timing can still cover that slot without a request.
    /// Kind: transcript
    /// Not a type: The adaptive plan and transcript correspondence provide different evidence. The ledger must emit the correct interval or absence and trace source for the same range.
    /// State: One anchored group is resolved with authored cache replies and then with a legitimately refreshed CHAT tier.
    /// Concurrency: These ledgers are local and sequential. The transcript, tickets and evidence belong to this fixture.
    #[test]
    fn unavailable_parts_have_no_request_slots_and_keep_their_original_offsets() {
        use crate::chat_ops::fa::coordinates::{FileMs, Ms, Recording};
        use crate::chat_ops::fa::{AnchorIndex, AnchoredSplit, UtteranceAnchors, WordAnchor};
        let recording = Recording::of_duration(Ms(40_000)).expect("recording");
        let anchors = AnchorIndex::fixture([(
            UtteranceIdx::new(0),
            UtteranceAnchors::fixture(
                5,
                vec![
                    WordAnchor::fixture(1, 3_000, 4_000),
                    WordAnchor::fixture(2, 29_000, 30_000),
                ],
            ),
        )]);
        let split = AnchoredSplit::plan_for_test(
            FaWindow::within(&recording, FileMs::new(0), FileMs::new(40_000)).expect("window"),
            Ms(15_000),
            ["one", "two", "three", "four", "five"]
                .into_iter()
                .enumerate()
                .map(|(i, text)| word(0, i, text))
                .collect(),
            anchors.lookup(UtteranceIdx::new(0)),
        );
        let groups = vec![FaGroup::anchored_test_fixture(split)];
        let plan = plan_for(&groups);
        let units: Vec<_> = plan.units().collect();
        assert_eq!(units.len(), 2, "no request for original word 2");
        let OpenedLedger {
            ledger,
            mut replies,
            ..
        } = UnitLedger::open(&plan);
        deliver(
            replies.pop().unwrap(),
            vec![timing(31_000, 32_000), timing(33_000, 34_000)],
            FaEvidenceSourceTrace::Cache,
        );
        deliver(
            replies.pop().unwrap(),
            vec![timing(100, 200), timing(300, 400)],
            FaEvidenceSourceTrace::Cache,
        );
        let (timings, evidence) =
            split_parts(ledger.assemble("partial").expect("all requests answered"));
        assert_eq!(
            timings[0],
            vec![
                bound_timing(units[0], 100, 200),
                bound_timing(units[0], 300, 400),
                None,
                bound_timing(units[1], 31_000, 32_000),
                bound_timing(units[1], 33_000, 34_000)
            ]
        );
        let FaGroupSpanTrace::Anchored { unrequested, .. } = &evidence[0].group.span else {
            panic!("anchored")
        };
        insta::assert_json_snapshot!(unrequested, @r#"
        [
          {
            "first_word": 2,
            "last_word": 2,
            "window": {
              "cause": "anchor_gap",
              "start_ms": 4000,
              "end_ms": 30000,
              "budget_ms": 15000,
              "gap_start_ms": 4000,
              "gap_end_ms": 30000
            },
            "source": "unaligned"
          }
        ]
        "#);
        // Reuse remains whole-group evidence, including timing on the range
        // that this run could not freshly request. No request slot is opened.
        let mut chat = talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(crate::chat_parser().parse_chat_file("@UTF8\n@Begin\n@Languages:\teng\n@Participants:\tPAR Participant\n@ID:\teng|test|PAR|||||Participant|||\n\
             *PAR:\tone two three four five . \u{15}0_40000\u{15}\n\
             %wor:\tone \u{15}100_200\u{15} two \u{15}300_400\u{15} three \u{15}14000_15000\u{15} four \u{15}31000_32000\u{15} five \u{15}33000_34000\u{15} .\n@End\n"),).into_document();
        let refreshed = crate::chat_ops::fa::refresh_submitted_wor(&mut chat);
        let preserved = super::super::reuse::PreservedWorTimings::from_refreshed(refreshed);
        let groups: Vec<_> = crate::chat_ops::fa::resource_partition::planning_queue(groups)
            .map(|input| preserved.classify_source(input).into_cache_only())
            .collect();
        let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
        let plan = DispatchPlan::prepared(
            &groups,
            RequestKeying::new(
                &identity,
                crate::chat_ops::fa::WhisperTextMode::SpaceJoined,
                crate::types::engines::FaEngineName::Wave2Vec,
                &crate::api::LanguageCode3::eng(),
            ),
        );
        let OpenedLedger {
            ledger: reused,
            replies,
            ..
        } = UnitLedger::open(&plan);
        assert!(replies.is_empty());
        let (timings, evidence) = split_parts(reused.assemble("reuse").expect("retained evidence"));
        let intervals: Vec<_> = timings[0]
            .iter()
            .map(|slot| slot.as_ref().map(|word| (word.start_ms, word.end_ms)))
            .collect();
        assert_eq!(
            intervals,
            [
                Some((100, 200)),
                Some((300, 400)),
                Some((14_000, 15_000)),
                Some((31_000, 32_000)),
                Some((33_000, 34_000))
            ]
        );
        let FaGroupSpanTrace::Anchored { unrequested, .. } = &evidence[0].group.span else {
            panic!("anchored")
        };
        assert_eq!(
            unrequested[0].source,
            crate::types::traces::UnrequestedRangeSource::WorReuse
        );
    }

    #[test]
    fn old_complete_anchored_trace_remains_readable_without_unrequested_ranges() {
        let old = serde_json::json!({"kind":"anchored","pieces":[]});
        let trace: FaGroupSpanTrace =
            serde_json::from_value(old.clone()).expect("schema 6 anchored span");
        assert_eq!(serde_json::to_value(trace).expect("roundtrip"), old);
    }
}
