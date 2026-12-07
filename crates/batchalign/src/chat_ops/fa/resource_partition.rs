//! Source-bound partitions admitted against actual request resources.
//!
//! A failed whole request does not imply its prefixes fail or fit. Probe real
//! source-supported prefixes, in descending source order, and retain an explicit
//! unavailable atom when none fits. No duration threshold authorizes a request.

use std::future::Future;

use talkbank_model::{UtteranceIdx, WordIdx};

use super::FaWord;
use super::coordinates::{FaWindow, FileMs};
use super::grouping::{Localization, SourceUtterance};
use super::split::{AnchoredPiece, NonEmptyWords, TrailingContext};
use super::utr::AnchorLookup;
use super::{FaGroup, GroupSpan, GroupUnit};
use crate::types::worker_v2::FaResourceConstraintV2;

mod context;

/// Immutable source words and the complete window proposed for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceRequest {
    utterance: UtteranceIdx,
    words: NonEmptyWords,
    window: FaWindow,
    source_window: FaWindow,
    localization: Localization,
    original_bullet: crate::types::traces::FaOriginalBulletTrace,
}

impl ResourceRequest {
    pub(super) fn source_window_trace(&self) -> crate::types::traces::FaSourceWindowTrace {
        super::grouping::source_window_trace(
            self.utterance,
            self.words.first_word(),
            self.words.last_word(),
            self.source_window,
            self.localization,
            self.original_bullet.clone(),
        )
    }

    pub(crate) fn from_recorded(source: SourceUtterance<'_>) -> Self {
        Self {
            utterance: source.utterance(),
            window: source.window(),
            source_window: source.window(),
            localization: source.localization(),
            original_bullet: source.original_bullet().clone(),
            words: NonEmptyWords::from_recorded(source),
        }
    }

    pub(crate) fn words(&self) -> &[FaWord] {
        self.words.as_slice()
    }
    pub(crate) const fn window(&self) -> FaWindow {
        self.window
    }
    pub(crate) fn from_anchored(split: &super::AnchoredSplit) -> Self {
        Self {
            utterance: *split.utterance(),
            words: split.source_words(),
            window: split.window(),
            source_window: split.window(),
            localization: Localization::NotRecorded,
            original_bullet: crate::types::traces::FaOriginalBulletTrace::NotRecorded,
        }
    }

    /// Source/context selection is the sole edge admitting the coupled word
    /// population and audio window. It never fabricates a missing word.
    fn selection(
        &self,
        first: WordIdx,
        last: WordIdx,
        start: FileMs,
        end: FileMs,
    ) -> Result<Self, InvalidResourceCut> {
        if first < self.words.first_word()
            || last > self.words.last_word()
            || first > last
            || start < self.window.audio_start()
            || end > self.window.end()
        {
            return Err(InvalidResourceCut);
        }
        let window = FaWindow::within(&self.window.recording(), start, end)
            .map_err(|_| InvalidResourceCut)?;
        let words = NonEmptyWords::from_vec(
            self.words
                .as_slice()
                .iter()
                .filter(|word| {
                    first <= word.utterance_word_index && word.utterance_word_index <= last
                })
                .cloned()
                .collect(),
        )
        .ok_or(InvalidResourceCut)?;
        Ok(Self {
            utterance: self.utterance,
            words,
            window,
            source_window: self.source_window,
            localization: self.localization,
            original_bullet: self.original_bullet.clone(),
        })
    }

    fn split(self, cut: SourceCut) -> Result<(Self, Self), InvalidResourceCut> {
        let (before_window, after_window) = self
            .window
            .split_at(cut.at)
            .map_err(|_| InvalidResourceCut)?;
        let (before_words, after_words) = self
            .words
            .split_after(cut.word)
            .map_err(|_| InvalidResourceCut)?;
        Ok((
            Self {
                utterance: self.utterance,
                words: before_words,
                window: before_window,
                source_window: self.source_window,
                localization: self.localization,
                original_bullet: self.original_bullet.clone(),
            },
            Self {
                utterance: self.utterance,
                words: after_words,
                window: after_window,
                source_window: self.source_window,
                localization: self.localization,
                original_bullet: self.original_bullet,
            },
        ))
    }

    async fn prepare<P: ResourceProbe>(
        self,
        probe: &mut P,
    ) -> Result<Admission<P::Prepared>, ResourcePlanError<P::Error>> {
        match probe
            .prepare(GroupUnit::from_resource(&self))
            .await
            .map_err(ResourcePlanError::Probe)?
        {
            ResourceProbeOutcome::Prepared(prepared) => Ok(Admission::Prepared(PreparedPiece {
                source: AnchoredPiece::new(self.words, self.window),
                prepared,
            })),
            ResourceProbeOutcome::Limited(constraint) => Ok(Admission::Limited(LimitedRequest {
                request: self,
                constraint,
            })),
        }
    }
}

/// A context request whose owned answer range was admitted with its window.
/// The aligner sees all request words; injection sees only this owned range.
pub(super) struct ResourceContext {
    request: ResourceRequest,
    owned: std::ops::Range<usize>,
    ownership_window: FaWindow,
}

impl ResourceContext {
    fn admit(
        request: ResourceRequest,
        first: WordIdx,
        last: WordIdx,
        ownership_window: FaWindow,
    ) -> Result<Self, InvalidResourceCut> {
        if request.window.audio_start() > ownership_window.audio_start()
            || request.window.end() < ownership_window.end()
        {
            return Err(InvalidResourceCut);
        }
        let words = request.words();
        let start = words
            .iter()
            .position(|word| word.utterance_word_index == first)
            .ok_or(InvalidResourceCut)?;
        let end = words
            .iter()
            .position(|word| word.utterance_word_index == last)
            .ok_or(InvalidResourceCut)?;
        if start > end {
            return Err(InvalidResourceCut);
        }
        Ok(Self {
            request,
            owned: start..end + 1,
            ownership_window,
        })
    }

    pub(super) fn into_parts(self) -> (NonEmptyWords, std::ops::Range<usize>, FaWindow, FaWindow) {
        (
            self.request.words,
            self.owned,
            self.ownership_window,
            self.request.window,
        )
    }

    async fn prepare<P: ResourceProbe>(
        self,
        probe: &mut P,
    ) -> Result<ResourceProbeOutcome<PreparedPiece<P::Prepared>>, ResourcePlanError<P::Error>> {
        match probe
            .prepare(GroupUnit::from_resource(&self.request))
            .await
            .map_err(ResourcePlanError::Probe)?
        {
            ResourceProbeOutcome::Prepared(prepared) => {
                Ok(ResourceProbeOutcome::Prepared(PreparedPiece {
                    source: AnchoredPiece::from_resource_context(self),
                    prepared,
                }))
            }
            ResourceProbeOutcome::Limited(cause) => Ok(ResourceProbeOutcome::Limited(cause)),
        }
    }
}

/// A model/host refusal is separate from transport or preparation failure.
pub enum ResourceProbeOutcome<P> {
    Prepared(P),
    Limited(FaResourceConstraintV2),
}

/// Implementations retain their actual prepared artifacts in `Prepared`.
pub trait ResourceProbe: Send {
    type Prepared: Send;
    type Error: Send;
    fn prepare(
        &mut self,
        request: GroupUnit<'_>,
    ) -> impl Future<Output = Result<ResourceProbeOutcome<Self::Prepared>, Self::Error>> + Send;
}

/// A source-cut construction defect cannot masquerade as a model refusal.
#[derive(Debug)]
pub struct InvalidResourceCut;

#[derive(Debug)]
pub enum ResourcePlanError<E> {
    Probe(E),
    InvalidCut(InvalidResourceCut),
}

/// A refusal no further cut can avoid: the piece's words stay untimed with
/// the constraint that refused them, whichever it is. A host-memory refusal
/// here is a property of this piece (its words and window need more
/// workspace than the host can ever give), so it is local like the others;
/// whether the host can align anything of the file is [`FilePlan`]'s
/// verdict, and a model that never fits refused the probe before planning.
fn exhausted<P>(limited: LimitedRequest, remaining: Remaining) -> Step<P> {
    Step {
        part: PreparedResourcePart::Unavailable(limited.into()),
        remaining,
    }
}

/// The least demand of this file's pieces against what this host can ever
/// offer, when the host admitted nothing of the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTooSmall {
    pub(crate) engine: crate::api::ReportedEngineName,
    pub(crate) required_mb: u64,
    pub(crate) reserve_mb: u64,
    pub(crate) ceiling_mb: u64,
}

/// What the host admitted of some groups' pieces, decided where the pieces
/// are made ([`prepare_group`]), never by re-reading groups afterwards.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HostAdmission {
    /// At least one request was planned, or a group kept timing it has.
    Admitted,
    /// Nothing was admitted. `least` is the least host-memory refusal among
    /// the pieces, if host memory refused any.
    NothingAdmitted { least: Option<HostTooSmall> },
}

impl HostAdmission {
    /// Nothing seen yet.
    const NOTHING: Self = Self::NothingAdmitted { least: None };

    /// The admission of a resource split just built: admitted if any piece
    /// is a request, otherwise its least host-memory refusal.
    fn of_split(split: &ResourceSplit) -> Self {
        split
            .pieces()
            .fold(Self::NOTHING, |admission, part| match part {
                ResourcePart::Request(_) => Self::Admitted,
                ResourcePart::Unavailable(piece) => admission.merge(Self::NothingAdmitted {
                    least: HostTooSmall::of_constraint(piece.constraint()),
                }),
            })
    }

    /// Both admissions together: admitted if either was, otherwise the
    /// lesser host-memory refusal.
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Admitted, _) | (_, Self::Admitted) => Self::Admitted,
            (Self::NothingAdmitted { least: a }, Self::NothingAdmitted { least: b }) => {
                Self::NothingAdmitted {
                    least: match (a, b) {
                        (Some(a), Some(b)) => {
                            Some(if b.required_mb < a.required_mb { b } else { a })
                        }
                        (one, None) | (None, one) => one,
                    },
                }
            }
        }
    }
}

impl HostTooSmall {
    /// The refusal a host-memory constraint states; `None` for any other.
    fn of_constraint(constraint: &FaResourceConstraintV2) -> Option<Self> {
        match constraint {
            FaResourceConstraintV2::HostMemory {
                engine,
                required_mb,
                reserve_mb,
                ceiling_mb,
            } => Some(Self {
                engine: engine.clone(),
                required_mb: *required_mb,
                reserve_mb: *reserve_mb,
                ceiling_mb: *ceiling_mb,
            }),
            FaResourceConstraintV2::EmptyDecodedAudio { .. }
            | FaResourceConstraintV2::Model { .. } => None,
        }
    }
}

/// The groups one [`prepare_group`] call planned, with what the host
/// admitted of them. Only `prepare_group` makes one, so a file's verdict
/// is built from the producer's own account.
pub struct PlannedGroups {
    groups: Vec<FaGroup>,
    admission: HostAdmission,
}

/// Only a successful probe can retain the original group. A partition has
/// new geometry and its own host-admission verdict.
pub enum GroupPreparation {
    Original(Box<PreparedOriginal>),
    Partition(PlannedGroups),
}

pub struct PreparedOriginal(FaGroup);

/// A partition's output and any additional admission established by finding
/// existing timing. Only a retained transcript can supply that admission.
pub(crate) struct PartitionOutcome<G> {
    group: G,
    admission: HostAdmission,
}

impl<G> PartitionOutcome<G> {
    pub(crate) fn requests(group: G) -> Self {
        Self {
            group,
            admission: HostAdmission::NOTHING,
        }
    }

    pub(crate) fn reused(reuse: crate::fa::ReusedFaGroup) -> Self
    where
        G: From<crate::fa::ReusedFaGroup>,
    {
        Self {
            group: reuse.into(),
            admission: HostAdmission::Admitted,
        }
    }
}

impl PlannedGroups {
    /// A split's group, admitted as its pieces say.
    fn from_split(split: ResourceSplit) -> Self {
        let admission = HostAdmission::of_split(&split);
        Self {
            groups: vec![FaGroup::from_resource_split(split)],
            admission,
        }
    }

    fn extend(&mut self, other: Self) {
        self.groups.extend(other.groups);
        let admission = std::mem::replace(&mut self.admission, HostAdmission::NOTHING);
        self.admission = admission.merge(other.admission);
    }
}

/// One file's groups as planning admits them, and the file's verdict.
///
/// A piece that host memory refuses at its smallest cut leaves only its own
/// words untimed: the file is written with the rest aligned and that spot
/// accounted for, as any other local refusal is. But when the host admitted
/// nothing of the file (no group kept with timing, no request planned) and
/// host memory refused some of it, there is nothing local about it: this
/// engine cannot align this file on this host, and writing an untimed copy
/// reported as diagnosed would present a refusal as an alignment. Then the
/// file fails, with the least demand any of its pieces had.
pub struct FilePlan<G> {
    groups: Vec<G>,
    admission: HostAdmission,
}

impl<G> Default for FilePlan<G> {
    fn default() -> Self {
        Self {
            groups: Vec::new(),
            admission: HostAdmission::NOTHING,
        }
    }
}

impl<G> FilePlan<G> {
    /// A group kept with timing it already has: the host need admit
    /// nothing more for the file to carry alignment.
    pub(crate) fn keep_reuse(&mut self, group: crate::fa::ReusedFaGroup)
    where
        G: From<crate::fa::ReusedFaGroup>,
    {
        self.keep_admitted(group.into());
    }

    fn keep_admitted(&mut self, group: G) {
        self.groups.push(group);
        self.admission = HostAdmission::Admitted;
    }

    /// Map an unchanged group directly. New geometry crosses the caller's
    /// admission boundary for each partition before the file leaves planning.
    pub(crate) fn plan(
        &mut self,
        planned: GroupPreparation,
        unchanged: impl FnOnce(FaGroup) -> G,
        mut partitioned: impl FnMut(FaGroup) -> PartitionOutcome<G>,
    ) {
        match planned {
            GroupPreparation::Original(original) => self.keep_admitted(unchanged(original.0)),
            GroupPreparation::Partition(planned) => {
                let previous = std::mem::replace(&mut self.admission, HostAdmission::NOTHING);
                let mut admission = previous.merge(planned.admission);
                for group in planned.groups {
                    let outcome = partitioned(group);
                    self.groups.push(outcome.group);
                    admission = admission.merge(outcome.admission);
                }
                self.admission = admission;
            }
        }
    }

    /// The file's groups, unless the host admitted none of it and host
    /// memory refused some of it.
    pub(crate) fn finish(self) -> Result<Vec<G>, HostTooSmall> {
        match self.admission {
            HostAdmission::Admitted | HostAdmission::NothingAdmitted { least: None } => {
                Ok(self.groups)
            }
            HostAdmission::NothingAdmitted { least: Some(host) } => Err(host),
        }
    }
}

#[derive(Clone, Copy)]
struct SourceCut {
    word: WordIdx,
    at: FileMs,
}

/// Only this admission edge can turn recovered anchors into cut proposals.
struct SourceCuts {
    cuts: Vec<SourceCut>,
}

impl SourceCuts {
    fn from_source(request: &ResourceRequest, lookup: AnchorLookup<'_>) -> Self {
        let AnchorLookup::Anchored(anchors) = lookup else {
            return Self { cuts: Vec::new() };
        };
        if anchors.alignable_words() != request.words.count() {
            return Self { cuts: Vec::new() };
        }
        let mut cuts: Vec<SourceCut> = Vec::new();
        for anchor in anchors.anchors() {
            if anchor.word() >= request.words.last_word()
                || anchor.end() <= request.window.audio_start()
                || anchor.end() >= request.window.end()
            {
                continue;
            }
            let cut = SourceCut {
                word: anchor.word(),
                at: anchor.end(),
            };
            match cuts.last_mut() {
                Some(previous) if previous.at == cut.at => *previous = cut,
                Some(_) | None => cuts.push(cut),
            }
        }
        Self { cuts }
    }

    fn inside(&self, request: &ResourceRequest) -> Vec<SourceCut> {
        self.cuts
            .iter()
            .copied()
            .filter(|cut| {
                request.words.first_word() <= cut.word
                    && cut.word < request.words.last_word()
                    && request.window.audio_start() < cut.at
                    && cut.at < request.window.end()
            })
            .collect()
    }
}

enum Admission<P> {
    Prepared(PreparedPiece<P>),
    Limited(LimitedRequest),
}
struct LimitedRequest {
    request: ResourceRequest,
    constraint: FaResourceConstraintV2,
}

/// Request words may later borrow context; output ownership remains disjoint.
pub struct PreparedPiece<P> {
    pub(crate) source: AnchoredPiece,
    pub(crate) prepared: P,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceUnavailable {
    words: NonEmptyWords,
    window: FaWindow,
    constraint: FaResourceConstraintV2,
}

impl ResourceUnavailable {
    pub(crate) fn words(&self) -> &[FaWord] {
        self.words.as_slice()
    }
    pub(crate) const fn window(&self) -> FaWindow {
        self.window
    }
    pub(crate) const fn first_word(&self) -> WordIdx {
        self.words.first_word()
    }
    pub(crate) const fn last_word(&self) -> WordIdx {
        self.words.last_word()
    }
    pub(crate) const fn constraint(&self) -> &FaResourceConstraintV2 {
        &self.constraint
    }
}

impl From<LimitedRequest> for ResourceUnavailable {
    fn from(limited: LimitedRequest) -> Self {
        Self {
            words: limited.request.words,
            window: limited.request.window,
            constraint: limited.constraint,
        }
    }
}

pub enum PreparedResourcePart<P> {
    Request(PreparedPiece<P>),
    Unavailable(ResourceUnavailable),
}

/// Final source geometry. Execution authority remains in the retained artifacts
/// and the subsequent lease-owning pool transition, never in this shape alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourcePart {
    Request(AnchoredPiece),
    Unavailable(ResourceUnavailable),
}

impl ResourcePart {
    #[cfg(test)]
    pub fn words(&self) -> &[FaWord] {
        match self {
            Self::Request(piece) => piece.words(),
            Self::Unavailable(piece) => piece.words(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceSplit {
    source: ResourceRequest,
    envelope: FaWindow,
    earlier: Vec<ResourcePart>,
    last: ResourcePart,
}

impl ResourceSplit {
    pub(crate) const fn utterance(&self) -> &UtteranceIdx {
        &self.source.utterance
    }
    pub(crate) const fn window(&self) -> FaWindow {
        self.envelope
    }
    pub(crate) fn words(&self) -> &[FaWord] {
        self.source.words()
    }
    pub(crate) const fn source(&self) -> &ResourceRequest {
        &self.source
    }
    pub(crate) fn pieces(&self) -> ResourceParts<'_> {
        self.earlier.iter().chain(std::iter::once(&self.last))
    }
}

pub type ResourceParts<'a> =
    std::iter::Chain<std::slice::Iter<'a, ResourcePart>, std::iter::Once<&'a ResourcePart>>;

/// Nonempty by construction: the first planning step owns a part before this
/// accumulator exists. No word disappears when a request is unavailable.
pub struct PreparedResourceSplit<P> {
    source: ResourceRequest,
    earlier: Vec<PreparedResourcePart<P>>,
    last: PreparedResourcePart<P>,
}

impl<P> PreparedResourceSplit<P> {
    pub(crate) fn finish(self, mut retain: impl FnMut(&AnchoredPiece, P)) -> ResourceSplit {
        let end = match &self.last {
            PreparedResourcePart::Request(piece) => piece.source.ownership_window().end(),
            PreparedResourcePart::Unavailable(piece) => piece.window().end(),
        };
        let envelope = self
            .source
            .window
            .extend_by(end.since(self.source.window.end()));
        let mut finish = |part| match part {
            PreparedResourcePart::Request(piece) => {
                retain(&piece.source, piece.prepared);
                ResourcePart::Request(piece.source)
            }
            PreparedResourcePart::Unavailable(piece) => ResourcePart::Unavailable(piece),
        };
        ResourceSplit {
            source: self.source,
            envelope,
            earlier: self.earlier.into_iter().map(&mut finish).collect(),
            last: finish(self.last),
        }
    }

    fn push(&mut self, part: PreparedResourcePart<P>) {
        self.earlier.push(std::mem::replace(&mut self.last, part));
    }
}

enum Remaining {
    Done,
    More(ResourceRequest),
}
struct Step<P> {
    part: PreparedResourcePart<P>,
    remaining: Remaining,
}

async fn step<P: ResourceProbe>(
    request: ResourceRequest,
    cuts: &SourceCuts,
    probe: &mut P,
) -> Result<Step<P::Prepared>, ResourcePlanError<P::Error>> {
    let limited = match request.prepare(probe).await? {
        Admission::Prepared(piece) => {
            return Ok(Step {
                part: PreparedResourcePart::Request(piece),
                remaining: Remaining::Done,
            });
        }
        Admission::Limited(limited) => limited,
    };
    match &limited.constraint {
        // No cut can help these: the audio is empty, the input is below the
        // model's minimum, or the model cannot project this request.
        FaResourceConstraintV2::EmptyDecodedAudio { .. }
        | FaResourceConstraintV2::Model {
            cause:
                crate::types::worker_v2::FaPreparationRefusalV2::InsufficientInput { .. }
                | crate::types::worker_v2::FaPreparationRefusalV2::ProjectionUnavailable { .. },
        } => return Ok(exhausted(limited, Remaining::Done)),
        FaResourceConstraintV2::Model {
            cause: crate::types::worker_v2::FaPreparationRefusalV2::ModelConstraint { .. },
        }
        | FaResourceConstraintV2::HostMemory { .. } => {}
    }
    let inside = cuts.inside(&limited.request);
    let Some((last, before)) = inside.split_last() else {
        return Ok(exhausted(limited, Remaining::Done));
    };
    // Probe every proposed prefix with its actual words and window. In
    // particular, failure at one cut does not prove failure at another.
    let (prefix, mut after) = limited
        .request
        .clone()
        .split(*last)
        .map_err(ResourcePlanError::InvalidCut)?;
    let mut refused = match prefix.prepare(probe).await? {
        Admission::Prepared(piece) => {
            return Ok(Step {
                part: PreparedResourcePart::Request(piece),
                remaining: Remaining::More(after),
            });
        }
        Admission::Limited(limited) => limited,
    };
    for cut in before.iter().rev() {
        let (prefix, remainder) = limited
            .request
            .clone()
            .split(*cut)
            .map_err(ResourcePlanError::InvalidCut)?;
        match prefix.prepare(probe).await? {
            Admission::Prepared(piece) => {
                return Ok(Step {
                    part: PreparedResourcePart::Request(piece),
                    remaining: Remaining::More(remainder),
                });
            }
            Admission::Limited(limited) => {
                refused = limited;
                after = remainder;
            }
        }
    }
    Ok(exhausted(refused, Remaining::More(after)))
}

async fn plan_core<P: ResourceProbe>(
    request: ResourceRequest,
    anchors: AnchorLookup<'_>,
    probe: &mut P,
) -> Result<PreparedResourceSplit<P::Prepared>, ResourcePlanError<P::Error>> {
    let cuts = SourceCuts::from_source(&request, anchors);
    let original = request.clone();
    let first = step(request, &cuts, probe).await?;
    let mut split = PreparedResourceSplit {
        source: original.clone(),
        earlier: Vec::new(),
        last: first.part,
    };
    let mut remaining = first.remaining;
    while let Remaining::More(request) = remaining {
        let next = step(request, &cuts, probe).await?;
        split.push(next.part);
        remaining = next.remaining;
    }
    match anchors {
        AnchorLookup::Anchored(anchors) if anchors.alignable_words() == original.words.count() => {
            context::prepare(split, &original, anchors, probe).await
        }
        AnchorLookup::Anchored(_)
        | AnchorLookup::NotRecovered
        | AnchorLookup::NoReliableMatch
        | AnchorLookup::Refused(_) => Ok(split),
    }
}

async fn plan_before<P: ResourceProbe>(
    request: ResourceRequest,
    anchors: AnchorLookup<'_>,
    following: FileMs,
    probe: &mut P,
) -> Result<PreparedResourceSplit<P::Prepared>, ResourcePlanError<P::Error>> {
    let mut split = plan_core(request, anchors, probe).await?;
    if let PreparedResourcePart::Request(last) = &split.last
        && let Some(extended) = prepare_trailing_context(&last.source, following, probe).await?
    {
        split.last = PreparedResourcePart::Request(extended);
    }
    Ok(split)
}

async fn prepare_trailing_context<P: ResourceProbe>(
    source: &AnchoredPiece,
    following: FileMs,
    probe: &mut P,
) -> Result<Option<PreparedPiece<P::Prepared>>, ResourcePlanError<P::Error>> {
    let mut pending = TrailingContext::bind(source, following);
    while let Some(context) = pending {
        let (proposal, offered) = context.offer();
        match probe
            .prepare(GroupUnit::from_piece(&proposal))
            .await
            .map_err(ResourcePlanError::Probe)?
        {
            ResourceProbeOutcome::Prepared(prepared) => {
                return Ok(Some(PreparedPiece {
                    source: proposal,
                    prepared,
                }));
            }
            ResourceProbeOutcome::Limited(constraint) => pending = offered.refine(constraint),
        }
    }
    Ok(None)
}

#[cfg(test)]
pub async fn plan<P: ResourceProbe>(
    request: ResourceRequest,
    anchors: AnchorLookup<'_>,
    probe: &mut P,
) -> Result<PreparedResourceSplit<P::Prepared>, ResourcePlanError<P::Error>> {
    let following = FileMs::new(request.window.recording().duration().get());
    plan_before(request, anchors, following, probe).await
}

/// The queue alone binds each original group to the following source edge.
/// Whole feasible groups retain their geometry; only a constrained partition
/// uses this opportunity to propose separately admitted trailing context.
pub struct GroupPlanningInput {
    group: FaGroup,
    following: FileMs,
}

impl GroupPlanningInput {
    pub(crate) const fn group(&self) -> &FaGroup {
        &self.group
    }
    pub(crate) fn into_group(self) -> FaGroup {
        self.group
    }
}

pub fn planning_queue(groups: Vec<FaGroup>) -> impl Iterator<Item = GroupPlanningInput> {
    let mut groups = groups.into_iter().peekable();
    std::iter::from_fn(move || {
        let group = groups.next()?;
        let recording_end = group.window().recording().duration().get();
        let following = groups.peek().map_or(recording_end, |next| {
            next.window().audio_start().get().min(recording_end)
        });
        Some(GroupPlanningInput {
            group,
            following: FileMs::new(following),
        })
    })
}

/// Production and declared-model controls share the exact geometry producer.
/// Every retained proof stays paired with the view the probe actually saw.
pub async fn prepare_group<P: ResourceProbe>(
    input: GroupPlanningInput,
    anchors: &super::AnchorIndex,
    probe: &mut P,
    mut retain: impl FnMut(GroupUnit<'_>, P::Prepared) + Send,
) -> Result<GroupPreparation, ResourcePlanError<P::Error>> {
    let mut planned = PlannedGroups {
        groups: Vec::new(),
        admission: HostAdmission::NOTHING,
    };
    let GroupPlanningInput { group, following } = input;
    match group.span() {
        GroupSpan::Single(single) => match probe
            .prepare(single.request())
            .await
            .map_err(ResourcePlanError::Probe)?
        {
            ResourceProbeOutcome::Prepared(prepared) => {
                retain(single.request(), prepared);
                return Ok(GroupPreparation::Original(Box::new(PreparedOriginal(
                    group,
                ))));
            }
            ResourceProbeOutcome::Limited(_) => {
                let mut sources = single.source_utterances().peekable();
                while let Some(source) = sources.next() {
                    let utterance = source.utterance();
                    let following = sources
                        .peek()
                        .map_or(following, |next| next.window().audio_start());
                    let prepared = plan_before(
                        ResourceRequest::from_recorded(source),
                        anchors.lookup(utterance),
                        following,
                        probe,
                    )
                    .await?;
                    planned.extend(PlannedGroups::from_split(
                        prepared.finish(|piece, proof| retain(GroupUnit::from_piece(piece), proof)),
                    ));
                }
            }
        },
        GroupSpan::Anchored(split) => {
            // Historical geometry already includes its recorded trailing pad.
            let prepared = plan_before(
                ResourceRequest::from_anchored(split),
                anchors.lookup(*split.utterance()),
                split.window().end(),
                probe,
            )
            .await?;
            planned.extend(PlannedGroups::from_split(
                prepared.finish(|piece, proof| retain(GroupUnit::from_piece(piece), proof)),
            ));
        }
        GroupSpan::Resource(split) => {
            let prepared = plan_before(
                split.source().clone(),
                anchors.lookup(*split.utterance()),
                following,
                probe,
            )
            .await?;
            planned.extend(PlannedGroups::from_split(
                prepared.finish(|piece, proof| retain(GroupUnit::from_piece(piece), proof)),
            ));
        }
    }
    Ok(GroupPreparation::Partition(planned))
}

#[cfg(test)]
pub mod test_support;
#[cfg(test)]
mod tests;
