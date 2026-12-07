//! Source-bound word assignment observations and explicit best-effort admission.

use std::num::NonZeroU64;

use batchalign_transform::asr_postprocess::{PreparedMonologueChunk, SpeakerIndex, WordKind};
use serde::Serialize;

use super::{DiarizationSpeakerIndex, SpeakerProjectionStats, SpeakerSegment};

pub use batchalign_transform::asr_postprocess::PreparedTokenAddress as SourceWordAddress;

/// The coordinate space matters: ASR index zero is not diarization index zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "space", content = "index", rename_all = "snake_case")]
pub enum SpeakerCoordinate {
    /// The original ASR producer's index; no dedicated assignment is claimed.
    Asr(usize),
    /// Lexically ordered model label in the closed dedicated evidence space.
    Diarization(usize),
}

/// The producer's namespace for the index carried into CHAT assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProjectionSpace {
    Asr,
    Diarization,
}

impl ProjectionSpace {
    const fn coordinate(self, index: usize) -> SpeakerCoordinate {
        match self {
            Self::Asr => SpeakerCoordinate::Asr(index),
            Self::Diarization => SpeakerCoordinate::Diarization(index),
        }
    }
}

/// Zero-based position in the exact ordered diarization input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct SourceSegmentOrdinal(pub(super) usize);

/// A positive intersection measured once against an original segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(super) struct SegmentOverlap {
    segment: SourceSegmentOrdinal,
    start_ms: u64,
    overlap_ms: NonZeroU64,
}

impl SegmentOverlap {
    pub(super) fn observe(
        segment: SourceSegmentOrdinal,
        start_ms: u64,
        end_ms: u64,
    ) -> Option<Self> {
        NonZeroU64::new(end_ms.saturating_sub(start_ms)).map(|overlap_ms| Self {
            segment,
            start_ms,
            overlap_ms,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct LabelOverlap {
    #[serde(rename = "diarization_index")]
    speaker: DiarizationSpeakerIndex,
    total_overlap_ms: u64,
    segments: Vec<SegmentOverlap>,
}

impl LabelOverlap {
    pub(super) fn first(speaker: DiarizationSpeakerIndex, segment: SegmentOverlap) -> Self {
        Self {
            speaker,
            total_overlap_ms: segment.overlap_ms.get(),
            segments: vec![segment],
        }
    }

    pub(super) const fn speaker(&self) -> DiarizationSpeakerIndex {
        self.speaker
    }

    pub(super) fn add(&mut self, segment: SegmentOverlap) {
        self.total_overlap_ms += segment.overlap_ms.get();
        self.segments.push(segment);
    }
}

/// Positive segment intersections with the aggregate used for selection.
/// Only an observed positive intersection can start a label or the population.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlapEvidence {
    labels: Box<[LabelOverlap]>,
    tied_winners: usize,
    winning_overlap_ms: u64,
}

impl OverlapEvidence {
    /// Consume the measured evidence and select the greatest accumulated overlap.
    /// Earlier labels win ties after ordering by anonymous diarization index.
    pub(super) fn select(
        first: LabelOverlap,
        others: impl Iterator<Item = LabelOverlap>,
    ) -> (DiarizationSpeakerIndex, Self) {
        let mut winner = first.speaker;
        let mut winning_overlap_ms = first.total_overlap_ms;
        let mut tied_winners = 1;
        let mut labels = vec![first];
        for label in others {
            match label.total_overlap_ms.cmp(&winning_overlap_ms) {
                std::cmp::Ordering::Greater => {
                    winner = label.speaker;
                    winning_overlap_ms = label.total_overlap_ms;
                    tied_winners = 1;
                }
                std::cmp::Ordering::Equal => {
                    winner = winner.min(label.speaker);
                    tied_winners += 1;
                }
                std::cmp::Ordering::Less => {}
            }
            labels.push(label);
        }
        labels.sort_unstable_by_key(|label| label.speaker);
        (
            winner,
            Self {
                labels: labels.into_boxed_slice(),
                tied_winners,
                winning_overlap_ms,
            },
        )
    }

    fn contested(&self) -> bool {
        self.labels.len() > 1
    }
}

impl Serialize for OverlapEvidence {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            speakers: usize,
            tied_winners: usize,
            winning_overlap_ms: u64,
            labels: &'a [LabelOverlap],
        }
        View {
            speakers: self.labels.len(),
            tied_winners: self.tied_winners,
            winning_overlap_ms: self.winning_overlap_ms,
            labels: &self.labels,
        }
        .serialize(serializer)
    }
}

/// Observed timing support, distinct from the policy that selected a label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TimingSupport<'a> {
    /// No dedicated intervals were supplied to the projection producer.
    NotObserved,
    /// Neither timing endpoint was available for this token slot.
    Untimed,
    /// Timing was partial, negative or not strictly increasing.
    InvalidInterval,
    /// No positive overlap; a nearest segment supplied a best-effort label.
    Gap {
        /// Zero-based position in the exact ordered segment input.
        segment: SourceSegmentOrdinal,
        /// Gap between the token interval and selected segment in milliseconds.
        distance_ms: u64,
    },
    /// Positive accumulated overlap was observed in dedicated label space.
    Overlap(&'a OverlapEvidence),
}

/// The producer's actual selection or fallback, not an acoustic accuracy claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AssignmentBasis {
    /// Greatest accumulated overlap, with lexical-label tie-breaking.
    DirectOverlap,
    /// Closest segment interval, with original segment-order tie-breaking.
    NearestSegment,
    /// Attach to a previously resolved token slot in this prepared chunk.
    PreviousWord {
        /// The source address from which the label was inherited.
        witness: SourceWordAddress,
    },
    /// Attach to a following resolved token slot when no prior label exists.
    FollowingWord {
        /// The source address from which the label was inherited.
        witness: SourceWordAddress,
    },
    /// A wholly unresolved chunk takes the first lexical dedicated label.
    FirstLabelDefault,
    /// Empty dedicated evidence preserves the original ASR speaker index.
    RetainedAsr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnusableTiming {
    Untimed,
    InvalidInterval,
}

impl UnusableTiming {
    const fn support(self) -> TimingSupport<'static> {
        match self {
            Self::Untimed => TimingSupport::Untimed,
            Self::InvalidInterval => TimingSupport::InvalidInterval,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TimedAssignment {
    Overlap {
        speaker: DiarizationSpeakerIndex,
        overlap: OverlapEvidence,
    },
    Nearest(NearestSegment),
}

/// The label, ordinal and distance come from the same measured segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct NearestSegment {
    pub(super) speaker: DiarizationSpeakerIndex,
    pub(super) ordinal: SourceSegmentOrdinal,
    pub(super) distance_ms: u64,
}

impl TimedAssignment {
    const fn speaker(&self) -> DiarizationSpeakerIndex {
        match self {
            Self::Overlap { speaker, .. } => *speaker,
            Self::Nearest(segment) => segment.speaker,
        }
    }

    pub(super) const fn witness(&self, source: SourceWordAddress) -> TimedWitness {
        TimedWitness {
            source,
            speaker: self.speaker(),
        }
    }
}

/// Only a timed assignment can issue a witness. Inheriting a coordinate
/// preserves its timed source and cannot issue another witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TimedWitness {
    source: SourceWordAddress,
    speaker: DiarizationSpeakerIndex,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum DedicatedAssignment {
    Timed(TimedAssignment),
    Previous {
        timing: UnusableTiming,
        witness: TimedWitness,
    },
    Following {
        timing: UnusableTiming,
        witness: TimedWitness,
    },
    Default(UnusableTiming),
}

impl DedicatedAssignment {
    pub(super) const fn speaker(&self) -> DiarizationSpeakerIndex {
        match self {
            Self::Timed(selection) => selection.speaker(),
            Self::Previous { witness, .. } | Self::Following { witness, .. } => witness.speaker,
            Self::Default(_) => DiarizationSpeakerIndex::FIRST,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WordAssignment {
    RetainedAsr(SpeakerIndex),
    Dedicated(DedicatedAssignment),
}

/// One prepared token with the producer decision that determines its
/// coordinate, timing support and assignment basis as a unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordAssignmentEvidence {
    source: SourceWordAddress,
    assignment: WordAssignment,
}

impl WordAssignmentEvidence {
    pub(super) const fn retained_asr(source: SourceWordAddress, speaker: SpeakerIndex) -> Self {
        Self {
            source,
            assignment: WordAssignment::RetainedAsr(speaker),
        }
    }

    pub(super) const fn dedicated(
        source: SourceWordAddress,
        assignment: DedicatedAssignment,
    ) -> Self {
        Self {
            source,
            assignment: WordAssignment::Dedicated(assignment),
        }
    }

    /// Locate this token slot in the exact prepared input.
    #[must_use]
    pub const fn source(&self) -> SourceWordAddress {
        self.source
    }

    /// Read the selected index together with its coordinate space.
    #[must_use]
    pub const fn coordinate(&self) -> SpeakerCoordinate {
        match &self.assignment {
            WordAssignment::RetainedAsr(speaker) => SpeakerCoordinate::Asr(speaker.as_usize()),
            WordAssignment::Dedicated(assignment) => {
                SpeakerCoordinate::Diarization(assignment.speaker().as_usize())
            }
        }
    }

    /// Read the timing evidence derived from the admitted selection.
    #[must_use]
    pub const fn timing(&self) -> TimingSupport<'_> {
        match &self.assignment {
            WordAssignment::RetainedAsr(_) => TimingSupport::NotObserved,
            WordAssignment::Dedicated(assignment) => match assignment {
                DedicatedAssignment::Timed(TimedAssignment::Overlap { overlap, .. }) => {
                    TimingSupport::Overlap(overlap)
                }
                DedicatedAssignment::Timed(TimedAssignment::Nearest(segment)) => {
                    TimingSupport::Gap {
                        segment: segment.ordinal,
                        distance_ms: segment.distance_ms,
                    }
                }
                DedicatedAssignment::Previous { timing, .. }
                | DedicatedAssignment::Following { timing, .. }
                | DedicatedAssignment::Default(timing) => timing.support(),
            },
        }
    }

    /// Read the producer's assignment basis, derived from the same outcome.
    #[must_use]
    pub const fn basis(&self) -> AssignmentBasis {
        match &self.assignment {
            WordAssignment::RetainedAsr(_) => AssignmentBasis::RetainedAsr,
            WordAssignment::Dedicated(assignment) => match assignment {
                DedicatedAssignment::Timed(TimedAssignment::Overlap { .. }) => {
                    AssignmentBasis::DirectOverlap
                }
                DedicatedAssignment::Timed(TimedAssignment::Nearest(_)) => {
                    AssignmentBasis::NearestSegment
                }
                DedicatedAssignment::Previous { witness, .. } => AssignmentBasis::PreviousWord {
                    witness: witness.source,
                },
                DedicatedAssignment::Following { witness, .. } => AssignmentBasis::FollowingWord {
                    witness: witness.source,
                },
                DedicatedAssignment::Default(_) => AssignmentBasis::FirstLabelDefault,
            },
        }
    }
}

impl Serialize for WordAssignmentEvidence {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            source: SourceWordAddress,
            coordinate: SpeakerCoordinate,
            timing: TimingSupport<'a>,
            basis: AssignmentBasis,
        }
        View {
            source: self.source,
            coordinate: self.coordinate(),
            timing: self.timing(),
            basis: self.basis(),
        }
        .serialize(serializer)
    }
}

/// Observations are constructed by projection, never by its consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeakerProjectionEvidence {
    #[serde(skip)]
    space: ProjectionSpace,
    input_chunks_blake3: String,
    preparation_revision: batchalign_transform::asr_postprocess::AsrPreparationRevision,
    segments_blake3: String,
    assignments: Vec<WordAssignmentEvidence>,
    speaker_boundaries: usize,
    #[serde(skip)]
    totals: ProjectionTotals,
}

/// Disjoint counts of prepared token slots, including untimed punctuation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SpeakerAssignmentSummary {
    /// Total original prepared token slots; not a lexical accuracy denominator.
    pub words: usize,
    /// Slots with positive overlap for exactly one dedicated label.
    pub directly_supported: usize,
    /// Slots with positive overlap for more than one dedicated label.
    pub contested: usize,
    /// Nearest-segment and neighboring-token fallback assignments.
    pub inferred: usize,
    /// Wholly unresolved slots assigned the first lexical dedicated label.
    pub defaulted: usize,
    /// Slots preserving ASR indices because dedicated evidence was empty.
    pub retained_asr: usize,
}

impl SpeakerAssignmentSummary {
    const fn needs_review(self) -> bool {
        self.directly_supported != self.words
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ProjectionTotals {
    summary: SpeakerAssignmentSummary,
    unattested_timed_words: usize,
}

impl ProjectionTotals {
    fn record(&mut self, assignment: &WordAssignment) {
        self.summary.words += 1;
        let WordAssignment::Dedicated(assignment) = assignment else {
            self.summary.retained_asr += 1;
            return;
        };
        let unusable = match assignment {
            DedicatedAssignment::Timed(TimedAssignment::Overlap { overlap, .. }) => {
                if overlap.contested() {
                    self.summary.contested += 1;
                } else {
                    self.summary.directly_supported += 1;
                }
                return;
            }
            DedicatedAssignment::Timed(TimedAssignment::Nearest(_)) => {
                self.summary.inferred += 1;
                self.unattested_timed_words += 1;
                return;
            }
            DedicatedAssignment::Previous { timing, .. }
            | DedicatedAssignment::Following { timing, .. } => {
                self.summary.inferred += 1;
                timing
            }
            DedicatedAssignment::Default(timing) => {
                self.summary.defaulted += 1;
                timing
            }
        };
        if matches!(unusable, UnusableTiming::InvalidInterval) {
            self.unattested_timed_words += 1;
        }
    }
}

/// This policy admits existing choices only WITH retained review evidence.
/// It does not certify acoustic accuracy or a named person's identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerProjectionPolicy {
    /// Preserve existing acoustic choices and retain any required review caveat.
    BestEffortWithReviewEvidenceV1,
}

/// Producer-created observations consumed under an explicit output policy.
/// Serialization uses the carried summary; deserialization cannot forge admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedSpeakerProjectionEvidence {
    policy: SpeakerProjectionPolicy,
    evidence: SpeakerProjectionEvidence,
}

/// A prepared recognition and the fingerprint of its ordered input to
/// speaker projection. Neither can be detached before assignment.
pub(crate) struct PreparedSpeakerInput {
    chunks: Vec<PreparedMonologueChunk>,
    digest: blake3::Hash,
    revision: batchalign_transform::asr_postprocess::AsrPreparationRevision,
}

impl PreparedSpeakerInput {
    pub(crate) fn new(chunks: Vec<PreparedMonologueChunk>) -> Self {
        Self::with_revision(
            chunks,
            batchalign_transform::asr_postprocess::AsrPreparationRevision::CURRENT,
            &batchalign_transform::asr_postprocess::RecognitionReviews::empty(),
        )
    }

    pub(crate) fn with_revision(
        chunks: Vec<PreparedMonologueChunk>,
        revision: batchalign_transform::asr_postprocess::AsrPreparationRevision,
        reviews: &batchalign_transform::asr_postprocess::RecognitionReviews,
    ) -> Self {
        let mut input = blake3::Hasher::new();
        input.update(b"speaker-word-input-v1\0");
        input.update(&(chunks.len() as u64).to_le_bytes());
        for chunk in &chunks {
            input.update(&(chunk.speaker.0 as u64).to_le_bytes());
            input.update(&(chunk.words.len() as u64).to_le_bytes());
            for word in &chunk.words {
                let text = word.text.as_str().as_bytes();
                input.update(&(text.len() as u64).to_le_bytes());
                input.update(text);
                for position in [word.start_ms, word.end_ms] {
                    match position {
                        Some(value) => {
                            input.update(&[1]);
                            input.update(&value.to_le_bytes());
                        }
                        None => {
                            input.update(&[0]);
                        }
                    }
                }
                input.update(&[match word.kind {
                    WordKind::Regular => 0,
                    WordKind::Retrace => 1,
                    WordKind::UnresolvedNumeric => 2,
                }]);
            }
        }
        reviews.extend_fingerprint(&mut input);
        Self {
            chunks,
            digest: input.finalize(),
            revision,
        }
    }

    pub(crate) fn chunks(&self) -> &[PreparedMonologueChunk] {
        &self.chunks
    }

    pub(crate) fn assign_written_ancestry(&mut self) {
        use batchalign_transform::asr_postprocess::{PreparedTokenAddress, PreparedTokenAncestry};
        for (chunk, prepared) in self.chunks.iter_mut().enumerate() {
            for (word, token) in prepared.words.iter_mut().enumerate() {
                token.ancestry =
                    PreparedTokenAncestry::original(PreparedTokenAddress::new(chunk, word));
            }
        }
    }

    pub(crate) fn digest(&self) -> &blake3::Hash {
        &self.digest
    }

    pub(crate) fn revision(&self) -> batchalign_transform::asr_postprocess::AsrPreparationRevision {
        self.revision
    }

    pub(super) fn into_parts(self) -> (Vec<PreparedMonologueChunk>, PreparedSpeakerFingerprint) {
        (
            self.chunks,
            PreparedSpeakerFingerprint {
                digest: self.digest,
                revision: self.revision,
            },
        )
    }
}

pub(super) struct PreparedSpeakerFingerprint {
    digest: blake3::Hash,
    revision: batchalign_transform::asr_postprocess::AsrPreparationRevision,
}

impl SpeakerProjectionEvidence {
    pub(super) fn source_bound(
        input: PreparedSpeakerFingerprint,
        segments: &[SpeakerSegment],
        space: ProjectionSpace,
    ) -> Self {
        let mut acoustic = blake3::Hasher::new();
        acoustic.update(b"speaker-word-segments-v1\0");
        acoustic.update(&(segments.len() as u64).to_le_bytes());
        for segment in segments {
            acoustic.update(&segment.interval.start_millis().to_le_bytes());
            acoustic.update(&segment.interval.end_millis().to_le_bytes());
            acoustic.update(&(segment.speaker.len() as u64).to_le_bytes());
            acoustic.update(segment.speaker.as_bytes());
        }
        Self {
            space,
            input_chunks_blake3: input.digest.to_hex().to_string(),
            preparation_revision: input.revision,
            segments_blake3: acoustic.finalize().to_hex().to_string(),
            assignments: Vec::new(),
            speaker_boundaries: 0,
            totals: ProjectionTotals::default(),
        }
    }

    pub(super) fn record(&mut self, assignment: WordAssignmentEvidence) {
        self.totals.record(&assignment.assignment);
        self.assignments.push(assignment);
    }

    pub(super) const fn record_boundary(&mut self) {
        self.speaker_boundaries += 1;
    }

    /// Read source-ordered observations, one per prepared input token slot.
    #[must_use]
    pub fn assignments(&self) -> &[WordAssignmentEvidence] {
        &self.assignments
    }

    /// Read the counters accumulated while recording the assignments.
    #[must_use]
    pub const fn stats(&self) -> SpeakerProjectionStats {
        SpeakerProjectionStats {
            contested_timed_words: self.totals.summary.contested,
            unattested_timed_words: self.totals.unattested_timed_words,
            speaker_boundaries: self.speaker_boundaries,
        }
    }

    /// Read the disjoint support and fallback counts from the producer.
    #[must_use]
    pub const fn summary(&self) -> SpeakerAssignmentSummary {
        self.totals.summary
    }

    /// Whether any slot lacks positive overlap with exactly one label.
    /// False does not certify model accuracy or named-person identity.
    #[must_use]
    pub fn needs_review(&self) -> bool {
        self.summary().needs_review()
    }

    pub(super) const fn admit(
        self,
        policy: SpeakerProjectionPolicy,
    ) -> AdmittedSpeakerProjectionEvidence {
        AdmittedSpeakerProjectionEvidence {
            policy,
            evidence: self,
        }
    }
}

impl AdmittedSpeakerProjectionEvidence {
    /// Read the exact observations admitted by the selected output policy.
    #[must_use]
    pub const fn observations(&self) -> &SpeakerProjectionEvidence {
        &self.evidence
    }
    /// Restore the original namespace of the index passed into CHAT assembly.
    pub(crate) fn source_coordinate(
        &self,
        index: batchalign_transform::asr_postprocess::SpeakerIndex,
    ) -> SpeakerCoordinate {
        self.evidence.space.coordinate(index.as_usize())
    }

    /// Derive the review requirement from the producer-owned observations.
    #[must_use]
    pub fn needs_review(&self) -> bool {
        self.evidence.needs_review()
    }

    /// The warning is derived from the admitted observations, not caller prose.
    pub(crate) fn review_warning(&self) -> Option<String> {
        let summary = self.evidence.summary();
        if !summary.needs_review() {
            return None;
        }
        Some(format!(
            "WARNING: Speaker projection requires review (best-effort-v1): contested={}, inferred={}, defaulted={}, retained-ASR={}. These assignments are not complete acoustic evidence.",
            summary.contested, summary.inferred, summary.defaulted, summary.retained_asr
        ))
    }
}

impl Serialize for AdmittedSpeakerProjectionEvidence {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct View<'a> {
            schema_version: u32,
            policy: SpeakerProjectionPolicy,
            needs_review: bool,
            summary: SpeakerAssignmentSummary,
            evidence: &'a SpeakerProjectionEvidence,
        }
        let summary = self.evidence.summary();
        View {
            schema_version: 2,
            policy: self.policy,
            needs_review: summary.needs_review(),
            summary,
            evidence: &self.evidence,
        }
        .serialize(serializer)
    }
}
