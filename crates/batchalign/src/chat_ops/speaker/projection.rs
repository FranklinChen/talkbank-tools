//! Preserve acoustic choices while retaining their source-bound justification.

use super::evidence::{
    DedicatedAssignment, LabelOverlap, NearestSegment, ProjectionSpace, SegmentOverlap,
    TimedAssignment, TimedWitness, UnusableTiming,
};
use super::*;
use batchalign_transform::asr_postprocess::AsrWord;

struct IndexedSegment<'a> {
    source: &'a SpeakerSegment,
    ordinal: SourceSegmentOrdinal,
    speaker: DiarizationSpeakerIndex,
}

/// Empty evidence cannot supply a dedicated-label coordinate or a fallback.
struct NonEmptyDiarization<'a> {
    first: IndexedSegment<'a>,
    rest: Vec<IndexedSegment<'a>>,
}

impl<'a> NonEmptyDiarization<'a> {
    fn admit(segments: &'a [SpeakerSegment]) -> Option<Self> {
        let (first, rest) = segments.split_first()?;
        let coordinates = DiarizationLabelCoordinates::from_labels(
            segments.iter().map(|segment| segment.speaker.as_str()),
        );
        let index = |ordinal, source: &'a SpeakerSegment| {
            // Both the coordinates and segments belong to this producer input.
            #[allow(clippy::expect_used)]
            let speaker = coordinates
                .index_for(&source.speaker)
                .expect("source label belongs to the closed diarization coordinates");
            IndexedSegment {
                source,
                ordinal: SourceSegmentOrdinal(ordinal),
                speaker,
            }
        };
        Some(Self {
            first: index(0, first),
            rest: rest
                .iter()
                .enumerate()
                .map(|(offset, segment)| index(offset + 1, segment))
                .collect(),
        })
    }
}

struct AddressedWord {
    source: SourceWordAddress,
    word: AsrWord,
}

enum WordProjection {
    Timed(TimedWord),
    Unresolved(UnresolvedWord),
}

struct TimedWord {
    token: AddressedWord,
    assignment: TimedAssignment,
}

impl TimedWord {
    fn into_selection(self) -> (AddressedWord, DedicatedAssignment, TimedWitness) {
        let witness = self.assignment.witness(self.token.source);
        (
            self.token,
            DedicatedAssignment::Timed(self.assignment),
            witness,
        )
    }
}

struct UnresolvedWord {
    token: AddressedWord,
    timing: UnusableTiming,
}

/// A segment owns its original ordinal before the geometry is measured.
enum SegmentObservation {
    Positive {
        speaker: DiarizationSpeakerIndex,
        hit: SegmentOverlap,
    },
    Separated(NearestSegment),
}

/// The stage measures each segment once. After any positive intersection,
/// separated segments cannot become candidates for this token.
enum TimedCandidates {
    Separated(NearestSegment),
    Positive(OverlapCandidates),
}

struct OverlapCandidates {
    first: LabelOverlap,
    others: BTreeMap<DiarizationSpeakerIndex, LabelOverlap>,
}

impl From<SegmentObservation> for TimedCandidates {
    fn from(first: SegmentObservation) -> Self {
        match first {
            SegmentObservation::Separated(nearest) => Self::Separated(nearest),
            SegmentObservation::Positive { speaker, hit } => Self::Positive(OverlapCandidates {
                first: LabelOverlap::first(speaker, hit),
                others: BTreeMap::new(),
            }),
        }
    }
}

impl TimedCandidates {
    fn admit(self, observation: SegmentObservation) -> Self {
        match (self, observation) {
            (Self::Separated(previous), SegmentObservation::Separated(next)) => {
                // Keep the earlier original ordinal on ties.
                Self::Separated(if next.distance_ms < previous.distance_ms {
                    next
                } else {
                    previous
                })
            }
            (Self::Separated(_), positive @ SegmentObservation::Positive { .. }) => positive.into(),
            (Self::Positive(mut candidates), SegmentObservation::Positive { speaker, hit }) => {
                if speaker == candidates.first.speaker() {
                    candidates.first.add(hit);
                } else {
                    candidates
                        .others
                        .entry(speaker)
                        .and_modify(|overlap| overlap.add(hit))
                        .or_insert_with(|| LabelOverlap::first(speaker, hit));
                }
                Self::Positive(candidates)
            }
            (positive @ Self::Positive(_), SegmentObservation::Separated(_)) => positive,
        }
    }

    fn select(self) -> TimedAssignment {
        match self {
            Self::Positive(candidates) => {
                let (speaker, overlap) =
                    OverlapEvidence::select(candidates.first, candidates.others.into_values());
                TimedAssignment::Overlap { speaker, overlap }
            }
            Self::Separated(nearest) => TimedAssignment::Nearest(nearest),
        }
    }
}

impl IndexedSegment<'_> {
    fn observe(&self, start_ms: u64, end_ms: u64) -> SegmentObservation {
        let segment_start = self.source.interval.start_millis();
        let segment_end = self.source.interval.end_millis();
        let overlap_start = start_ms.max(segment_start);
        let overlap_end = end_ms.min(segment_end);
        if let Some(hit) = SegmentOverlap::observe(self.ordinal, overlap_start, overlap_end) {
            SegmentObservation::Positive {
                speaker: self.speaker,
                hit,
            }
        } else {
            let distance_ms = if end_ms <= segment_start {
                segment_start - end_ms
            } else {
                start_ms.saturating_sub(segment_end)
            };
            SegmentObservation::Separated(NearestSegment {
                speaker: self.speaker,
                ordinal: self.ordinal,
                distance_ms,
            })
        }
    }
}

/// Greatest accumulated overlap; lexical-label ties; nearest-segment gaps.
/// Untimed tokens retain the existing backward/forward attachment policy.
/// Extraction requires explicit best-effort admission, not an accuracy claim.
#[must_use]
pub fn project_speakers_onto_chunks(
    chunks: Vec<PreparedMonologueChunk>,
    segments: &[SpeakerSegment],
) -> SpeakerProjection {
    project_prepared_speakers(super::evidence::PreparedSpeakerInput::new(chunks), segments)
}

pub(crate) fn project_prepared_speakers(
    input: super::evidence::PreparedSpeakerInput,
    segments: &[SpeakerSegment],
) -> SpeakerProjection {
    let (chunks, digest) = input.into_parts();
    let Some(diarization) = NonEmptyDiarization::admit(segments) else {
        let mut evidence =
            SpeakerProjectionEvidence::source_bound(digest, segments, ProjectionSpace::Asr);
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            for word_index in 0..chunk.words.len() {
                evidence.record(WordAssignmentEvidence::retained_asr(
                    SourceWordAddress::new(chunk_index, word_index),
                    chunk.speaker,
                ));
            }
        }
        return SpeakerProjection { chunks, evidence };
    };
    let mut evidence =
        SpeakerProjectionEvidence::source_bound(digest, segments, ProjectionSpace::Diarization);
    let mut projected_chunks = Vec::new();
    for (chunk_index, chunk) in chunks.into_iter().enumerate() {
        let mut observations = chunk
            .words
            .into_iter()
            .enumerate()
            .map(|(word_index, word)| {
                AddressedWord {
                    source: SourceWordAddress::new(chunk_index, word_index),
                    word,
                }
                .observe(&diarization)
            });
        // Buffer only unresolved prefix evidence. The word vector becomes
        // the first output run, so an untimed prefix need not move again.
        let mut prefix = Vec::new();
        let mut current_words = Vec::new();
        let first_timed = observations
            .by_ref()
            .find_map(|observation| match observation {
                WordProjection::Timed(timed) => Some(timed),
                WordProjection::Unresolved(word) => {
                    prefix.push((word.token.source, word.timing));
                    current_words.push(word.token.word);
                    None
                }
            });

        let Some(first) = first_timed else {
            for (source, timing) in prefix {
                evidence.record(WordAssignmentEvidence::dedicated(
                    source,
                    DedicatedAssignment::Default(timing),
                ));
            }
            if !current_words.is_empty() {
                projected_chunks.push(PreparedMonologueChunk {
                    speaker: DiarizationSpeakerIndex::FIRST.flatten(),
                    words: current_words,
                });
            }
            continue;
        };
        let (token, assignment, mut witness) = first.into_selection();
        let mut current_speaker = assignment.speaker();
        for (source, timing) in prefix {
            evidence.record(WordAssignmentEvidence::dedicated(
                source,
                DedicatedAssignment::Following { timing, witness },
            ));
        }

        let mut record = |token: AddressedWord, assignment: DedicatedAssignment| {
            let speaker = assignment.speaker();
            evidence.record(WordAssignmentEvidence::dedicated(token.source, assignment));
            if current_speaker != speaker {
                projected_chunks.push(PreparedMonologueChunk {
                    speaker: current_speaker.flatten(),
                    words: std::mem::take(&mut current_words),
                });
                evidence.record_boundary();
                current_speaker = speaker;
            }
            current_words.push(token.word);
        };
        record(token, assignment);
        // A real timed witness is now available to each later unresolved
        // word, and only another timed word can replace it.
        for observation in observations {
            match observation {
                WordProjection::Timed(timed) => {
                    let (token, assignment, current) = timed.into_selection();
                    witness = current;
                    record(token, assignment);
                }
                WordProjection::Unresolved(word) => record(
                    word.token,
                    DedicatedAssignment::Previous {
                        timing: word.timing,
                        witness,
                    },
                ),
            }
        }
        projected_chunks.push(PreparedMonologueChunk {
            speaker: current_speaker.flatten(),
            words: current_words,
        });
    }
    SpeakerProjection {
        chunks: projected_chunks,
        evidence,
    }
}

impl AddressedWord {
    fn observe(self, diarization: &NonEmptyDiarization<'_>) -> WordProjection {
        let (start, end) = match (self.word.start_ms, self.word.end_ms) {
            (Some(start), Some(end)) if start >= 0 && end > start => (start as u64, end as u64),
            (None, None) => {
                return WordProjection::Unresolved(UnresolvedWord {
                    token: self,
                    timing: UnusableTiming::Untimed,
                });
            }
            _ => {
                return WordProjection::Unresolved(UnresolvedWord {
                    token: self,
                    timing: UnusableTiming::InvalidInterval,
                });
            }
        };
        let first = TimedCandidates::from(diarization.first.observe(start, end));
        let observed = diarization.rest.iter().fold(first, |observed, segment| {
            observed.admit(segment.observe(start, end))
        });
        WordProjection::Timed(TimedWord {
            token: self,
            assignment: observed.select(),
        })
    }
}
