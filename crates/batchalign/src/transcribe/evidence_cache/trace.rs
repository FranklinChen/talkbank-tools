//! Versioned causal receipts for speaker-evidence projections.

use serde::{Deserialize, Serialize};

use super::{
    CacheKey, SpeakerAudioSourceDigest, SpeakerEvidenceMissReason, SpeakerEvidenceProducer,
    SpeakerEvidenceResolution, SpeakerEvidenceSource, SpeakerSegmentV2,
};

const SPEAKER_TRACE_SCHEMA_VERSION: u32 = 2;

pub(super) const SPEAKER_SEGMENT_DIGEST_REVISION: &str = "speaker-segments-blake3-v1";

/// Stable revision of the local raw-evidence-to-segment projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeakerProjectionRevision {
    #[serde(rename = "speaker-evidence-to-segments-v1")]
    SegmentsV1,
}

/// Causal result of the cache-or-infer decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerEvidenceCacheOutcome {
    ReplayedDerived,
    DerivedFromRaw,
    InferredNotFound,
    InferredForcedRefresh,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(super) struct SpeakerEvidenceTraceSeed {
    pub(super) source_media_blake3: SpeakerAudioSourceDigest,
    pub(super) audio_preparation_revision: &'static str,
    pub(super) backend: super::SpeakerBackendRecord,
    #[serde(flatten)]
    pub(super) speakers: super::SpeakerCountKeyFields,
    pub(super) model_revision: String,
    pub(super) raw_evidence_key: CacheKey,
    pub(super) normalization_revision: String,
    pub(super) derived_evidence_key: CacheKey,
}

/// Content identity of the exact normalized segments used downstream.
///
/// The digest is constructed only from validated evidence, after segment
/// geometry has passed validation. It is independent of JSON formatting and
/// cache location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub(in crate::transcribe) struct SpeakerSegmentsDigest(String);

impl TryFrom<String> for SpeakerSegmentsDigest {
    type Error = blake3::HexError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        let digest = blake3::Hash::from_hex(&value)?;
        Ok(Self(digest.to_hex().to_string()))
    }
}

impl SpeakerSegmentsDigest {
    pub(in crate::transcribe) fn from_segments(segments: &[SpeakerSegmentV2]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(SPEAKER_SEGMENT_DIGEST_REVISION.as_bytes());
        hasher.update(&[0]);
        hasher.update(&(segments.len() as u64).to_le_bytes());
        for segment in segments {
            hasher.update(&segment.interval.start_millis().to_le_bytes());
            hasher.update(&segment.interval.end_millis().to_le_bytes());
            let speaker = segment.speaker.as_bytes();
            hasher.update(&(speaker.len() as u64).to_le_bytes());
            hasher.update(speaker);
        }
        Self(hasher.finalize().to_hex().to_string())
    }
}

/// Versioned causal receipt for one dedicated-speaker projection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeakerEvidenceTrace {
    trace_schema_version: u32,
    cache_key_algorithm: &'static str,
    #[serde(flatten)]
    request: SpeakerEvidenceTraceSeed,
    cache_outcome: SpeakerEvidenceCacheOutcome,
    producer: SpeakerEvidenceProducer,
    projection_revision: SpeakerProjectionRevision,
    segment_digest_revision: &'static str,
    projected_segment_count: usize,
    projected_segments_blake3: SpeakerSegmentsDigest,
}

/// Read the immutable request and turn identities from an earlier trace.
#[derive(Deserialize)]
pub(crate) struct RetainedSpeakerWitness {
    trace_schema_version: u32,
    cache_key_algorithm: String,
    source_media_blake3: String,
    audio_preparation_revision: String,
    backend: super::SpeakerBackendRecord,
    #[serde(flatten)]
    speakers: super::SpeakerCountKeyFields,
    model_revision: String,
    raw_evidence_key: CacheKey,
    normalization_revision: String,
    derived_evidence_key: CacheKey,
    producer: SpeakerEvidenceProducer,
    projection_revision: SpeakerProjectionRevision,
    segment_digest_revision: String,
    projected_segment_count: usize,
    projected_segments_blake3: SpeakerSegmentsDigest,
}

impl RetainedSpeakerWitness {
    pub(super) fn matches_request(&self, request: &SpeakerEvidenceTraceSeed) -> bool {
        self.trace_schema_version == SPEAKER_TRACE_SCHEMA_VERSION
            && self.cache_key_algorithm == "blake3"
            && self.source_media_blake3 == request.source_media_blake3.0
            && self.audio_preparation_revision == request.audio_preparation_revision
            && self.backend == request.backend
            && self.speakers == request.speakers
            && self.model_revision == request.model_revision
            && self.raw_evidence_key == request.raw_evidence_key
            && self.normalization_revision == request.normalization_revision
            && self.derived_evidence_key == request.derived_evidence_key
            && self.projection_revision == SpeakerProjectionRevision::SegmentsV1
            && self.segment_digest_revision == SPEAKER_SEGMENT_DIGEST_REVISION
    }

    pub(super) fn matches_turns(&self, evidence: &super::ValidatedSpeakerEvidence) -> bool {
        self.projected_segment_count == evidence.segments.len()
            && self.projected_segments_blake3 == evidence.segments_digest
    }

    pub(super) fn producer(&self) -> &SpeakerEvidenceProducer {
        &self.producer
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub struct SpeakerEvidenceSemanticProjection<'a> {
    request: &'a SpeakerEvidenceTraceSeed,
    projection_revision: SpeakerProjectionRevision,
    projected_segment_count: usize,
    projected_segments_blake3: &'a SpeakerSegmentsDigest,
}

impl SpeakerEvidenceTrace {
    pub(in crate::transcribe) fn normalized_segments_digest(&self) -> &SpeakerSegmentsDigest {
        &self.projected_segments_blake3
    }

    #[cfg(test)]
    pub(crate) const fn cache_outcome(&self) -> SpeakerEvidenceCacheOutcome {
        self.cache_outcome
    }

    #[cfg(test)]
    pub(crate) const fn semantic_projection(&self) -> SpeakerEvidenceSemanticProjection<'_> {
        SpeakerEvidenceSemanticProjection {
            request: &self.request,
            projection_revision: self.projection_revision,
            projected_segment_count: self.projected_segment_count,
            projected_segments_blake3: &self.projected_segments_blake3,
        }
    }
}

impl SpeakerEvidenceResolution {
    pub(crate) fn trace(
        &self,
        projection_revision: SpeakerProjectionRevision,
    ) -> SpeakerEvidenceTrace {
        let cache_outcome = match self.source {
            SpeakerEvidenceSource::ReplayedDerived => SpeakerEvidenceCacheOutcome::ReplayedDerived,
            SpeakerEvidenceSource::DerivedFromRaw => SpeakerEvidenceCacheOutcome::DerivedFromRaw,
            SpeakerEvidenceSource::Inferred(SpeakerEvidenceMissReason::NotFound) => {
                SpeakerEvidenceCacheOutcome::InferredNotFound
            }
            SpeakerEvidenceSource::Inferred(SpeakerEvidenceMissReason::ForcedRefresh) => {
                SpeakerEvidenceCacheOutcome::InferredForcedRefresh
            }
        };
        SpeakerEvidenceTrace {
            trace_schema_version: SPEAKER_TRACE_SCHEMA_VERSION,
            cache_key_algorithm: "blake3",
            request: self.trace_seed.clone(),
            cache_outcome,
            producer: self.evidence.producer.clone(),
            projection_revision,
            segment_digest_revision: SPEAKER_SEGMENT_DIGEST_REVISION,
            projected_segment_count: self.evidence.segments.len(),
            projected_segments_blake3: self.evidence.segments_digest.clone(),
        }
    }
}
