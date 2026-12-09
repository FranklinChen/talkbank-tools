//! Durable evidence captured at paid inference boundaries.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;

use crate::cache::BuildOwnedNamespace;
use crate::cache::{CacheError, CacheNamespace, InferenceLease, UtteranceCache, tasks};
use crate::chat_ops::CacheKey;
use crate::error::ServerError;
use crate::params::CachePolicy;
use crate::types::worker_v2::{
    PyannoteAiFrameScoresV2, PyannoteAiJobAskV2, PyannoteAiJobOptionsV2,
    PyannoteAiTurnConfidenceV2, SpeakerBackendV2, SpeakerCountV2, SpeakerHostCallV2,
    SpeakerInferenceEvidenceV2, SpeakerProviderJobIdV2, SpeakerSegmentV2,
};
use crate::worker::speaker_result_v2::{
    PyannoteAiFrameScoreCurves, normalize_speaker_evidence_v2, take_pyannote_ai_frame_scores,
    take_pyannote_ai_overlapping_turns,
};

mod producer;
mod trace;
pub use producer::SpeakerInferenceReply;
use producer::{SpeakerEvidenceProducer, SpeakerWorkerInvocation};
pub(crate) use trace::RetainedSpeakerWitness;
#[cfg(test)]
use trace::SPEAKER_SEGMENT_DIGEST_REVISION;
#[cfg(test)]
pub use trace::SpeakerEvidenceCacheOutcome;
use trace::SpeakerEvidenceTraceSeed;
pub(super) use trace::SpeakerSegmentsDigest;
pub use trace::{SpeakerEvidenceTrace, SpeakerProjectionRevision};

const RAW_SPEAKER_EVIDENCE_SCHEMA_VERSION: u32 = 1;
const DERIVED_SPEAKER_EVIDENCE_SCHEMA_VERSION: u32 = 1;
/// Version of the provider-turn dump's own format, read by the
/// IISRP/MichiganChild merge. Bump it when a field changes meaning.
const SPEAKER_PROVIDER_TURNS_SCHEMA_VERSION: u32 = 1;
const SPEAKER_AUDIO_PREPARATION_REVISION: &str = "mono-16khz-f32le-v1";
const SPEAKER_NORMALIZATION_REVISION: &str = "speaker-evidence-normalizer-v1";
const LOCAL_PYANNOTE_MODEL_MANIFEST: &str =
    include_str!("../../../../batchalign/inference/local_pyannote_model.json");

/// A digest of the media-source bytes passed to canonical audio preparation.
///
/// Unlike the legacy audio identity, this contains neither a path nor an
/// mtime. Copies and renames of identical source media therefore share paid
/// evidence. The preparation recipe has its own revision in the semantic key;
/// changing how source media becomes model-ready PCM must bump that revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
struct SpeakerAudioSourceDigest(String);

impl SpeakerAudioSourceDigest {
    fn from_bytes(bytes: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(bytes);
        Self(hasher.finalize().to_hex().to_string())
    }

    async fn from_path(path: &Path) -> Result<Self, SpeakerEvidenceCacheError> {
        let mut file = tokio::fs::File::open(path).await?;
        let mut hasher = blake3::Hasher::new();
        let mut buffer = vec![0_u8; 1024 * 1024];
        loop {
            let bytes_read = file.read(&mut buffer).await?;
            if bytes_read == 0 {
                break;
            }
            hasher.update(&buffer[..bytes_read]);
        }
        Ok(Self(hasher.finalize().to_hex().to_string()))
    }
}

/// Source media whose exact bytes established the speaker-evidence identity.
///
/// The source path is retained only so an authorized cache miss can reread and
/// verify those bytes. It is never part of the semantic cache key.
#[derive(Debug, Clone)]
struct PreparedSpeakerProviderMedia {
    source_path: PathBuf,
    source_digest: SpeakerAudioSourceDigest,
}

impl PreparedSpeakerProviderMedia {
    async fn from_source(path: &Path) -> Result<Self, SpeakerEvidenceCacheError> {
        Ok(Self {
            source_path: path.to_owned(),
            source_digest: SpeakerAudioSourceDigest::from_path(path).await?,
        })
    }

    async fn verify(&self) -> Result<Vec<u8>, SpeakerEvidenceCacheError> {
        let bytes = tokio::fs::read(&self.source_path).await?;
        if SpeakerAudioSourceDigest::from_bytes(&bytes) != self.source_digest {
            return Err(SpeakerEvidenceCacheError::ProviderMediaDrift(
                self.source_path.clone(),
            ));
        }
        Ok(bytes)
    }
}

#[derive(Debug, Serialize)]
struct SpeakerEvidenceKeyMaterial<'a> {
    schema_version: u32,
    audio_source_blake3: &'a SpeakerAudioSourceDigest,
    audio_preparation_revision: &'static str,
    backend: SpeakerBackendRecord,
    #[serde(flatten)]
    speakers: SpeakerCountKeyFields,
    model_revision: &'a str,
}

/// A speaker backend as it is persisted: inside every cache key and in every
/// speaker trace. A format of its own, separate from the worker wire.
///
/// The wire renamed the hosted backend on 2026-12-09 (`pyannote_ai` became
/// `pyannote_ai_precision_2` when Precision-3 was added). Every Precision-2
/// key was hashed with `"backend":"pyannote_ai"` and every Precision-2 trace
/// records it, so the record keeps that spelling: renaming it would change
/// every such key, orphaning evidence already paid for, and leave every
/// retained trace unreadable. Precision-3, which has no history, records its
/// own name. Written only by [`Self::of`]; read back from a retained trace only
/// to be compared with a request's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum SpeakerBackendRecord {
    #[serde(rename = "pyannote_ai_precision_3")]
    PyannoteAiPrecision3,
    #[serde(rename = "pyannote_ai")]
    PyannoteAiPrecision2,
    #[serde(rename = "pyannote")]
    Pyannote,
}

impl SpeakerBackendRecord {
    pub(super) const fn of(backend: SpeakerBackendV2) -> Self {
        match backend {
            SpeakerBackendV2::PyannoteAiPrecision3 => Self::PyannoteAiPrecision3,
            SpeakerBackendV2::PyannoteAiPrecision2 => Self::PyannoteAiPrecision2,
            SpeakerBackendV2::Pyannote => Self::Pyannote,
        }
    }
}

pub(super) use speaker_count_key::SpeakerCountKeyFields;

/// Its own module so its fields are private even from this module's
/// children: [`SpeakerCountKeyFields::of`] is the only way to make one.
mod speaker_count_key {
    use super::SpeakerCountV2;
    use serde::{Deserialize, Serialize};

    /// A speaker count as it appears in cache keys and traces.
    ///
    /// Two fields, not the enum's own tagged form, so that every key written
    /// before the lower bound existed (2026-12-09) is byte-identical now: an
    /// estimate is `"expected_speakers":null`, an exact count is
    /// `"expected_speakers":N`, and only a lower bound adds `minimum_speakers`,
    /// which no older key carries. Paid pyannoteAI evidence cached under those
    /// keys therefore still replays. Built only by [`Self::of`], so the two
    /// fields are never both set. Read back from a retained trace only to be
    /// compared with a request's, so a damaged trace matches no request.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub(in super::super) struct SpeakerCountKeyFields {
        expected_speakers: Option<u32>,
        /// Absent from every key and trace written before lower bounds existed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        minimum_speakers: Option<u32>,
    }

    impl SpeakerCountKeyFields {
        pub(in super::super) fn of(count: SpeakerCountV2) -> Self {
            match count {
                SpeakerCountV2::Estimate => Self {
                    expected_speakers: None,
                    minimum_speakers: None,
                },
                SpeakerCountV2::Exactly { count } => Self {
                    expected_speakers: Some(u32::from(count.get())),
                    minimum_speakers: None,
                },
                SpeakerCountV2::AtLeast { count } => Self {
                    expected_speakers: None,
                    minimum_speakers: Some(u32::from(count.get())),
                },
            }
        }
    }
}

#[derive(Debug, Serialize)]
struct DerivedSpeakerEvidenceKeyMaterial<'a> {
    schema_version: u32,
    raw_evidence_fingerprint: &'a str,
    normalization_revision: &'a str,
}

/// The speaker cache namespace of a hosted job, from exactly what the job
/// asks pyannoteAI for. Every choice a job can make is named, so changing
/// what a model asks (in [`job_options`](crate::types::worker_v2::PyannoteAiModelV2::job_options)) moves its
/// evidence to another key instead of serving rows that were asked for
/// something else, and the options a provider-turn dump records are the ones
/// its row was asked with. Precision-2 without confidence keeps the
/// namespace every Precision-2 row was stored under; Precision-3 with both
/// confidence and frame scores is the first namespace Precision-3 evidence
/// is stored under (no earlier build deployed Precision-3).
const fn hosted_namespace(options: PyannoteAiJobOptionsV2) -> &'static str {
    use PyannoteAiFrameScoresV2 as Frames;
    use PyannoteAiTurnConfidenceV2 as Turns;
    match options.ask() {
        PyannoteAiJobAskV2::Precision3 {
            turn_level_confidence,
            frame_scores,
        } => match (turn_level_confidence, frame_scores) {
            (Turns::Requested, Frames::Requested) => {
                "pyannote-ai:precision-3+turn-confidence+frame-scores"
            }
            (Turns::Requested, Frames::NotRequested) => "pyannote-ai:precision-3+turn-confidence",
            (Turns::NotRequested, Frames::Requested) => "pyannote-ai:precision-3+frame-scores",
            (Turns::NotRequested, Frames::NotRequested) => "pyannote-ai:precision-3",
        },
        PyannoteAiJobAskV2::Precision2 {
            turn_level_confidence,
        } => match turn_level_confidence {
            Turns::NotRequested => "pyannote-ai:precision-2",
            Turns::Requested => "pyannote-ai:precision-2+turn-confidence",
        },
    }
}

/// Revision identity for speaker evidence, distinct from an ASR engine's name.
///
/// The private field, whose only production constructor derives it from the
/// speaker backend, and the speaker cache task's namespace type keep any other
/// identity (an ASR engine's included) from scoping speaker-model evidence.
#[derive(Debug, Clone)]
pub struct SpeakerEvidenceModelRevision(BuildOwnedNamespace);

impl SpeakerEvidenceModelRevision {
    pub(crate) fn for_backend(backend: SpeakerBackendV2) -> Self {
        Self(match backend.host_call() {
            SpeakerHostCallV2::PyannoteAi(options) => {
                BuildOwnedNamespace::literal(hosted_namespace(options))
            }
            SpeakerHostCallV2::Pyannote => BuildOwnedNamespace::derived(format!(
                "pyannote-local-graph:{}",
                blake3::hash(LOCAL_PYANNOTE_MODEL_MANIFEST.as_bytes()).to_hex()
            )),
        })
    }

    fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[cfg(test)]
    fn for_test(label: &str) -> Self {
        Self(BuildOwnedNamespace::derived(label.to_owned()))
    }
}

impl CacheNamespace for SpeakerEvidenceModelRevision {
    fn namespace(&self) -> &str {
        self.as_str()
    }
}

/// Identity of the local raw-evidence projection algorithm.
///
/// This cannot be substituted with a speaker model revision: changing this
/// value invalidates only derived segments and deliberately preserves paid raw
/// evidence. The cache enforces that too: its segments task takes this type.
#[derive(Debug, Clone)]
pub struct SpeakerNormalizationRevision(BuildOwnedNamespace);

impl CacheNamespace for SpeakerNormalizationRevision {
    fn namespace(&self) -> &str {
        self.as_str()
    }
}

impl SpeakerNormalizationRevision {
    const fn current() -> Self {
        Self(BuildOwnedNamespace::literal(SPEAKER_NORMALIZATION_REVISION))
    }

    fn as_str(&self) -> &str {
        self.0.as_str()
    }

    #[cfg(test)]
    fn for_test(label: &str) -> Self {
        Self(BuildOwnedNamespace::derived(label.to_owned()))
    }
}

/// Semantic identity of one speaker-diarization request.
///
/// Construction reads and hashes the prepared audio. All fields that can
/// change inference semantics are owned here so downstream stages cannot
/// accidentally invent partial cache keys.
#[derive(Debug, Clone)]
pub struct SpeakerEvidenceRequest {
    raw_cache_key: CacheKey,
    derived_cache_key: CacheKey,
    provider_media: PreparedSpeakerProviderMedia,
    backend: SpeakerBackendV2,
    speakers: SpeakerCountV2,
    model_revision: SpeakerEvidenceModelRevision,
    normalization_revision: SpeakerNormalizationRevision,
}

impl SpeakerEvidenceRequest {
    pub(crate) async fn from_audio(
        audio_path: &Path,
        backend: SpeakerBackendV2,
        speakers: SpeakerCountV2,
        model_revision: &SpeakerEvidenceModelRevision,
    ) -> Result<Self, SpeakerEvidenceCacheError> {
        let provider_media = PreparedSpeakerProviderMedia::from_source(audio_path).await?;
        Self::for_media(provider_media, backend, speakers, model_revision)
    }

    /// Use the exact realized media passed to the speaker producer. For
    /// converted input the cache keys the intermediate WAV, not its source.
    pub(crate) fn for_reprojection(
        inference_path: &Path,
        inference_digest: String,
        speakers: SpeakerCountV2,
    ) -> Result<Self, SpeakerEvidenceCacheError> {
        let backend = SpeakerBackendV2::PyannoteAiPrecision2;
        Self::for_media(
            PreparedSpeakerProviderMedia {
                source_path: inference_path.to_owned(),
                source_digest: SpeakerAudioSourceDigest(inference_digest),
            },
            backend,
            speakers,
            &SpeakerEvidenceModelRevision::for_backend(backend),
        )
    }

    fn for_media(
        provider_media: PreparedSpeakerProviderMedia,
        backend: SpeakerBackendV2,
        speakers: SpeakerCountV2,
        model_revision: &SpeakerEvidenceModelRevision,
    ) -> Result<Self, SpeakerEvidenceCacheError> {
        let key_material = SpeakerEvidenceKeyMaterial {
            schema_version: RAW_SPEAKER_EVIDENCE_SCHEMA_VERSION,
            audio_source_blake3: &provider_media.source_digest,
            audio_preparation_revision: SPEAKER_AUDIO_PREPARATION_REVISION,
            backend: SpeakerBackendRecord::of(backend),
            speakers: SpeakerCountKeyFields::of(speakers),
            model_revision: model_revision.as_str(),
        };
        let canonical = serde_json::to_string(&key_material)?;
        let raw_cache_key = CacheKey::from_content(&canonical);
        let normalization_revision = SpeakerNormalizationRevision::current();
        let derived_cache_key = derived_cache_key(&raw_cache_key, &normalization_revision)?;
        Ok(Self {
            raw_cache_key,
            derived_cache_key,
            provider_media,
            backend,
            speakers,
            model_revision: model_revision.clone(),
            normalization_revision,
        })
    }

    #[cfg(test)]
    const fn cache_key(&self) -> &CacheKey {
        &self.raw_cache_key
    }

    fn trace_seed(&self) -> SpeakerEvidenceTraceSeed {
        SpeakerEvidenceTraceSeed {
            source_media_blake3: self.provider_media.source_digest.clone(),
            audio_preparation_revision: SPEAKER_AUDIO_PREPARATION_REVISION,
            backend: SpeakerBackendRecord::of(self.backend),
            speakers: SpeakerCountKeyFields::of(self.speakers),
            model_revision: self.model_revision.as_str().to_owned(),
            raw_evidence_key: self.raw_cache_key.clone(),
            normalization_revision: self.normalization_revision.as_str().to_owned(),
            derived_evidence_key: self.derived_cache_key.clone(),
        }
    }

    #[cfg(test)]
    fn with_normalization_revision_for_test(mut self, revision: &str) -> Self {
        self.normalization_revision = SpeakerNormalizationRevision::for_test(revision);
        self.derived_cache_key =
            derived_cache_key(&self.raw_cache_key, &self.normalization_revision)
                .expect("test normalization revision should serialize");
        self
    }

    async fn lookup<'scope>(
        &'scope self,
        cache: &'scope UtteranceCache,
        policy: CachePolicy,
    ) -> Result<SpeakerEvidenceLookup<'scope>, SpeakerEvidenceCacheError> {
        let lease = InferenceLease::acquire(&self.raw_cache_key, cache).await;
        match policy {
            CachePolicy::SkipCache if !lease.observed_commit_while_waiting() => {
                return Ok(SpeakerEvidenceLookup::Miss(SpeakerEvidenceMiss {
                    request: self,
                    cache,
                    reason: SpeakerEvidenceMissReason::ForcedRefresh,
                    lease,
                }));
            }
            CachePolicy::UseCache | CachePolicy::RequireCache | CachePolicy::SkipCache => {}
        }

        match self.retained(cache).await? {
            Some(RetainedSpeakerEvidence::Derived(evidence)) => {
                return Ok(SpeakerEvidenceLookup::DerivedHit(evidence));
            }
            Some(RetainedSpeakerEvidence::Raw(evidence)) => {
                store_derived_evidence(self, cache, &evidence).await?;
                return Ok(SpeakerEvidenceLookup::RawHit(evidence));
            }
            None => {}
        }

        match policy {
            CachePolicy::RequireCache => {
                return Err(SpeakerEvidenceCacheError::RequiredEvidenceMissing(
                    self.raw_cache_key.clone(),
                ));
            }
            CachePolicy::UseCache | CachePolicy::SkipCache => {}
        }

        Ok(SpeakerEvidenceLookup::Miss(SpeakerEvidenceMiss {
            request: self,
            cache,
            reason: SpeakerEvidenceMissReason::NotFound,
            lease,
        }))
    }

    async fn cached_derived(
        &self,
        cache: &UtteranceCache,
    ) -> Result<Option<ValidatedSpeakerEvidence>, SpeakerEvidenceCacheError> {
        let stored = cache
            .get(
                self.derived_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_SEGMENTS,
                &self.normalization_revision,
            )
            .await?;
        stored
            .map(|value| {
                let envelope: StoredDerivedSpeakerEvidence = serde_json::from_value(value)
                    .map_err(|error| {
                        SpeakerEvidenceCacheError::InvalidCachedEvidence(error.to_string())
                    })?;
                envelope.admit_for(self)
            })
            .transpose()
    }

    async fn cached_raw(
        &self,
        cache: &UtteranceCache,
    ) -> Result<Option<ValidatedSpeakerEvidence>, SpeakerEvidenceCacheError> {
        self.stored_raw(cache)
            .await?
            .map(|envelope| envelope.admit_for(self))
            .transpose()
    }

    /// The provider's own turns, read back from this request's raw row.
    ///
    /// Read from the cache rather than carried from the resolution because a
    /// replay of derived segments never loads the raw row, and the dump must
    /// read the same for a replay as for a fresh run. `expected_job` is the
    /// provider job the resolution's own evidence names, when it names one: a
    /// row from another job (a forced refresh on the same media since) is
    /// refused rather than dumped beside segments it did not produce. A local
    /// backend has no provider and therefore no provider turns.
    pub(crate) async fn provider_turns(
        &self,
        cache: &UtteranceCache,
        expected_job: Option<&SpeakerProviderJobIdV2>,
    ) -> Result<SpeakerProviderTurnsOutcome, SpeakerEvidenceCacheError> {
        let options = match self.backend.host_call() {
            SpeakerHostCallV2::PyannoteAi(options) => options,
            SpeakerHostCallV2::Pyannote => return Ok(SpeakerProviderTurnsOutcome::NoProvider),
        };
        let stored = self.stored_raw(cache).await?.ok_or_else(|| {
            SpeakerEvidenceCacheError::RawEvidenceNotRetained(self.raw_cache_key.clone())
        })?;
        stored
            .into_provider_turns(self, options, expected_job)
            .map(SpeakerProviderTurnsOutcome::Hosted)
    }

    /// This request's raw row, parsed but not yet admitted.
    async fn stored_raw(
        &self,
        cache: &UtteranceCache,
    ) -> Result<Option<StoredRawSpeakerEvidence>, SpeakerEvidenceCacheError> {
        cache
            .get(
                self.raw_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_RAW_EVIDENCE,
                &self.model_revision,
            )
            .await?
            .map(|value| {
                serde_json::from_value(value).map_err(|error| {
                    SpeakerEvidenceCacheError::InvalidCachedEvidence(error.to_string())
                })
            })
            .transpose()
    }

    async fn retained(
        &self,
        cache: &UtteranceCache,
    ) -> Result<Option<RetainedSpeakerEvidence>, SpeakerEvidenceCacheError> {
        if let Some(evidence) = self.cached_derived(cache).await? {
            return Ok(Some(RetainedSpeakerEvidence::Derived(evidence)));
        }
        Ok(self
            .cached_raw(cache)
            .await?
            .map(RetainedSpeakerEvidence::Raw))
    }

    /// Replay only. Neither branch holds inference authority or can fill a
    /// cache entry. Comparison admission requires both existing rows.
    pub(crate) async fn replay(
        &self,
        cache: &UtteranceCache,
        witness: RetainedSpeakerWitness,
        policy: SpeakerReplayPolicy,
    ) -> Result<VerifiedSpeakerReplay, SpeakerEvidenceCacheError> {
        let request = self.trace_seed();
        if !witness.matches_request(&request) {
            return Err(replay_refusal(
                "speaker witness differs from the prepared input or request key",
            ));
        }
        let (evidence, source, qualification) = match policy {
            SpeakerReplayPolicy::ProducerWitnessed => {
                let (evidence, source) = match self.retained(cache).await? {
                    Some(RetainedSpeakerEvidence::Derived(evidence)) => {
                        (evidence, SpeakerEvidenceSource::ReplayedDerived)
                    }
                    Some(RetainedSpeakerEvidence::Raw(evidence)) => {
                        (evidence, SpeakerEvidenceSource::DerivedFromRaw)
                    }
                    None => return Err(self.required_replay_missing()),
                };
                if matches!(witness.producer(), SpeakerEvidenceProducer::Unrecorded)
                    || witness.producer() != &evidence.producer
                    || !witness.matches_turns(&evidence)
                {
                    return Err(replay_refusal(
                        "cached Precision-2 turns or producer differ from the supplied witness",
                    ));
                }
                (
                    evidence,
                    source,
                    SpeakerReplayQualification::ProducerWitnessed,
                )
            }
            SpeakerReplayPolicy::LegacyComparison => {
                let witness = LegacyTurnWitness::admit(witness)?;
                let derived = self
                    .cached_derived(cache)
                    .await?
                    .ok_or_else(|| self.required_replay_missing())?;
                if !matches!(derived.producer, SpeakerEvidenceProducer::Unrecorded)
                    || !witness.0.matches_turns(&derived)
                {
                    return Err(replay_refusal(
                        "legacy derived turns or producer differ from the supplied witness",
                    ));
                }
                let raw = self
                    .cached_raw(cache)
                    .await?
                    .ok_or_else(|| self.required_replay_missing())?;
                if !witness.0.matches_turns(&raw) {
                    return Err(replay_refusal(
                        "legacy raw normalization differs from the witnessed turns",
                    ));
                }
                (
                    derived,
                    SpeakerEvidenceSource::ReplayedDerived,
                    SpeakerReplayQualification::VerifiedLegacyTurnsComparisonOnly,
                )
            }
        };
        Ok(VerifiedSpeakerReplay {
            resolution: SpeakerEvidenceResolution {
                evidence,
                source,
                trace_seed: request,
            },
            qualification,
        })
    }

    fn required_replay_missing(&self) -> SpeakerEvidenceCacheError {
        SpeakerEvidenceCacheError::RequiredEvidenceMissing(self.raw_cache_key.clone())
    }

    /// Fixture of the retained pre-provenance format, written only after
    /// the normal fake inference has created matching source-bound rows.
    #[cfg(test)]
    pub(crate) async fn keep_legacy_fixture(
        &self,
        cache: &UtteranceCache,
    ) -> (SpeakerEvidenceTrace, serde_json::Value) {
        let mut raw = cache
            .get(
                self.raw_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_RAW_EVIDENCE,
                &self.model_revision,
            )
            .await
            .expect("fixture cache")
            .expect("seeded raw row");
        raw.as_object_mut()
            .expect("raw envelope")
            .remove("invocation");
        self.store_unchecked_raw_for_test(cache, raw.clone())
            .await
            .expect("write legacy raw row");
        let mut derived = cache
            .get(
                self.derived_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_SEGMENTS,
                &self.normalization_revision,
            )
            .await
            .expect("fixture cache")
            .expect("seeded derived row");
        derived
            .as_object_mut()
            .expect("derived envelope")
            .remove("producer");
        self.store_unchecked_derived_for_test(cache, derived)
            .await
            .expect("write legacy derived row");
        let evidence = self
            .cached_derived(cache)
            .await
            .expect("admit fixture row")
            .expect("legacy row");
        let trace = SpeakerEvidenceResolution {
            evidence,
            source: SpeakerEvidenceSource::ReplayedDerived,
            trace_seed: self.trace_seed(),
        }
        .trace(SpeakerProjectionRevision::SegmentsV1);
        (trace, raw)
    }

    #[cfg(test)]
    pub(crate) async fn store_unchecked_raw_for_test(
        &self,
        cache: &UtteranceCache,
        value: serde_json::Value,
    ) -> Result<(), SpeakerEvidenceCacheError> {
        cache
            .put(
                self.raw_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_RAW_EVIDENCE,
                &self.model_revision,
                &value,
            )
            .await?;
        Ok(())
    }

    #[cfg(test)]
    async fn store_unchecked_derived_for_test(
        &self,
        cache: &UtteranceCache,
        value: serde_json::Value,
    ) -> Result<(), SpeakerEvidenceCacheError> {
        cache
            .put(
                self.derived_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_SEGMENTS,
                &self.normalization_revision,
                &value,
            )
            .await?;
        Ok(())
    }
}

fn derived_cache_key(
    raw_cache_key: &CacheKey,
    normalization_revision: &SpeakerNormalizationRevision,
) -> Result<CacheKey, serde_json::Error> {
    let material = DerivedSpeakerEvidenceKeyMaterial {
        schema_version: DERIVED_SPEAKER_EVIDENCE_SCHEMA_VERSION,
        raw_evidence_fingerprint: raw_cache_key.as_str(),
        normalization_revision: normalization_revision.as_str(),
    };
    serde_json::to_string(&material).map(|canonical| CacheKey::from_content(&canonical))
}

/// Result of checking durable speaker evidence.
///
/// A hit contains only replayable evidence. Only the miss variant contains the
/// state transition that can authorize an inference call.
enum SpeakerEvidenceLookup<'scope> {
    DerivedHit(ValidatedSpeakerEvidence),
    RawHit(ValidatedSpeakerEvidence),
    Miss(SpeakerEvidenceMiss<'scope>),
}

/// The only service boundary accepted by the production evidence resolver.
///
/// Tests implement this trait with a call-counting fake. Production implements
/// it with the V2 speaker worker adapter. Both therefore exercise the same
/// cache-hit/miss and commit control flow.
#[async_trait::async_trait]
pub trait SpeakerEvidenceInference: Sync {
    async fn infer(
        &self,
        run: VerifiedSpeakerEvidenceRun,
    ) -> Result<SpeakerInferenceReply, ServerError>;
}

/// What a request's provider-turn lookup found.
#[derive(Debug)]
pub enum SpeakerProviderTurnsOutcome {
    /// The hosted provider's turns for this request.
    Hosted(SpeakerProviderTurns),
    /// A local backend: no provider, so nothing to dump.
    NoProvider,
}

/// pyannoteAI's overlapping `diarization` turns for one recording, exactly as
/// the provider returned them, with what ties them to their evidence. The
/// per-recording dump `<stem>_speaker_provider_turns.json`.
///
/// Chosen by the IISRP/MichiganChild merge (option A, 2026-12-09): the merge
/// joins these turns to utterances itself, because the join rule has not been
/// measured. BA3 projects speakers from `exclusiveDiarization`, which carries
/// no confidence; these turns do (0-100 per speaker) when the options say it
/// was requested. When the job asked for them, the file also carries the
/// provider's three frame-level score curves (speech, cross-talk and
/// per-speaker probability, 0-100 every 20 ms), unjoined. All the numbers
/// are the provider's; none has been measured against human labels.
#[derive(Debug, Serialize)]
pub struct SpeakerProviderTurns {
    schema_version: u32,
    /// The raw speaker evidence row these turns were read from, the same key
    /// the speaker evidence trace records, so a dump ties to its cache entry.
    raw_evidence_key: CacheKey,
    /// What the job asked pyannoteAI for: the model and the request state of
    /// each option. The row's cache namespace is derived from these same
    /// options, so they are the ones this row was asked with. Flattened, so
    /// the file carries `model`, `turn_level_confidence`,
    /// `speech_probability`, `crosstalk_probability` and
    /// `speaker_probability` as top-level fields.
    #[serde(flatten)]
    options: PyannoteAiJobOptionsV2,
    provider_job_id: SpeakerProviderJobIdV2,
    /// The provider's `diarization` array, untouched: kept as JSON values so
    /// no field the provider sent, confidence included, is dropped or
    /// reinterpreted on the way to the merge.
    diarization: Vec<serde_json::Value>,
    /// The provider's `speechProbability`, `crosstalkProbability` and
    /// `speakerProbability` objects, untouched. Present exactly when the
    /// options say the frame scores were requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    frame_scores: Option<PyannoteAiFrameScoreCurves>,
}

/// Stable causal origin of the speaker evidence used for one projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEvidenceSource {
    ReplayedDerived,
    DerivedFromRaw,
    Inferred(SpeakerEvidenceMissReason),
}

/// How one request acquired validated speaker evidence.
#[derive(Debug)]
pub struct SpeakerEvidenceResolution {
    evidence: ValidatedSpeakerEvidence,
    source: SpeakerEvidenceSource,
    trace_seed: SpeakerEvidenceTraceSeed,
}

impl SpeakerEvidenceResolution {
    pub(crate) const fn cache_key(&self) -> &CacheKey {
        &self.trace_seed.raw_evidence_key
    }

    pub(crate) const fn source(&self) -> SpeakerEvidenceSource {
        self.source
    }

    pub(crate) fn segments(&self) -> &[SpeakerSegmentV2] {
        self.evidence.segments()
    }

    pub(crate) fn into_segments(self) -> Vec<SpeakerSegmentV2> {
        self.evidence.into_segments()
    }

    /// The hosted provider job this run's segments came from, when recorded.
    pub(crate) fn hosted_job(&self) -> Option<&SpeakerProviderJobIdV2> {
        self.evidence.producer.hosted_job()
    }
}

/// The caller explicitly chooses the comparison path when history lacks a
/// speaker producer observation.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub(crate) enum SpeakerReplayPolicy {
    ProducerWitnessed,
    #[value(name = "comparison-only-legacy-turns")]
    LegacyComparison,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SpeakerReplayQualification {
    ProducerWitnessed,
    VerifiedLegacyTurnsComparisonOnly,
}

struct LegacyTurnWitness(RetainedSpeakerWitness);

impl LegacyTurnWitness {
    fn admit(witness: RetainedSpeakerWitness) -> Result<Self, SpeakerEvidenceCacheError> {
        if !matches!(witness.producer(), SpeakerEvidenceProducer::Unrecorded) {
            return Err(replay_refusal(
                "legacy comparison requires an unrecorded historical producer",
            ));
        }
        Ok(Self(witness))
    }
}

pub(crate) struct VerifiedSpeakerReplay {
    resolution: SpeakerEvidenceResolution,
    qualification: SpeakerReplayQualification,
}

impl VerifiedSpeakerReplay {
    pub(crate) fn into_parts(
        self,
    ) -> (
        Vec<SpeakerSegmentV2>,
        SpeakerEvidenceTrace,
        SpeakerReplayQualification,
    ) {
        let trace = self.resolution.trace(SpeakerProjectionRevision::SegmentsV1);
        (self.resolution.into_segments(), trace, self.qualification)
    }
}

fn replay_refusal(reason: &str) -> SpeakerEvidenceCacheError {
    SpeakerEvidenceCacheError::InvalidCachedEvidence(reason.to_owned())
}

enum RetainedSpeakerEvidence {
    Derived(ValidatedSpeakerEvidence),
    Raw(ValidatedSpeakerEvidence),
}

/// Resolve evidence through the same cache-or-infer state machine in tests and
/// production.
pub async fn resolve_speaker_evidence<I: SpeakerEvidenceInference>(
    request: &SpeakerEvidenceRequest,
    cache: &UtteranceCache,
    policy: CachePolicy,
    inference: &I,
) -> Result<SpeakerEvidenceResolution, SpeakerEvidenceResolutionError> {
    match request.lookup(cache, policy).await? {
        SpeakerEvidenceLookup::DerivedHit(evidence) => Ok(SpeakerEvidenceResolution {
            evidence,
            source: SpeakerEvidenceSource::ReplayedDerived,
            trace_seed: request.trace_seed(),
        }),
        SpeakerEvidenceLookup::RawHit(evidence) => Ok(SpeakerEvidenceResolution {
            evidence,
            source: SpeakerEvidenceSource::DerivedFromRaw,
            trace_seed: request.trace_seed(),
        }),
        SpeakerEvidenceLookup::Miss(miss) => miss.execute(inference).await,
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpeakerEvidenceResolutionError {
    #[error(transparent)]
    Evidence(#[from] SpeakerEvidenceCacheError),
    #[error(transparent)]
    Inference(#[from] ServerError),
}

/// Speaker turns that passed cache-envelope and timing validation.
#[derive(Debug, Clone)]
pub struct ValidatedSpeakerEvidence {
    segments: Vec<SpeakerSegmentV2>,
    segments_digest: SpeakerSegmentsDigest,
    producer: SpeakerEvidenceProducer,
}

impl ValidatedSpeakerEvidence {
    fn admit(
        segments: Vec<SpeakerSegmentV2>,
        producer: SpeakerEvidenceProducer,
    ) -> Result<Self, SpeakerEvidenceCacheError> {
        validate_segments(&segments)?;
        let segments_digest = SpeakerSegmentsDigest::from_segments(&segments);
        Ok(Self {
            segments,
            segments_digest,
            producer,
        })
    }

    pub(crate) fn segments(&self) -> &[SpeakerSegmentV2] {
        &self.segments
    }

    pub(crate) fn into_segments(self) -> Vec<SpeakerSegmentV2> {
        self.segments
    }
}

/// Why no reusable entry was returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerEvidenceMissReason {
    NotFound,
    ForcedRefresh,
}

/// A proven miss that owns inference authority for one request and cache.
struct SpeakerEvidenceMiss<'scope> {
    request: &'scope SpeakerEvidenceRequest,
    cache: &'scope UtteranceCache,
    reason: SpeakerEvidenceMissReason,
    lease: InferenceLease,
}

/// Exact source bytes and request semantics admitted for one speaker run.
///
/// Construction rereads and verifies the source after cache authorization.
/// The live adapter consumes these bytes, not a separately supplied path.
pub struct VerifiedSpeakerEvidenceRun {
    source_bytes: Vec<u8>,
    backend: SpeakerBackendV2,
    speakers: SpeakerCountV2,
}

impl VerifiedSpeakerEvidenceRun {
    pub(super) fn into_worker_input(self) -> (Vec<u8>, SpeakerBackendV2, SpeakerCountV2) {
        (self.source_bytes, self.backend, self.speakers)
    }
}

impl SpeakerEvidenceMiss<'_> {
    /// Verify the source, submit once, and publish the reply back to the cache
    /// that authorized it. The caller never holds a detached commit permit.
    async fn execute<I: SpeakerEvidenceInference>(
        self,
        inference: &I,
    ) -> Result<SpeakerEvidenceResolution, SpeakerEvidenceResolutionError> {
        let run = VerifiedSpeakerEvidenceRun {
            source_bytes: self.request.provider_media.verify().await?,
            backend: self.request.backend,
            speakers: self.request.speakers,
        };
        let reply = inference.infer(run).await?;
        let (invocation, evidence) = reply.into_parts();
        let envelope = StoredRawSpeakerEvidence {
            schema_version: RAW_SPEAKER_EVIDENCE_SCHEMA_VERSION,
            request_fingerprint: self.request.raw_cache_key.to_string(),
            evidence,
            invocation: Some(invocation),
        };
        let evidence = envelope.normalize_for(self.request.backend)?;
        let value = serde_json::to_value(&envelope).map_err(SpeakerEvidenceCacheError::from)?;
        self.cache
            .put(
                self.request.raw_cache_key.as_str(),
                tasks::SPEAKER_DIARIZATION_RAW_EVIDENCE,
                &self.request.model_revision,
                &value,
            )
            .await
            .map_err(SpeakerEvidenceCacheError::from)?;
        store_derived_evidence(self.request, self.cache, &evidence).await?;
        self.lease.mark_committed();
        Ok(SpeakerEvidenceResolution {
            evidence,
            source: SpeakerEvidenceSource::Inferred(self.reason),
            trace_seed: self.request.trace_seed(),
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredRawSpeakerEvidence {
    schema_version: u32,
    request_fingerprint: String,
    evidence: SpeakerInferenceEvidenceV2,
    // Pre-receipt rows carry the raw backend result without its worker request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    invocation: Option<SpeakerWorkerInvocation>,
}

impl StoredRawSpeakerEvidence {
    fn admit_for(
        &self,
        request: &SpeakerEvidenceRequest,
    ) -> Result<ValidatedSpeakerEvidence, SpeakerEvidenceCacheError> {
        self.check_identity(request)?;
        self.normalize_for(request.backend)
    }

    /// The row is this schema's, and was stored for this request's key.
    fn check_identity(
        &self,
        request: &SpeakerEvidenceRequest,
    ) -> Result<(), SpeakerEvidenceCacheError> {
        if self.schema_version != RAW_SPEAKER_EVIDENCE_SCHEMA_VERSION {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
                "schema version {} does not match {}",
                self.schema_version, RAW_SPEAKER_EVIDENCE_SCHEMA_VERSION
            )));
        }
        if self.request_fingerprint != request.raw_cache_key.as_str() {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(
                "request fingerprint does not match cache key".to_owned(),
            ));
        }
        Ok(())
    }

    /// The hosted provider's overlapping turns from this row, consuming it.
    /// Admits the row's identity, then requires a hosted producer (a local
    /// producer under a hosted request's key is refused, as a raw replay
    /// refuses it) from the job the resolution named, when it named one.
    fn into_provider_turns(
        self,
        request: &SpeakerEvidenceRequest,
        options: PyannoteAiJobOptionsV2,
        expected_job: Option<&SpeakerProviderJobIdV2>,
    ) -> Result<SpeakerProviderTurns, SpeakerEvidenceCacheError> {
        self.check_identity(request)?;
        match self.evidence {
            SpeakerInferenceEvidenceV2::PyannoteAi {
                job_id, mut output, ..
            } => {
                if let Some(expected) = expected_job
                    && *expected != job_id
                {
                    return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
                        "raw speaker evidence now holds provider job {} but this run's segments came from job {}",
                        job_id.as_str(),
                        expected.as_str()
                    )));
                }
                let diarization = take_pyannote_ai_overlapping_turns(&mut output)
                    .map_err(SpeakerEvidenceCacheError::InvalidCachedEvidence)?;
                let frame_scores = match options.frame_scores() {
                    PyannoteAiFrameScoresV2::Requested => Some(
                        take_pyannote_ai_frame_scores(&mut output)
                            .map_err(SpeakerEvidenceCacheError::InvalidCachedEvidence)?,
                    ),
                    PyannoteAiFrameScoresV2::NotRequested => None,
                };
                Ok(SpeakerProviderTurns {
                    schema_version: SPEAKER_PROVIDER_TURNS_SCHEMA_VERSION,
                    raw_evidence_key: request.raw_cache_key.clone(),
                    options,
                    provider_job_id: job_id,
                    diarization,
                    frame_scores,
                })
            }
            SpeakerInferenceEvidenceV2::Pyannote { .. } => Err(backend_refusal(request.backend)),
        }
    }

    fn normalize_for(
        &self,
        backend: SpeakerBackendV2,
    ) -> Result<ValidatedSpeakerEvidence, SpeakerEvidenceCacheError> {
        let producer = SpeakerEvidenceProducer::from_raw(self.invocation.clone(), &self.evidence);
        if !producer.matches_backend(backend) {
            return Err(backend_refusal(backend));
        }
        let segments = normalize_speaker_evidence_v2(&self.evidence)
            .map_err(SpeakerEvidenceCacheError::InvalidCachedEvidence)?;
        ValidatedSpeakerEvidence::admit(segments, producer)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredDerivedSpeakerEvidence {
    schema_version: u32,
    raw_evidence_fingerprint: String,
    normalization_revision: String,
    segments: Vec<SpeakerSegmentV2>,
    // Older normalized entries did not retain their producer observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    producer: Option<SpeakerEvidenceProducer>,
}

impl StoredDerivedSpeakerEvidence {
    fn admit_for(
        self,
        request: &SpeakerEvidenceRequest,
    ) -> Result<ValidatedSpeakerEvidence, SpeakerEvidenceCacheError> {
        if self.schema_version != DERIVED_SPEAKER_EVIDENCE_SCHEMA_VERSION {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
                "derived schema version {} does not match {}",
                self.schema_version, DERIVED_SPEAKER_EVIDENCE_SCHEMA_VERSION
            )));
        }
        if self.raw_evidence_fingerprint != request.raw_cache_key.as_str() {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(
                "derived raw-evidence fingerprint does not match request".to_owned(),
            ));
        }
        if self.normalization_revision != request.normalization_revision.as_str() {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(
                "derived normalization revision does not match request".to_owned(),
            ));
        }
        let producer = self.producer.unwrap_or(SpeakerEvidenceProducer::Unrecorded);
        if !producer.matches_backend(request.backend) {
            return Err(backend_refusal(request.backend));
        }
        ValidatedSpeakerEvidence::admit(self.segments, producer)
    }
}

async fn store_derived_evidence(
    request: &SpeakerEvidenceRequest,
    cache: &UtteranceCache,
    evidence: &ValidatedSpeakerEvidence,
) -> Result<(), SpeakerEvidenceCacheError> {
    let envelope = StoredDerivedSpeakerEvidence {
        schema_version: DERIVED_SPEAKER_EVIDENCE_SCHEMA_VERSION,
        raw_evidence_fingerprint: request.raw_cache_key.to_string(),
        normalization_revision: request.normalization_revision.as_str().to_owned(),
        segments: evidence.segments.clone(),
        producer: Some(evidence.producer.clone()),
    };
    cache
        .put(
            request.derived_cache_key.as_str(),
            tasks::SPEAKER_DIARIZATION_SEGMENTS,
            &request.normalization_revision,
            &serde_json::to_value(envelope)?,
        )
        .await?;
    Ok(())
}

fn backend_refusal(backend: SpeakerBackendV2) -> SpeakerEvidenceCacheError {
    SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
        "speaker evidence provenance does not match requested backend {backend:?}"
    ))
}

fn validate_segments(segments: &[SpeakerSegmentV2]) -> Result<(), SpeakerEvidenceCacheError> {
    let mut previous_start = 0_i64;
    for (index, segment) in segments.iter().enumerate() {
        if segment.speaker.trim().is_empty() {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
                "segment {index} has an empty speaker label"
            )));
        }
        // Each segment's own order is its interval's type; only the order
        // between segments is checked here.
        if index > 0 && segment.interval.start_ms() < previous_start {
            return Err(SpeakerEvidenceCacheError::InvalidCachedEvidence(format!(
                "segment {index} starts before the preceding segment"
            )));
        }
        previous_start = segment.interval.start_ms();
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
pub enum SpeakerEvidenceCacheError {
    #[error("could not read prepared audio for speaker evidence: {0}")]
    Io(#[from] std::io::Error),
    #[error("speaker evidence cache failed: {0}")]
    Cache(#[from] CacheError),
    #[error("speaker evidence key/envelope serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid cached speaker evidence: {0}")]
    InvalidCachedEvidence(String),
    #[error("required speaker evidence is missing for cache key {0}")]
    RequiredEvidenceMissing(CacheKey),
    #[error(
        "raw speaker evidence for cache key {0} is not retained, so its provider turns cannot be read"
    )]
    RawEvidenceNotRetained(CacheKey),
    #[error("speaker source media changed after speaker evidence preparation: {0}")]
    ProviderMediaDrift(PathBuf),
}

#[cfg(test)]
mod tests;
