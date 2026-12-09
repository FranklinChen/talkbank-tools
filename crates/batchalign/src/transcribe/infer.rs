//! ASR and speaker inference dispatch to worker backends.

use std::path::Path;

use super::donor::{AsrAudioObservation, AudioEvidencePolicy};
use super::types::{AsrResponse, AsrWorkerMode, NonRevAsrBackend, SingleAsrLanguage};
use super::{
    SpeakerEvidenceInference, SpeakerEvidenceModelRevision, SpeakerEvidenceRequest,
    SpeakerEvidenceResolution, SpeakerEvidenceResolutionError, SpeakerEvidenceSource,
    SpeakerEvidenceTrace, SpeakerInferenceReply, SpeakerProjectionRevision,
    VerifiedSpeakerEvidenceRun, resolve_speaker_evidence,
};
use crate::api::{LanguageCode3, WorkerLanguage};
use crate::cache::UtteranceCache;
use crate::chat_ops::CacheKey;
use crate::error::{MissingRequiredEvidence, MissingSpeakerEvidence, ServerError};
use crate::params::CachePolicy;
use crate::types::worker_v2::{DecodeBudgetSeconds, SpeakerBackendV2, SpeakerSegmentV2};
use crate::worker::artifacts_v2::PreparedArtifactRuntimeV2;
use crate::worker::asr_request_v2::{
    AsrBuildInputV2, PreparedAsrRequestIdsV2, build_asr_request_v2,
};
use crate::worker::asr_result_v2::parse_asr_response_v2;
use crate::worker::pool::{GpuModelPlan, GpuRoute, GpuTask, WorkerPool};
use crate::worker::speaker_request_v2::{
    PreparedSpeakerRequestIdsV2, SpeakerAudioBuildSourceV2, SpeakerBuildInputV2,
    build_speaker_request_v2,
};
use crate::worker::speaker_result_v2::SpeakerResultParseError;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parameters for ASR worker inference.
pub struct AsrInferParams<'a> {
    /// Which runtime boundary owns raw ASR inference.
    pub backend: NonRevAsrBackend,
    /// Audio file to transcribe.
    pub audio_path: &'a Path,
    /// Language for ASR dispatch: one language, or detection, which the
    /// engine handles internally. Never a pair: these engines recognize one
    /// language at a time, and the plan admitted the request as such.
    pub lang: &'a SingleAsrLanguage,
    /// What the recognizer is told about speakers: whether to separate them
    /// itself, and into how many. Decided by the speaker plan at admission;
    /// the recognizer never sees the count it was derived from.
    pub diarization: crate::types::worker_v2::ProviderDiarizationV2,
    /// Per-engine configuration extras (e.g. `qwen_model`,
    /// `qwen_device`) drawn from `CommonOptions.engine_overrides.extras`.
    /// Plumbed through to the worker spawn argv so the engine's load
    /// function sees what the user actually requested, the `backend`
    /// enum only encodes WHICH engine, not its configuration.
    pub extras: &'a std::collections::BTreeMap<String, String>,
    /// The job's GPU model plan. A worker-hosted request is routed by it, so it
    /// reaches the worker the job's plan selected rather than one keyed by
    /// this request alone.
    pub gpu: &'a GpuModelPlan,
    /// Decode budget for `audio_path`, derived by the caller from a length it
    /// already measured, or `None` when it could not measure one (the request
    /// then carries no budget and the transport uses its named fallback
    /// ceiling, exactly as a failed probe used to).
    ///
    /// A budget and not the `AudioDuration` itself because one caller (partial
    /// UTR) transcribes a SEGMENT of the recording, whose length is the
    /// window's own and not the whole file's, and an `AudioDuration` can only
    /// be minted by probing a file. Only provider-media backends read it.
    pub decode_budget: Option<DecodeBudgetSeconds>,
    pub(crate) audio_evidence: AudioEvidencePolicy,
}

/// The recognizer's result and the audio evidence carried by its request.
#[derive(Debug)]
pub struct InferredAsr {
    pub response: AsrResponse,
    pub(crate) audio: AsrAudioObservation,
}

/// Call ASR inference on a single audio file.
pub async fn infer_asr(
    pool: &WorkerPool,
    params: &AsrInferParams<'_>,
) -> Result<InferredAsr, ServerError> {
    match params.backend {
        NonRevAsrBackend::RustWhisperRs => {
            infer_whisper_rs_asr(
                params.audio_path,
                params.lang,
                params.extras,
                params.audio_evidence,
            )
            .await
        }
        NonRevAsrBackend::Worker(worker_mode) => {
            // A requested language is also what the response is read as when
            // it carries no usable language of its own; under detection there
            // is none, and an empty response language is a typed error.
            infer_asr_via_worker_v2(
                pool,
                params,
                worker_mode,
                &WorkerLanguage::from(params.lang),
                params.lang.requested(),
            )
            .await
        }
    }
}

/// Rust-native Whisper ASR (whisper.cpp via whisper-rs), run in-process,
/// bypassing the Python worker.
///
/// The model resolves via `WhisperNativeConfig::resolve()` (env override,
/// else the default ggml-large-v3 fetched once through hf-hub), language
/// `Auto` engages whisper.cpp's own auto-detection (the detected code
/// comes back on the chunk result), the sync whisper.cpp inference runs
/// on a `spawn_blocking` thread (mirroring the Rev.AI path), and the
/// chunk result lowers through the shared converter so its `AsrResponse`
/// is identical to the Python Whisper worker path's.
///
/// When the `whisper-rs-backend` feature is not compiled in,
/// `whisper_native::transcribe` returns `FeatureDisabled`, surfaced here as
/// a `WhisperEngine` (infrastructure) error.
async fn infer_whisper_rs_asr(
    audio_path: &Path,
    lang: &SingleAsrLanguage,
    extras: &std::collections::BTreeMap<String, String>,
    policy: AudioEvidencePolicy,
) -> Result<InferredAsr, ServerError> {
    let requested = lang.requested().cloned();

    let cfg = whisper_rs_config_from(extras).map_err(whisper_error_to_server_error)?;

    let audio_path = audio_path.to_path_buf();
    let lang_for_call = requested.clone();
    let (result, audio) = crate::blocking::spawn_in_span(move || {
        crate::whisper_native::transcribe_observed(&audio_path, lang_for_call, &cfg, policy)
    })
    .await
    .map_err(|error| {
        ServerError::WhisperEngine(format!("whisper_rs ASR task join failed: {error}"))
    })?
    .map_err(whisper_error_to_server_error)?;

    // `result.lang` is authoritative (the caller's when resolved,
    // whisper.cpp's detection when `Auto`); the fallback covers only a
    // response whose own language field is unusable.
    let response = crate::worker::asr_result_v2::whisper_chunk_result_to_asr_response(
        &result,
        requested.as_ref(),
    )
    .map_err(|error| {
        ServerError::WhisperEngine(format!("whisper_rs ASR response lowering failed: {error}"))
    })?;
    let audio = audio.map_or(AsrAudioObservation::NotCollected, |audio| {
        AsrAudioObservation::PreparedPcm { audio }
    });
    Ok(InferredAsr { response, audio })
}

/// Engine-override key selecting the ggml model file for a single job
/// (same mechanism as `qwen_model`): `--engine-overrides
/// '{"asr":"whisper_rs","whisper_rs_model":"/path/model.bin"}'`.
const WHISPER_RS_MODEL_EXTRA: &str = "whisper_rs_model";

/// Model-resolution precedence for the `whisper_rs` engine: the per-job
/// engine-override extra, then the machine-wide env var, then the
/// auto-fetched default (inside `resolve()`).
fn whisper_rs_config_from(
    extras: &std::collections::BTreeMap<String, String>,
) -> Result<crate::whisper_native::WhisperNativeConfig, crate::whisper_native::WhisperNativeError> {
    if let Some(path) = extras.get(WHISPER_RS_MODEL_EXTRA) {
        return Ok(crate::whisper_native::WhisperNativeConfig::for_model(
            std::path::PathBuf::from(path),
        ));
    }
    crate::whisper_native::WhisperNativeConfig::resolve()
}

/// Route the typed native-Whisper error taxonomy onto the server error
/// surface without flattening it: genuine input problems are validation
/// (HTTP 400); infrastructure, build, and invariant failures are worker
/// errors (HTTP 500), so an HF outage is never reported to a client as
/// "you submitted something invalid".
fn whisper_error_to_server_error(error: crate::whisper_native::WhisperNativeError) -> ServerError {
    use crate::whisper_native::WhisperNativeError as E;
    match &error {
        E::UnsupportedLanguage(_) | E::UnsupportedDetectedLanguage(_) => {
            ServerError::Validation(format!("whisper_rs ASR failed: {error}"))
        }
        _ => ServerError::WhisperEngine(format!("whisper_rs ASR failed: {error}")),
    }
}

/// Call the live V2 Python worker path for ASR inference on a single audio
/// file and normalize its typed result into the shared Rust ASR response
/// shape.
async fn infer_asr_via_worker_v2(
    pool: &WorkerPool,
    params: &AsrInferParams<'_>,
    worker_mode: AsrWorkerMode,
    worker_lang: &WorkerLanguage,
    fallback_lang: Option<&LanguageCode3>,
) -> Result<InferredAsr, ServerError> {
    let artifacts = PreparedArtifactRuntimeV2::new("asr_v2").map_err(|error| {
        ServerError::Validation(format!("failed to create ASR V2 artifact runtime: {error}"))
    })?;
    // The pin is resolved HERE rather than by each caller: this function
    // already holds the backend, the language and the overrides the manifest
    // reads, so deriving it once keeps one owner and stops two call sites from
    // pinning differently for the same job.
    let plan = crate::model_manifest::resolve_asr_models(
        worker_mode.as_v2_backend(),
        params.lang.requested(),
        params.extras,
        pool.tencent_engine(),
    )
    .map_err(|error| ServerError::Validation(error.to_string()))?;
    let request = build_asr_request_v2(
        artifacts.store(),
        AsrBuildInputV2 {
            ids: &PreparedAsrRequestIdsV2::fresh(),
            models: plan.models(),
            audio_path: params.audio_path,
            diarization: params.diarization,
            lang: worker_lang,
            backend: worker_mode.as_v2_backend(),
            extras: params.extras,
            decode_budget: params.decode_budget,
        },
    )
    .await
    .map_err(|error| {
        ServerError::Validation(format!(
            "failed to build worker protocol V2 ASR request: {error}"
        ))
    })?;

    let audio = if worker_mode.reads_provider_media() {
        use crate::worker::execute_result_v2::ModelLocality;
        match ModelLocality::of_asr(worker_mode.as_v2_backend()) {
            ModelLocality::Remote => AsrAudioObservation::HostedDecodeUnobserved,
            ModelLocality::Local => AsrAudioObservation::WorkerDecodeUnobserved,
        }
    } else {
        match params.audio_evidence.observe_pcm(&request).await? {
            Some(audio) => AsrAudioObservation::PreparedPcm { audio },
            None => AsrAudioObservation::NotCollected,
        }
    };

    let route = pool.gpu_route(params.gpu, GpuTask::Asr, worker_lang.clone())?;
    let response = pool
        .dispatch_routed_v2(&route, &request)
        .await
        .map_err(ServerError::Worker)?;

    // The pin stays in scope across the dispatch on purpose: it is the half
    // this side is entitled to assert, and the admission inside the parse
    // compares it with the half the worker reported.
    let response =
        parse_asr_response_v2(&response, fallback_lang, &plan, worker_mode.as_v2_backend())?;
    Ok(InferredAsr { response, audio })
}

/// Call the live V2 Python worker path for dedicated speaker diarization on a
/// single audio file.
async fn infer_speaker(
    pool: &WorkerPool,
    route: &GpuRoute,
    run: VerifiedSpeakerEvidenceRun,
    policy: AudioEvidencePolicy,
) -> Result<SpeakerInferenceReply, ServerError> {
    let (source_bytes, backend, speakers) = run.into_worker_input();
    let artifacts = PreparedArtifactRuntimeV2::new("speaker_v2").map_err(|error| {
        ServerError::Validation(format!(
            "failed to create speaker V2 artifact runtime: {error}"
        ))
    })?;
    let request = build_speaker_request_v2(
        artifacts.store(),
        SpeakerBuildInputV2 {
            ids: &PreparedSpeakerRequestIdsV2::fresh(),
            audio: SpeakerAudioBuildSourceV2::Bytes(source_bytes),
            backend,
            speakers,
        },
    )
    .await
    .map_err(|error| {
        ServerError::Validation(format!(
            "failed to build worker protocol V2 speaker request: {error}"
        ))
    })?;

    let prepared_pcm = policy.observe_pcm(&request).await?;
    let response = pool
        .dispatch_routed_v2(route, &request)
        .await
        .map_err(ServerError::Worker)?;

    SpeakerInferenceReply::admit(response, prepared_pcm).map_err(|error| {
        speaker_parse_failure_to_server_error(
            error,
            crate::worker::execute_result_v2::ModelLocality::of_speaker(backend),
        )
    })
}

/// Route a speaker V2 parse failure to its category, instead of collapsing
/// every failure into `ServerError::Validation`.
///
/// A worker-reported PROTOCOL failure keeps the category its
/// [`ProtocolErrorCodeV2`] names, through the one exhaustive mapping
/// ([`ExecuteFailureRead::into_server_error`](crate::worker::execute_result_v2::ExecuteFailureRead::into_server_error)):
/// a Hugging Face Hub access denial is `ModelAccessDenied`, an exhausted
/// provider quota is `ProviderQuotaExhausted`, a runtime failure is a worker
/// response. A success whose payload is not a speaker result is the worker
/// breaking the protocol. None of these is `Validation`, which describes a
/// refused CLIENT input (the dashboard labels it "Input Refused").
fn speaker_parse_failure_to_server_error(
    error: SpeakerResultParseError,
    locality: crate::worker::execute_result_v2::ModelLocality,
) -> ServerError {
    match error {
        SpeakerResultParseError::Protocol(failure) => {
            failure.into_server_error(locality, crate::error::BilledProduct::NotNamed)
        }
        SpeakerResultParseError::UnexpectedPayload(message) => {
            ServerError::Worker(crate::worker::error::WorkerError::Protocol(format!(
                "speaker V2 response was not a speaker result: {message}"
            )))
        }
    }
}

/// Production implementation of the typed speaker-evidence service boundary.
pub struct SpeakerWorkerInference<'a> {
    pool: &'a WorkerPool,
    route: GpuRoute,
    policy: AudioEvidencePolicy,
}

impl<'a> SpeakerWorkerInference<'a> {
    pub(crate) const fn new(
        pool: &'a WorkerPool,
        route: GpuRoute,
        policy: AudioEvidencePolicy,
    ) -> Self {
        Self {
            pool,
            route,
            policy,
        }
    }
}

#[async_trait::async_trait]
impl SpeakerEvidenceInference for SpeakerWorkerInference<'_> {
    async fn infer(
        &self,
        run: VerifiedSpeakerEvidenceRun,
    ) -> Result<SpeakerInferenceReply, ServerError> {
        infer_speaker(self.pool, &self.route, run, self.policy).await
    }
}

/// Complete semantic inputs for one live-or-replayed speaker-evidence run.
///
/// The optional speaker count is deliberate: standalone `diarize` supports
/// backend auto-detection, while `transcribe` always supplies a known count.
/// Keeping that distinction typed prevents the cache from conflating an
/// auto-detected result with a request for an arbitrary sentinel count.
pub struct SpeakerEvidenceRunParams<'a> {
    pub audio_path: &'a Path,
    pub backend: SpeakerBackendV2,
    pub speakers: batchalign_types::worker_v2::SpeakerCountV2,
    pub cache_policy: CachePolicy,
    pub(crate) audio_evidence: AudioEvidencePolicy,
}

/// Validated speaker evidence together with the exact request identity that
/// produced (or replayed) it.
///
/// Consumers cannot obtain segments without going through the shared
/// cache-or-infer state machine, and cannot log a cache key from a different
/// request by accident.
pub struct ResolvedSpeakerEvidence {
    resolution: SpeakerEvidenceResolution,
    /// The request that produced `resolution`, kept so its provider turns
    /// are read back from exactly this request's raw row. Holds keys and a
    /// path, no audio.
    request: SpeakerEvidenceRequest,
}

impl ResolvedSpeakerEvidence {
    pub(crate) const fn cache_key(&self) -> &CacheKey {
        self.resolution.cache_key()
    }

    pub(crate) const fn source(&self) -> SpeakerEvidenceSource {
        self.resolution.source()
    }

    pub(crate) fn segments(&self) -> &[SpeakerSegmentV2] {
        self.resolution.segments()
    }

    pub(crate) fn trace(&self) -> SpeakerEvidenceTrace {
        self.resolution.trace(SpeakerProjectionRevision::SegmentsV1)
    }

    pub(crate) fn into_segments(self) -> Vec<SpeakerSegmentV2> {
        self.resolution.into_segments()
    }

    /// Write the hosted provider's own turns behind this evidence as
    /// `<stem>_speaker_provider_turns.json` (see
    /// [`SpeakerEvidenceRequest::provider_turns`]). Does nothing, and reads
    /// nothing, when `dumper` has no directory; writes nothing for a local
    /// backend, which has no provider. Shared by transcribe and diarize so
    /// both write the same file for the same evidence.
    pub(crate) async fn dump_provider_turns(
        &self,
        dumper: &crate::runner::debug_dumper::DebugDumper,
        cache: &UtteranceCache,
        evidence_identity: &str,
    ) -> Result<(), ServerError> {
        if !dumper.is_enabled() {
            return Ok(());
        }
        let retained = |error: String| {
            ServerError::Persistence(format!(
                "could not retain requested speaker provider turns for {evidence_identity}: {error}"
            ))
        };
        match self
            .request
            .provider_turns(cache, self.resolution.hosted_job())
            .await
            .map_err(|error| retained(error.to_string()))?
        {
            super::SpeakerProviderTurnsOutcome::Hosted(turns) => {
                dumper
                    .dump_speaker_provider_turns(evidence_identity, &turns)
                    .map_err(|error| retained(error.to_string()))?;
            }
            super::SpeakerProviderTurnsOutcome::NoProvider => {}
        }
        Ok(())
    }
}

/// Resolve speaker evidence through one production operation shared by
/// integrated transcription and standalone diarization.
pub async fn resolve_speaker_evidence_for_audio(
    pool: &WorkerPool,
    cache: &UtteranceCache,
    gpu: &GpuModelPlan,
    worker_lang: WorkerLanguage,
    params: SpeakerEvidenceRunParams<'_>,
) -> Result<ResolvedSpeakerEvidence, ServerError> {
    let model_revision = SpeakerEvidenceModelRevision::for_backend(params.backend);
    let request = SpeakerEvidenceRequest::from_audio(
        params.audio_path,
        params.backend,
        params.speakers,
        &model_revision,
    )
    .await
    .map_err(|error| ServerError::Persistence(error.to_string()))?;
    let route = pool.gpu_route(gpu, GpuTask::Speaker, worker_lang)?;
    let inference = SpeakerWorkerInference::new(pool, route, params.audio_evidence);
    let resolution = resolve_speaker_evidence(&request, cache, params.cache_policy, &inference)
        .await
        .map_err(speaker_resolution_error_to_server_error)?;
    Ok(ResolvedSpeakerEvidence {
        resolution,
        request,
    })
}

fn speaker_resolution_error_to_server_error(error: SpeakerEvidenceResolutionError) -> ServerError {
    match error {
        SpeakerEvidenceResolutionError::Evidence(
            super::SpeakerEvidenceCacheError::RequiredEvidenceMissing(cache_key),
        ) => ServerError::RequiredEvidenceUnavailable(MissingRequiredEvidence::Speaker(
            MissingSpeakerEvidence::new(cache_key),
        )),
        SpeakerEvidenceResolutionError::Evidence(error) => {
            ServerError::Persistence(error.to_string())
        }
        SpeakerEvidenceResolutionError::Inference(error) => error,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::types::worker_v2::ProtocolErrorCodeV2;
    use std::path::Path;

    fn protocol_failure(code: ProtocolErrorCodeV2, message: &str) -> SpeakerResultParseError {
        SpeakerResultParseError::Protocol(
            crate::worker::execute_result_v2::require_success_result(
                &crate::types::worker_v2::ExecuteResponseV2::failure(
                    crate::types::worker_v2::WorkerRequestIdV2::from("declared-speaker-failure"),
                    code,
                    message.to_owned(),
                    crate::api::NonNegativeSeconds::ZERO,
                ),
                "speaker",
            )
            .expect_err("declared failed outcome"),
        )
    }

    /// RED FIRST: every protocol code but a Hub denial fell into a catch-all
    /// `Validation` ("Input Refused"), so a future pyannoteAI quota refusal
    /// or a provider's runtime failure read as bad client input. Each code
    /// now has its own category, and none of them, nor a shape mismatch, is
    /// `Validation`. (The cases are a remote provider's, pyannoteAI's.)
    /// Guards: speaker failure codes and shape refusals retain their exact scheduler categories.
    /// Kind: policy
    /// Not a type: failure code to category mapping is a semantic policy across the speaker adapter and scheduler.
    /// State: actual outcome readers admit typed failure fixtures with synthetic
    /// messages and no model, credential, process or filesystem effects.
    /// Concurrency: none
    #[test]
    fn no_speaker_protocol_failure_or_shape_mismatch_is_validation() {
        use crate::runner::util::classify_server_error;
        use crate::scheduling::FailureCategory;
        use crate::worker::execute_result_v2::ModelLocality;
        let cases = [
            (
                ProtocolErrorCodeV2::ProviderQuotaExhausted,
                FailureCategory::ProviderQuotaExhausted,
            ),
            (
                ProtocolErrorCodeV2::RuntimeFailure,
                FailureCategory::ProviderTransient,
            ),
            (
                ProtocolErrorCodeV2::ModelUnavailable,
                FailureCategory::WorkerBootstrap,
            ),
            (
                ProtocolErrorCodeV2::InvalidPayload,
                FailureCategory::WorkerProtocol,
            ),
            (
                ProtocolErrorCodeV2::ModelAccessDenied,
                FailureCategory::ModelAccessDenied,
            ),
        ];
        for (code, category) in cases {
            let mapped = speaker_parse_failure_to_server_error(
                protocol_failure(code, "boom"),
                ModelLocality::Remote,
            );
            assert_eq!(classify_server_error(&mapped), category, "{code:?}");
        }
        let shape_mismatch =
            SpeakerResultParseError::UnexpectedPayload("wrong payload kind".to_owned());
        assert_eq!(
            classify_server_error(&speaker_parse_failure_to_server_error(
                shape_mismatch,
                ModelLocality::Remote
            )),
            FailureCategory::WorkerProtocol
        );
    }

    /// Local and remote runtime failures both receive bounded retries, but
    /// the local failure must not be described as a transient remote outage.
    /// Guards: local model runtime failures preserve their local category and bounded retry behavior.
    /// Kind: policy
    /// Not a type: backend locality and retry budget decisions remain semantic policy choices after outcome admission.
    /// State: none
    /// Concurrency: none
    #[test]
    fn a_local_model_runtime_failure_retries_with_its_own_category() {
        use crate::runner::util::classify_server_error;
        use crate::types::worker_v2::SpeakerBackendV2;
        use crate::worker::execute_result_v2::ModelLocality;
        let local = speaker_parse_failure_to_server_error(
            protocol_failure(ProtocolErrorCodeV2::RuntimeFailure, "CUDA kernel failed"),
            ModelLocality::of_speaker(SpeakerBackendV2::Pyannote),
        );
        let category = classify_server_error(&local);
        assert_eq!(category, crate::scheduling::FailureCategory::LocalRuntime);
        let policy = crate::scheduling::RetryPolicy::default();
        assert!(matches!(
            policy.after_failure(1, category),
            crate::scheduling::NextAttempt::RetryAfter(_)
        ));
        assert_eq!(
            policy.after_failure(policy.max_attempts, category),
            crate::scheduling::NextAttempt::Stop(crate::scheduling::StopReason::BudgetSpent)
        );
        let remote = speaker_parse_failure_to_server_error(
            protocol_failure(ProtocolErrorCodeV2::RuntimeFailure, "upstream 503"),
            ModelLocality::of_speaker(SpeakerBackendV2::PyannoteAiPrecision3),
        );
        assert!(
            ((classify_server_error(&remote)).retryability()
                == crate::types::scheduling::Retryability::Retryable)
        );
    }

    /// `Auto` is ACCEPTED on the native whisper-rs path (whisper.cpp's
    /// own detection runs; 2026-07-28 "fully supported and default"). A
    /// failure on this dispatch must therefore come from infrastructure
    /// (here: a nonexistent audio file, or model resolution on a cold
    /// cache), and it must surface as the 500-class `WhisperEngine`
    /// variant, never as `Validation`: infra failures may not be
    /// reported to clients as bad input.
    /// Guards: An explicitly supplied native Whisper model path takes precedence.
    /// Kind: policy
    /// Not a type: Operator override precedence is a semantic rule over runtime path inputs.
    /// State: Pure extras and model config parsing with no downloaded model or path access.
    /// Concurrency: none
    #[test]
    fn whisper_rs_model_extra_takes_precedence() {
        let mut extras = std::collections::BTreeMap::new();
        extras.insert(
            WHISPER_RS_MODEL_EXTRA.to_string(),
            "/per/job/model.bin".to_string(),
        );
        let cfg = whisper_rs_config_from(&extras).expect("explicit path always resolves");
        assert_eq!(
            cfg.model_path,
            std::path::PathBuf::from("/per/job/model.bin")
        );
    }

    /// Guards: The speaker cache precondition reaches the server with its typed missing key.
    /// Kind: policy
    /// Not a type: The scheduler adapter can choose the wrong refusal category or rebind its key.
    /// State: Pure typed missing-evidence fixture exercises server error mapping.
    /// Concurrency: none
    #[test]
    fn required_speaker_evidence_maps_to_typed_precondition_refusal() {
        let key = CacheKey::from_content("speaker evidence identity");
        let error = SpeakerEvidenceResolutionError::Evidence(
            crate::transcribe::SpeakerEvidenceCacheError::RequiredEvidenceMissing(key.clone()),
        );

        let mapped = speaker_resolution_error_to_server_error(error);
        let ServerError::RequiredEvidenceUnavailable(MissingRequiredEvidence::Speaker(missing)) =
            mapped
        else {
            panic!("required speaker evidence must not become a persistence error");
        };
        assert_eq!(missing.cache_key(), &key);
    }

    /// Guards: Automatic language reaches native Whisper and infrastructure failures retain infrastructure classification.
    /// Kind: policy
    /// Not a type: The language-routing and error classification rules are semantic choices across dispatch.
    /// State: Pure dispatch inputs and synthetic native failure categories exercise their mappings.
    /// Concurrency: none
    #[tokio::test]
    async fn whisper_rs_dispatch_accepts_auto_and_types_infra_failures() {
        let extras = std::collections::BTreeMap::new();
        let err = infer_whisper_rs_asr(
            Path::new("/nonexistent.wav"),
            &SingleAsrLanguage::Detect,
            &extras,
            AudioEvidencePolicy::Skip,
        )
        .await
        .expect_err("a nonexistent audio file must fail");
        assert!(
            matches!(err, ServerError::WhisperEngine(_)),
            "expected a WhisperEngine (infrastructure) error, got {err:?}"
        );
    }
}
