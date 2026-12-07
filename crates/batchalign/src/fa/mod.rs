//! Server-side forced alignment orchestrator.
//!
//! Owns the full CHAT lifecycle for FA jobs:
//! parse → group → cache check → infer (audio chunks) → DP-align → inject →
//! postprocess → %wor → monotonicity/E704 → serialize.
//!
//! # Call path
//!
//! `batchalign-cli`/API submission
//! → `runner::dispatch_fa_infer`
//! → [`run_fa_from_ast`]
//! → `crate::chat_ops::fa::{group_utterances, parse_fa_response, apply_fa_results}`
//! → FA worker transport adapter
//! → validation + serialization.
//!
//! # Key differences from morphosyntax/utseg/translate/coref
//!
//! - **Per-file, not cross-file**: Each file has its own audio, so no cross-file batching.
//! - **Multiple groups per file**: Utterances are grouped by time window; each group is one
//!   infer item, except an over-budget utterance split at UTR word anchors, which is one group
//!   executed as one infer item per piece (see `units`).
//! - **Audio access**: Workers need the audio file path and time range, not just text.
//! - **DP alignment in Rust**: Model output is aligned to transcript words via Hirschberg.
//!
//! # Invariants for contributors
//!
//! - FA worker timestamps are chunk-relative; `parse_fa_response` must convert
//!   them to file-absolute ms through `FaWindow::to_file`.
//! - `apply_fa_results` ordering is load-bearing:
//!   inject → postprocess → utterance bullet update → `%wor` generation
//!   → monotonicity (E362) → same-speaker overlap enforcement (E704).
//! - Cache keys must include audio identity, time window, text, timing mode
//!   and engine; changing dimensions changes cache compatibility. They are per
//!   REQUEST (dispatch unit), so a single group keys exactly as it always did
//!   and each piece of an anchored group keys its own words and window.

mod cache_storage;
mod completion;
pub(crate) use completion::{DurableFaTimingCensus, FinalUntimedSlots};
mod input;
mod preparation;
mod publication;
pub(crate) use publication::{AdmittedFaResult, AlignedOutput, RetainedFaOutput};
mod raw_evidence;
mod supplied_retry;
mod transport;
mod units;

#[cfg(test)]
mod partial_partition_tests;
#[cfg(test)]
pub(crate) use input::read_fa_source;
pub(crate) use input::{
    ActiveAlignment, AlignRoute, FaWorkingDocument, NoRecordingRoute, OutstandingTiming,
    PendingAlignRecording, ReadyAlignment, RealignmentRequest, read_fa_source_named,
};
use input::{CompleteWor, FaAdmission};

use crate::cache::tasks::{FORCED_ALIGNMENT, FORCED_ALIGNMENT_RAW_EVIDENCE};
use crate::chat_ops::CacheKey;
use crate::chat_ops::fa::{
    BulletRepairPolicy, WordTiming, expand_bullets_for_edge_fillers, finalize_without_injection,
    projection_without_injection_with_touched, rescue_narrow_bullets,
    strip_wor_from_monotonicity_stripped_utterances,
};
use crate::engine_reports::FaCacheNamespace;
use crate::params::{AudioContext, FaParams};
use crate::pipeline::PipelineServices;
use crate::pipeline::post_validate::PostValidated;
use batchalign_transform::parse::is_ca;
use tracing::info;

use crate::chat_ops::fa::Grouping;
use crate::error::ServerError;
use crate::runner::util::ProgressSender;
use crate::types::results::{FaExecutionEvidence, FaRecordingEvidence, FaResult, FaRunEvidence};
pub(crate) use units::ResolvedGroup;
use units::{FaDispatchInputs, resolve_group_timings};

/// What forced alignment runs with: the shared pool and cache, plus the
/// namespace every FA cache row and FA evidence envelope is written and
/// admitted under.
///
/// The namespace is the FA engine the selected worker reported, byte for byte,
/// so evidence cached by earlier runs stays admissible. It is a separate field
/// rather than a version on [`PipelineServices`] because it belongs to this
/// stage alone: the UTR pass that runs inside align shares the pool and cache
/// but caches under its own engine's namespace.
#[derive(Clone, Copy)]
pub(crate) struct FaServices<'a> {
    /// Worker pool and cache shared with every other stage.
    pub(crate) pipeline: PipelineServices<'a>,
    /// The FA engine the selected worker reported.
    pub(crate) cache_namespace: &'a FaCacheNamespace,
    /// The job's GPU model plan; FA requests and their fallbacks are routed by
    /// it, so they reach the worker the job's plan selected.
    pub(crate) gpu: &'a crate::worker::pool::GpuModelPlan,
    /// Opt-in diagnostic directory; only Whisper requests use it.
    pub(crate) attention_capture_dir: Option<&'a std::path::Path>,
    pub(crate) boundary_evidence: crate::chat_ops::fa::BoundaryEvidencePolicy,
    /// The cache as this file's recording may use it. FA rows are read and
    /// written only through it (`cache_storage`), and the UTR ASR lookup
    /// opens it, so an unidentified recording touches no identity-keyed row. Content-keyed caches (Rev.AI evidence) still use
    /// `pipeline.cache`, because their keys do not depend on the metadata.
    pub(crate) recording_cache: RecordingCache<'a>,
}

/// What utterance timing recovery's recognition runs with: the shared pool and
/// cache, the GPU plan that routes a worker-hosted recognizer, and the cache
/// as the recording's identity opens it.
///
/// A narrower set than [`FaServices`]: recognition never reads the FA engine's
/// cache namespace, so a caller that only recognizes (the transcript/recording
/// pairing check) needs no FA engine admission, and so loads no FA model.
#[derive(Clone, Copy)]
pub(crate) struct UtrServices<'a> {
    /// Worker pool and cache shared with every other stage.
    pub(crate) pipeline: PipelineServices<'a>,
    /// The GPU model plan a worker-hosted recognizer is routed by.
    pub(crate) gpu: &'a crate::worker::pool::GpuModelPlan,
    /// The cache as this recording may use it (see [`FaServices`]).
    pub(crate) recording_cache: RecordingCache<'a>,
}

impl<'a> UtrServices<'a> {
    /// The services for recognizing one recording: the cache is opened only
    /// as `identity` permits.
    pub(crate) fn for_recording(
        pipeline: PipelineServices<'a>,
        gpu: &'a crate::worker::pool::GpuModelPlan,
        identity: &crate::chat_ops::fa::RecordingIdentity,
    ) -> Self {
        Self {
            pipeline,
            gpu,
            recording_cache: RecordingCache::for_recording(pipeline.cache, identity),
        }
    }
}

impl<'a> FaServices<'a> {
    /// The part of these services timing recovery's recognition uses.
    pub(crate) const fn utr(&self) -> UtrServices<'a> {
        UtrServices {
            pipeline: self.pipeline,
            gpu: self.gpu,
            recording_cache: self.recording_cache,
        }
    }
}

#[cfg(test)]
impl<'a> FaServices<'a> {
    /// The services a test runs with: no attention capture, and the cache
    /// opened as a recording with a stable identity opens it.
    pub(crate) fn for_tests(
        pipeline: PipelineServices<'a>,
        cache_namespace: &'a FaCacheNamespace,
        gpu: &'a crate::worker::pool::GpuModelPlan,
    ) -> Self {
        Self {
            pipeline,
            cache_namespace,
            gpu,
            attention_capture_dir: None,
            boundary_evidence: crate::chat_ops::fa::BoundaryEvidencePolicy::Retain,
            recording_cache: RecordingCache::for_recording(
                pipeline.cache,
                &crate::chat_ops::fa::RecordingIdentity::stable_for_tests(),
            ),
        }
    }
}

/// The cache, opened for one recording only if it has a stable identity.
///
/// The field is private, so the only way to open the cache for identity-keyed
/// rows is [`Self::for_recording`], from the [`RecordingIdentity`] decided at
/// media resolution.
#[derive(Clone, Copy)]
pub(crate) struct RecordingCache<'a>(RecordingCacheAccess<'a>);

#[derive(Clone, Copy)]
enum RecordingCacheAccess<'a> {
    Keyed(&'a crate::cache::UtteranceCache),
    Withheld,
}

impl<'a> RecordingCache<'a> {
    /// The cache as `identity`'s rows may use it.
    pub(crate) fn for_recording(
        cache: &'a crate::cache::UtteranceCache,
        identity: &crate::chat_ops::fa::RecordingIdentity,
    ) -> Self {
        use crate::chat_ops::fa::RecordingIdentityView;
        Self(match identity.view() {
            RecordingIdentityView::Stable(_) => RecordingCacheAccess::Keyed(cache),
            RecordingIdentityView::Unidentified(_) => RecordingCacheAccess::Withheld,
        })
    }

    /// The cache, when this recording's rows may be read and written.
    pub(crate) const fn keyed(self) -> Option<&'a crate::cache::UtteranceCache> {
        match self.0 {
            RecordingCacheAccess::Keyed(cache) => Some(cache),
            RecordingCacheAccess::Withheld => None,
        }
    }
}

mod attention_capture;

/// Source admission carried only by the owning active working document.
/// Every processed output nevertheless requires complete construction
/// admission in finish; the caller cannot choose its output validity level.
/// A no-op instead consumes strict, source-bound unchanged-byte admission.
impl FaAdmission {
    /// Return an unchanged, strictly admitted source.
    /// The source owns its exact bytes and model; neither a caller-selected
    /// validity level nor an independently supplied model can grant permission.
    pub(super) fn pass_through(
        source: batchalign_transform::AdmittedSourceChat<'_>,
        gap_healing: crate::chat_ops::fa::WordGapHealing,
        engine: &str,
    ) -> AdmittedFaResult {
        AdmittedFaResult::preserve(
            source,
            FaRunEvidence::from_execution(gap_healing, engine, FaExecutionEvidence::TranscriptOnly),
        )
    }

    /// Gate a finished FA result and hand back the value the caller returns.
    ///
    /// Timing completeness is a fact about the result, never a reason to
    /// discard it: a result whose words are not all timed is admitted as
    /// a partial result, written with the timing it has and diagnosed with
    /// the account of every missing word. Only an output that fails CHAT admission,
    /// a changed lexical structure, or an unfulfilled source timing obligation
    /// refuses the file.
    ///
    /// Fail-closed: a file whose aligned output fails the gate fails THIS file
    /// (`OutputAdmission` classifies as `FailureCategory::System`),
    /// so `finalize_success` never runs and nothing is written. A refusal is
    /// therefore reported through the file's failure rather than through a
    /// trace nobody would read, which is why an `FaResult` carries no
    /// violations at all: the wire format's field is filled in, empty, where
    /// the trace is built.
    ///
    /// The gate's PROOF is kept, not dropped. It used to be discarded and the
    /// dispatch seam re-serialized `output.to_chat_string()` afterwards, so
    /// the L2-gated bytes were never the bytes written; the writer then
    /// manufactured a second, weaker proof of its own over text this one had
    /// never seen.
    /// It consumes this attempt's admission. Retry attempts clone the working
    /// state's obligation; each finished result still requires its own complete
    /// output proof. This token alone does not prove input/output identity.
    ///
    /// It takes the DRAFT: the media/timing transition runs here, against
    /// the declaration this source was admitted with, and nowhere else.
    pub(super) fn finish(
        self,
        draft: FaResult<talkbank_model::ChatFileEdit>,
    ) -> Result<AdmittedFaResult, ServerError> {
        let result = self.reconcile_output(draft)?;
        self.require_output_timing(result.output.as_chat_file())?;
        let result = completion::WritableFaResult::gate(result)?;
        let completion = self.complete_result(result)?;
        if let completion::FaCompletion::Partial(partial) = &completion {
            tracing::warn!(account = %partial.account(), "forced alignment left words untimed; writing the partial result");
        }
        if let Some(exclusions) = completion.exclusions() {
            tracing::info!(%exclusions, "forced alignment left utterances out by design");
        }
        Ok(AdmittedFaResult::applied(completion, self.discharge()))
    }
}

/// Name the cause of an output refusal when it is a kept bullet on an
/// utterance not in the recording.
///
/// Under `--main-bullets keep` or `exact` such a bullet is written back
/// exactly as given, but it is never an anchor: nothing ordered the timing
/// aligned around it against it. If it then conflicts with that timing
/// (start order, or a same-speaker overlap), the output fails its gate. The
/// gate is the judge: the output is judged again without those bullets, and
/// only if THAT passes is the refusal theirs, reported as the input-and-policy
/// conflict it is, with the remedy, instead of as an internal fault.
fn explain_gate_refusal(
    output: &crate::chat_ops::ChatFile,
    failure: crate::pipeline::post_validate::PostValidationFailure,
) -> ServerError {
    let mut without = output.clone();
    let mut utterances = Vec::new();
    let mut ordinal = 0;
    for line in without.lines_mut() {
        if let talkbank_model::model::Line::Utterance(utterance) = line {
            ordinal += 1;
            match crate::chat_ops::fa::RecordingPresence::of(utterance) {
                crate::chat_ops::fa::RecordingPresence::InRecording => {}
                crate::chat_ops::fa::RecordingPresence::NotInRecording(_) => {
                    if utterance.edit_tiers().main.content.bullet.take().is_some() {
                        utterances.push(ordinal);
                    }
                }
            }
        }
    }
    if utterances.is_empty()
        || PostValidated::gate_owned(without, crate::api::ReleasedCommand::Align).is_err()
    {
        return failure.into_server_error();
    }
    ServerError::KeptOffRecordBulletConflict { utterances }
}

const FA_DERIVED_EVIDENCE_SCHEMA_VERSION: u8 = 2;
const FA_DERIVED_EVIDENCE_WITH_DECODE_LIMIT: u8 = 3;

/// Persisted local timing projection with the request facts needed for replay.
///
/// The old cache stored a bare timing vector. It could not prove whether the
/// vector came from the requested engine or an unversioned fallback, so this
/// envelope deliberately invalidates that legacy shape.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VersionedCachedFaTimings {
    schema_version: u8,
    requested_engine: crate::types::engines::FaEngineName,
    request_engine_version: crate::api::ReportedEngineName,
    expected_words: usize,
    cache_key: CacheKey,
    timings: Vec<Option<WordTiming>>,
}

#[derive(Debug, thiserror::Error)]
enum FaDerivedEvidenceError {
    #[error("forced-alignment derived evidence JSON is invalid: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("unsupported forced-alignment derived evidence schema version {0}")]
    SchemaVersion(u8),
    #[error("derived evidence requested {cached:?}, not current engine {current:?}")]
    EngineDrift {
        cached: crate::types::engines::FaEngineName,
        current: crate::types::engines::FaEngineName,
    },
    #[error("derived evidence worker version {cached} does not match current version {current}")]
    EngineVersionDrift {
        cached: crate::api::ReportedEngineName,
        current: crate::api::ReportedEngineName,
    },
    #[error("derived evidence belongs to a different semantic cache key")]
    CacheKeyDrift,
    #[error("derived evidence expected {cached} words, not current cardinality {current}")]
    ExpectedWordsDrift { cached: usize, current: usize },
    #[error("derived evidence contains {actual} timings for {expected} request words")]
    WordCardinality { expected: usize, actual: usize },
}

/// Cached timings whose envelope names the current request: engine, worker
/// version, cache key and word count. Geometry admission still has to bind
/// these timings before they can stand in for preparation.
#[derive(Debug)]
struct AdmittedCachedFaTimings(Vec<Option<WordTiming>>);

impl AdmittedCachedFaTimings {
    fn encode_from_raw(
        timings: Vec<Option<WordTiming>>,
        raw: &raw_evidence::ReplayableFaRawEvidence,
    ) -> Result<serde_json::Value, FaDerivedEvidenceError> {
        let expected_words = raw.expected_words().get();
        if timings.len() != expected_words {
            return Err(FaDerivedEvidenceError::WordCardinality {
                expected: expected_words,
                actual: timings.len(),
            });
        }
        Ok(serde_json::to_value(VersionedCachedFaTimings {
            schema_version: if raw.has_decoded_terminal_limit() {
                FA_DERIVED_EVIDENCE_WITH_DECODE_LIMIT
            } else {
                FA_DERIVED_EVIDENCE_SCHEMA_VERSION
            },
            requested_engine: raw.requested_engine(),
            request_engine_version: raw.request_engine_version().name().clone(),
            expected_words,
            cache_key: raw.cache_key().clone(),
            timings,
        })?)
    }

    fn decode(
        value: serde_json::Value,
        requested_engine: crate::types::engines::FaEngineName,
        cache_namespace: &FaCacheNamespace,
        expected_words: usize,
        cache_key: &CacheKey,
    ) -> Result<Self, FaDerivedEvidenceError> {
        let cached: VersionedCachedFaTimings = serde_json::from_value(value)?;
        // Schema 1's onset-only terminal assumption could escape its request.
        // Direct interval evidence is unchanged. Raw model evidence keeps its
        // identity and is always replayed through the current parser first.
        let supported = match cached.schema_version {
            1 => cached.requested_engine == crate::types::engines::FaEngineName::Wave2Vec,
            FA_DERIVED_EVIDENCE_SCHEMA_VERSION => true,
            FA_DERIVED_EVIDENCE_WITH_DECODE_LIMIT => {
                cached.requested_engine.timing_resolution()
                    == crate::types::engines::FaTimingResolution::TokenOnsets
            }
            _ => false,
        };
        if !supported {
            return Err(FaDerivedEvidenceError::SchemaVersion(cached.schema_version));
        }
        if cached.requested_engine != requested_engine {
            return Err(FaDerivedEvidenceError::EngineDrift {
                cached: cached.requested_engine,
                current: requested_engine,
            });
        }
        if &cached.request_engine_version != cache_namespace.name() {
            return Err(FaDerivedEvidenceError::EngineVersionDrift {
                cached: cached.request_engine_version,
                current: cache_namespace.name().clone(),
            });
        }
        if &cached.cache_key != cache_key {
            return Err(FaDerivedEvidenceError::CacheKeyDrift);
        }
        if cached.expected_words != expected_words {
            return Err(FaDerivedEvidenceError::ExpectedWordsDrift {
                cached: cached.expected_words,
                current: expected_words,
            });
        }
        // The subsequent cache admission binds these values to the request.
        Ok(Self(cached.timings))
    }

    fn into_timings(self) -> Vec<Option<WordTiming>> {
        self.0
    }
}

/// Which key a candidate row was read from.
#[derive(Clone, Copy)]
enum StoredUnder<'k> {
    /// The request's current key.
    Current,
    /// The same request's key under the recording's earlier identity
    /// ([`crate::chat_ops::fa::RecordingKey`]).
    Carried(crate::chat_ops::fa::CarriedKey<'k>),
}

/// Re-admit immutable FA worker evidence for one request, read from the key
/// `under` names; a carried row comes back under the request's current key.
fn admit_cached_raw_evidence(
    value: serde_json::Value,
    engine: crate::types::engines::FaEngineName,
    cache_namespace: &FaCacheNamespace,
    request: crate::chat_ops::fa::GroupUnit<'_>,
    key: &crate::chat_ops::CacheKey,
    under: StoredUnder<'_>,
) -> Result<raw_evidence::ReplayableFaRawEvidence, ServerError> {
    let words = raw_evidence::ExpectedFaWords::new(request.words().len());
    match under {
        StoredUnder::Current => raw_evidence::ReplayableFaRawEvidence::decode(
            value,
            engine,
            cache_namespace,
            words,
            key,
        ),
        StoredUnder::Carried(carried) => raw_evidence::ReplayableFaRawEvidence::decode_carried(
            value,
            engine,
            cache_namespace,
            words,
            carried,
        ),
    }
    .map_err(|error| {
        ServerError::Validation(format!(
            "cached raw FA evidence for {key:?} was refused: {error}"
        ))
    })
}

/// A cache layer whose value was present but could not be admitted.
#[derive(Debug)]
struct RefusedFaCacheLayer {
    layer: &'static str,
    error: String,
}

/// Result of checking both cache layers for one current FA request.
struct FaCacheResolution {
    admitted: Option<units::AdmittedCacheAnswer>,
    refusals: Vec<RefusedFaCacheLayer>,
    /// Raw evidence admitted from the recording's earlier identity and now
    /// held under the current key, with its replayed timings: what the caller
    /// writes forward so the next lookup finds it directly.
    carried_forward: Option<CarriedFaEvidence>,
}

/// Evidence carried from the recording's earlier identity, ready to store
/// under the request's current key.
pub(super) struct CarriedFaEvidence {
    timings: Vec<Option<WordTiming>>,
    raw: raw_evidence::ReplayableFaRawEvidence,
}

impl CarriedFaEvidence {
    /// Write both layers under the current key. Best effort, as every FA
    /// cache write is: on failure this run's timings stand and the next run
    /// carries the row again.
    pub(super) async fn store(self, recording_cache: RecordingCache<'_>) {
        cache_storage::store_unit_evidence(recording_cache, &self.timings, self.raw).await;
    }
}

/// Capability binding one current FA request to the exact facts against
/// which both cache layers must be admitted.
///
/// The unit carries its own key, words and window, so raw and derived
/// candidates are admitted against one request.
struct FaCacheUnitAdmission<'a> {
    request: units::ScopedFaRequest<'a>,
    engine: crate::types::engines::FaEngineName,
    cache_namespace: &'a FaCacheNamespace,
}

impl<'a> FaCacheUnitAdmission<'a> {
    fn new(
        request: units::ScopedFaRequest<'a>,
        engine: crate::types::engines::FaEngineName,
        cache_namespace: &'a FaCacheNamespace,
    ) -> Self {
        Self {
            request,
            engine,
            cache_namespace,
        }
    }

    /// Admit the raw layer, else the derived one, read from the key `under`
    /// names. A raw row read from the earlier identity is also returned for
    /// writing forward; a derived-only one is replayed but not written, since
    /// a derived row is only ever stored beside the raw evidence it projects.
    fn resolve(
        &self,
        raw_value: Option<&serde_json::Value>,
        derived_value: Option<&serde_json::Value>,
        under: StoredUnder<'_>,
    ) -> FaCacheResolution {
        use units::{AdmittedCacheAnswer, CacheEvidenceLayer};

        let key = self.request.scope().key();
        let mut refusals = Vec::new();
        if let Some(value) = raw_value {
            let raw = admit_cached_raw_evidence(
                value.clone(),
                self.engine,
                self.cache_namespace,
                self.request.input(),
                key,
                under,
            )
            .and_then(|evidence| {
                let carried = match under {
                    StoredUnder::Current => None,
                    StoredUnder::Carried(_) => Some(evidence.clone()),
                };
                transport::replay_input_evidence(evidence, self.request.input())
                    .map(|replayed| (replayed.into_timings(), carried))
            })
            .map_err(|error| error.to_string())
            .and_then(|(timings, carried)| {
                let carried_forward = carried.map(|raw| CarriedFaEvidence {
                    timings: timings.clone(),
                    raw,
                });
                AdmittedCacheAnswer::bind(&self.request, timings, CacheEvidenceLayer::Raw)
                    .map(|admitted| (admitted, carried_forward))
                    .map_err(|error| error.to_string())
            });
            match raw {
                Ok((admitted, carried_forward)) => {
                    return FaCacheResolution {
                        admitted: Some(admitted),
                        refusals,
                        carried_forward,
                    };
                }
                Err(error) => refusals.push(RefusedFaCacheLayer {
                    layer: FORCED_ALIGNMENT_RAW_EVIDENCE.name().as_str(),
                    error,
                }),
            }
        }

        if let Some(value) = derived_value {
            let stored_under = match under {
                StoredUnder::Current => key,
                StoredUnder::Carried(carried) => carried.stored(),
            };
            let derived = AdmittedCachedFaTimings::decode(
                value.clone(),
                self.engine,
                self.cache_namespace,
                self.request.input().words().len(),
                stored_under,
            )
            .map_err(|error| error.to_string())
            .and_then(|timings| {
                AdmittedCacheAnswer::bind(
                    &self.request,
                    timings.into_timings(),
                    CacheEvidenceLayer::Derived,
                )
                .map_err(|error| error.to_string())
            });
            match derived {
                Ok(admitted) => {
                    return FaCacheResolution {
                        admitted: Some(admitted),
                        refusals,
                        carried_forward: None,
                    };
                }
                Err(error) => refusals.push(RefusedFaCacheLayer {
                    layer: FORCED_ALIGNMENT.name().as_str(),
                    error,
                }),
            }
        }
        FaCacheResolution {
            admitted: None,
            refusals,
            carried_forward: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-file FA processing
// ---------------------------------------------------------------------------

/// An attempt produced only by the source-admitted working document.
///
/// Production decides the route at admission (`AlignRoute::decide`) and hands
/// each entry point the attempt type it takes; tests still read a working
/// document's attempt this way to reach an active input directly.
#[cfg(test)]
#[expect(
    clippy::large_enum_variant,
    reason = "test-only route avoids boxing active fixtures"
)]
pub(crate) enum FaInputDocument<'a> {
    /// A declared no-op; tests only ask whether the fixture is one.
    Preserved,
    Active(ActiveFaInput<'a>),
}

/// Active attempt: the producer's admission travels with its mutation target.
/// There is no free constructor accepting unrelated model and parse evidence.
pub(crate) struct ActiveFaInput<'a> {
    chat_file: crate::chat_ops::fa::SourceBoundDocument,
    admission: FaAdmission,
    /// The run's main-bullet policy, bound to the input's bullets at the same
    /// parse so recovery evidence cannot become an original-bullet authority
    /// (see `chat_ops::fa::main_bullets`).
    main_bullets: crate::chat_ops::fa::MainBulletAuthority,
    /// Word anchors the UTR pre-pass observed on THIS model's words, or
    /// [`crate::chat_ops::fa::AnchorIndex::not_observed`] when it did not run.
    /// Carried with the model rather than beside it because they describe its
    /// words: grouping cuts an over-budget utterance only where they say a
    /// word was heard ending. Borrowed: every attempt at the file reads the
    /// same anchors.
    anchors: &'a crate::chat_ops::fa::AnchorIndex,
    recovery: &'a crate::provenance::UtrContribution,
    submitted_wor: input::AttemptSubmittedWor<'a>,
}

/// Lower a kept-bullet failure to the error that fails this file.
///
/// Every variant is an internal invariant failure (a kept bullet did not
/// hold, or could not be attributed), so the file fails rather than being
/// written with a moved bullet.
pub(super) fn kept_bullets_failed(error: crate::chat_ops::fa::KeptBulletError) -> ServerError {
    match error {
        crate::chat_ops::fa::KeptBulletError::RetrySourceMissing { utterance } => {
            crate::error::AlignmentSourceBindingFailure::MissingWorkingUtterance { utterance }
                .into()
        }
        crate::chat_ops::fa::KeptBulletError::Unparsed(unparsed) => {
            crate::error::AlignmentSourceBindingFailure::from(unparsed).into()
        }
        error => ServerError::Validation(error.to_string()),
    }
}

/// A source bullet the binding could not admit: the tool's fault either
/// way, since input admission refuses both.
pub(super) fn given_bullets_failed(error: crate::chat_ops::fa::GivenBulletError) -> ServerError {
    match error {
        crate::chat_ops::fa::GivenBulletError::NonPositive(bullet) => {
            crate::error::AlignmentSourceBindingFailure::from(bullet).into()
        }
        crate::chat_ops::fa::GivenBulletError::Unparsed(unparsed) => {
            crate::error::AlignmentSourceBindingFailure::from(unparsed).into()
        }
    }
}

/// One heap-owned alignment execution. Producers consume the active input
/// before issuing this compact, non-cloneable future; callers never embed the
/// complete full/incremental pipeline in their own async state machines.
pub(crate) type FaExecution<'run> =
    futures::future::BoxFuture<'run, Result<AdmittedFaResult, ServerError>>;

/// Run forced alignment on a pre-parsed `ChatFile`.
///
/// THE FA entry point, and the only one. There used to be a `process_fa(&str)`
/// beside it that parsed a string and delegated here; its last caller was the
/// incremental path, which held the model all along and serialized it so that
/// this function could parse it back.
///
/// Returns an admitted CHAT output with group evidence, timings and findings.
/// The runner owns the
/// sole serialization boundary and decides which evidence to persist.
///
/// Algorithm outline:
/// 1. Consume the active attempt (a preserved source and a complete `%wor`
///    file never reach this entry: `AlignRoute::decide` routes them away at
///    admission).
/// 2. Group utterances into FA windows.
/// 3. Resolve cache hits/misses per group.
/// 4. Send miss groups through the FA worker transport adapter.
/// 5. Parse responses and align to transcript words in Rust.
/// 6. Apply timings + postprocessing (`apply_fa_results`).
/// 7. Hand the draft to `FaAdmission::finish`: media/timing transition, then
///    full post-validation.
pub(crate) fn run_fa_from_ast<'run>(
    active: ActiveFaInput<'run>,
    audio: &'run AudioContext<'run>,
    worker_lang: &'run crate::api::LanguageCode3,
    services: FaServices<'run>,
    fa_params: &'run FaParams,
    progress: Option<&'run ProgressSender>,
) -> FaExecution<'run> {
    Box::pin(async move {
        let mut prepared = prepare_fa_grouping(active, fa_params)?;
        prepared.projection = prepared
            .projection
            .with_boundary_evidence(services.boundary_evidence);
        let recording = audio.recording()?;
        let grouped = prepared.aggregate(&recording)?;
        run_grouped_fa_candidates(grouped, audio, worker_lang, services, progress).await
    })
}

/// Source preparation owns its policies, source obligations and anchor view.
/// Grouping consumes this owner; downstream execution cannot substitute a
/// separately selected projection or engine policy.
struct FaGroupingInput<'a> {
    chat_file: crate::chat_ops::fa::SourceBoundDocument,
    admission: FaAdmission,
    projection: crate::chat_ops::fa::FaProjection,
    anchors: &'a crate::chat_ops::fa::AnchorIndex,
    recovery: &'a crate::provenance::UtrContribution,
    params: &'a FaParams,
    wor_tier: crate::params::WorTierPolicy,
    preserved_wor: reuse::PreservedWorTimings,
    rescue_decisions: Vec<batchalign_transform::decisions::DecisionRecord>,
}

/// Grouped source candidates, not resource permits. Only source preparation's
/// consuming grouping transition constructs this phase.
struct GroupedFaCandidates<'a> {
    input: FaGroupingInput<'a>,
    grouping: Grouping,
    sources: crate::chat_ops::fa::SuppliedRetrySources,
}

impl<'a> FaGroupingInput<'a> {
    fn aggregate(
        self,
        recording: &crate::chat_ops::fa::coordinates::Recording,
    ) -> Result<GroupedFaCandidates<'a>, ServerError> {
        let grouping =
            self.chat_file
                .group(self.params.aggregation_target(), recording, self.anchors)?;
        self.admit(grouping, recording)
    }

    fn admit(
        mut self,
        grouping: Grouping,
        recording: &crate::chat_ops::fa::coordinates::Recording,
    ) -> Result<GroupedFaCandidates<'a>, ServerError> {
        let sources = self
            .projection
            .main_bullets()
            .supplied_retry_sources(&self.chat_file, recording)
            .map_err(kept_bullets_failed)?;
        let (admission, grouping) = self.admission.admit_grouping(grouping, &self.chat_file)?;
        self.admission = admission;
        Ok(GroupedFaCandidates {
            input: self,
            grouping,
            sources,
        })
    }

    /// Cache-only controls cannot acquire a live-inference policy later.
    #[cfg(test)]
    fn for_cache_replay(self) -> Result<CacheReplayGrouping<'a>, ServerError> {
        match self.params.cache_policy {
            crate::params::CachePolicy::RequireCache => Ok(CacheReplayGrouping { input: self }),
            crate::params::CachePolicy::UseCache | crate::params::CachePolicy::SkipCache => {
                Err(ServerError::Validation(
                    "declared resource controls require cache-only policy".into(),
                ))
            }
        }
    }
}

#[cfg(test)]
struct CacheReplayGrouping<'a> {
    input: FaGroupingInput<'a>,
}

#[cfg(test)]
impl<'a> CacheReplayGrouping<'a> {
    fn under_declared_limit(
        self,
        recording: &crate::chat_ops::fa::coordinates::Recording,
        capacity: crate::chat_ops::fa::coordinates::Ms,
    ) -> Result<GroupedFaCandidates<'a>, ServerError> {
        let grouping = crate::chat_ops::fa::group_with_declared_window_limit(
            &self.input.chat_file,
            capacity.0,
            recording,
            self.input.anchors,
        );
        self.input.admit(grouping, recording)
    }

    async fn under_declared_resources(
        self,
        recording: &crate::chat_ops::fa::coordinates::Recording,
        model: &mut crate::chat_ops::fa::resource_partition::test_support::DeclaredModel,
    ) -> Result<GroupedFaCandidates<'a>, ServerError> {
        let Grouping {
            groups,
            decisions,
            windows_clamped,
        } = self.input.chat_file.group(
            self.input.params.aggregation_target(),
            recording,
            self.input.anchors,
        )?;
        let mut planned = crate::chat_ops::fa::resource_partition::FilePlan::default();
        for input in crate::chat_ops::fa::resource_partition::planning_queue(groups) {
            planned.plan(
                crate::chat_ops::fa::resource_partition::prepare_group(
                    input,
                    self.input.anchors,
                    model,
                    |request, proof| proof.verify_request(request),
                )
                .await
                .map_err(|error| match error {
                    crate::chat_ops::fa::resource_partition::ResourcePlanError::Probe(never) => {
                        match never {}
                    }
                    crate::chat_ops::fa::resource_partition::ResourcePlanError::InvalidCut(_) => {
                        ServerError::Validation(
                            "declared resource control produced an invalid source cut".into(),
                        )
                    }
                })?,
                std::convert::identity,
                crate::chat_ops::fa::resource_partition::PartitionOutcome::requests,
            );
        }
        // A declared control may refuse pieces for host memory; a file it
        // admitted nothing of is a control fixture's fault, not a host's.
        let planned = planned.finish().map_err(|host| {
            ServerError::Validation(format!(
                "declared resource control reported host memory for {}",
                host.engine
            ))
        })?;
        self.input.admit(
            Grouping {
                groups: planned,
                decisions,
                windows_clamped,
            },
            recording,
        )
    }
}

fn prepare_fa_grouping<'a>(
    active: ActiveFaInput<'a>,
    fa_params: &'a FaParams,
) -> Result<FaGroupingInput<'a>, ServerError> {
    let ActiveFaInput {
        mut chat_file,
        admission,
        main_bullets,
        anchors,
        recovery,
        submitted_wor,
    } = active;
    // 1a′. Suppress %wor for Conversation Analysis transcripts.
    // CA transcripts (@Options: CA) use prosodic notation (⌈⌉⌊⌋, arrows,
    // lengthening marks) that %wor cannot represent. Generating %wor for
    // these files adds noise that CA researchers must manually remove.
    let wor_tier = if is_ca(&chat_file) {
        info!("@Options: CA detected: suppressing %wor generation");
        crate::params::WorTierPolicy::Omit
    } else {
        fa_params.wor_tier
    };

    // 1d'. Pair the projection policy with the main bullets bound at the
    // parse. Every finalization route below takes this one value.
    let projection =
        crate::chat_ops::fa::FaProjection::new(fa_params.projection_policy(), main_bullets);

    // A file whose every alignable word already carries reusable `%wor` never
    // reaches this entry: `AlignRoute::decide` sends it to
    // [`refresh_from_complete_wor`] at admission, before any recording is
    // resolved. This path is reached with the recording in hand.

    // 1f. Per-utterance partial reuse: when some (but not all) utterances have
    // clean %wor, refresh those and track them so their FA groups can be skipped.
    // `partially_reused_touched` is folded into the write phase around
    // injection below via `also_touched`, so
    // their `%wor` is (re)written from the SAME post-monotonicity state as
    // everything that run injected fresh (2026-09-01 review, item 2).
    //
    // The route owns the forced realignment decision and any submitted
    // timings it has already checked. UTR did not rewrite this source.
    let preserved_wor = submitted_wor.refresh(
        &mut chat_file,
        #[cfg(test)]
        fa_params.cache_policy,
    )?;
    let refreshed_utterances = preserved_wor.touched().len();
    if refreshed_utterances != 0 {
        info!(
            refreshed_utterances,
            "FA partial reuse: refreshed admitted %wor timings"
        );
    }

    // 2a. Rescue catastrophically narrow utterance bullets before grouping.
    //
    // When `transcribe` writes a bullet that is physically too narrow to
    // contain its words (e.g., 22 words in 380 ms = 58 wps, impossible),
    // FA cannot align the words against that audio range. Wave2Vec rejects
    // the group with "targets length is too long for CTC" because the
    // encoder produces too few frames for the target labels, and the
    // Whisper FA fallback path produces degenerate token-level timings
    // (zero-duration words, words past the bullet end). The user sees a
    // CHAT file with a `%wor` tier full of broken timings.
    //
    // The rescue pre-pass detects under-budgeted bullets and expands them
    // into the trailing inter-utterance gap, giving FA a wide-enough audio
    // window to find the actual speech. After FA finishes,
    // `update_utterance_bullet` overwrites the rescued range with the FA
    // word span (which is tighter), so the rescue is self-healing.
    //
    // Covered by the private regression fixture set under
    // `test-fixtures/align/regressions/` (gitignored; see
    // `book/src/batchalign/developer/regression-fixtures.md`).
    let rescue_decisions = rescue_narrow_bullets(&mut chat_file, projection.main_bullets())
        .map_err(kept_bullets_failed)?;

    // 2b. Expand utterance bullets to cover edge fillers in inter-utterance gaps.
    // UTR-assigned bullets may be too narrow to include trailing/leading fillers
    // whose audio lives in the gap between utterances.
    expand_bullets_for_edge_fillers(&mut chat_file);

    Ok(FaGroupingInput {
        chat_file,
        admission,
        projection,
        anchors,
        recovery,
        params: fa_params,
        wor_tier,
        preserved_wor,
        rescue_decisions,
    })
}

/// Run the grouped candidates. The work's future holds every stage's state,
/// so it is boxed here once and callers' own futures stay small.
async fn run_grouped_fa_candidates(
    grouped: GroupedFaCandidates<'_>,
    audio: &AudioContext<'_>,
    worker_lang: &crate::api::LanguageCode3,
    services: FaServices<'_>,
    progress: Option<&ProgressSender>,
) -> Result<AdmittedFaResult, ServerError> {
    Box::pin(run_grouped_fa_candidates_unboxed(
        grouped,
        audio,
        worker_lang,
        services,
        progress,
    ))
    .await
}

async fn run_grouped_fa_candidates_unboxed(
    grouped: GroupedFaCandidates<'_>,
    audio: &AudioContext<'_>,
    worker_lang: &crate::api::LanguageCode3,
    services: FaServices<'_>,
    progress: Option<&ProgressSender>,
) -> Result<AdmittedFaResult, ServerError> {
    let GroupedFaCandidates {
        input,
        grouping,
        sources,
    } = grouped;
    let FaGroupingInput {
        chat_file,
        admission,
        projection,
        anchors,
        recovery,
        params: fa_params,
        wor_tier,
        preserved_wor,
        rescue_decisions,
    } = input;
    let mut chat_file = chat_file.into_document();
    let write_wor = wor_tier.should_write();
    let Grouping {
        groups,
        decisions: grouping_decisions,
        windows_clamped,
    } = grouping;

    let partially_reused_touched: Vec<_> = preserved_wor.touched().collect();
    if groups.is_empty() {
        // `partially_reused_touched` may be non-empty here too (1f refreshed
        // some utterances, but grouping still found nothing left to send to
        // FA workers): fold it in so its `%wor` is still written, once, after
        // monotonicity (2026-09-01 review, item 2). `finalize_without_injection`
        // stays the right call for the ordinary no-touched case (no
        // allocation for an empty `Vec` beyond what it already does).
        let finalized = if partially_reused_touched.is_empty() {
            finalize_without_injection(
                &mut chat_file,
                projection,
                BulletRepairPolicy::from(fa_params.bullet_repair),
            )
        } else {
            projection_without_injection_with_touched(
                projection,
                write_wor,
                partially_reused_touched,
            )
            .then_finalize(
                &mut chat_file,
                BulletRepairPolicy::from(fa_params.bullet_repair),
            )
        }
        .map_err(kept_bullets_failed)?;
        if fa_params.bullet_repair {
            tracing::info!(stats = %finalized.repair_stats(), "bullet repair applied");
        }
        strip_wor_from_monotonicity_stripped_utterances(&mut chat_file, finalized.monotonicity());
        let written = crate::chat_ops::fa::retain_decision_evidence(
            &mut chat_file,
            crate::chat_ops::fa::FaDecisions::without_injection(
                rescue_decisions,
                grouping_decisions,
                finalized,
            ),
        );
        return admission.finish(
            FaResult::from_execution(
                chat_file,
                fa_params.boundaries.word_gaps,
                fa_params.engine.as_wire_name(),
                FaExecutionEvidence::recording_without_groups(
                    services.cache_namespace,
                    recovery.clone(),
                ),
            )
            .with_written_decisions(written),
        );
    }

    info!(
        num_groups = groups.len(),
        total_words = groups.iter().map(|g| g.word_count()).sum::<usize>(),
        // How many over-budget utterances were split at UTR anchors, out of
        // how many utterances UTR anchored at all.
        anchored_groups = groups
            .iter()
            .filter(|g| matches!(g.span(), crate::chat_ops::fa::GroupSpan::Anchored(_)))
            .count(),
        anchored_utterances = anchors.anchored_utterances(),
        // Reported beside the other grouping facts rather than only as its own
        // warning, so a reader of one line sees whether our gap arithmetic
        // overshot the audio.
        windows_clamped,
        "FA grouping complete"
    );

    // 3-7. Resolve every group's timings: `%wor` reuse for whole groups, then
    // cache and worker inference per request (an anchored group is one
    // request per piece), then reassembly into group timings in word order.
    let population = preparation::prepare_population(
        groups,
        sources,
        preserved_wor,
        anchors,
        preparation::FaPreparationContext {
            audio,
            worker_lang,
            services,
            params: fa_params,
        },
        progress,
    )
    .await?;
    let resolved = resolve_group_timings(FaDispatchInputs {
        population,
        progress,
        context: "forced alignment",
    })
    .await?;
    let units::InjectedFaPopulation {
        applied,
        evidence: group_evidence,
        mut fallback_events,
        retry,
    } = resolved.inject(&mut chat_file, projection, write_wor)?;
    let fa_applied = applied
        // Utterances 1f refreshed from reusable `%wor` before grouping: their
        // `%wor` (if requested) is written by the SAME phase this run's own
        // fresh injections are, after monotonicity resolves.
        .also_touched(partially_reused_touched);

    // 9. Apply optional repair, then enforce monotonicity: strip non-monotonic start times and clamp
    //    end-time overlaps. The old enforcement was removed (see comment in
    //    apply_fa_results) because it stripped too aggressively. The current
    //    version strips every start-time regression and clamps end times to
    //    the next utterance's start. Timing removal is now retained as a typed
    //    decision in both the optional CHAT projection and durable evidence.
    let (finalized, retry_fallbacks, supplied_retries) = retry
        .finalize(
            fa_applied,
            &mut chat_file,
            BulletRepairPolicy::from(fa_params.bullet_repair),
            progress,
        )
        .await?;
    fallback_events.extend(retry_fallbacks);
    if fa_params.bullet_repair {
        tracing::info!(stats = %finalized.repair_stats(), "bullet repair applied");
    }

    // 9d. Retain decision provenance for all pipeline decisions that altered
    //    the output and strip abandoned review tiers. Ordering and retention
    //    live in `retain_decision_evidence`; this states the SOURCES only, and
    //    a sixth would not compile until both FA paths named it.
    let written_decisions = crate::chat_ops::fa::retain_decision_evidence(
        &mut chat_file,
        crate::chat_ops::fa::FaDecisions {
            rescue: rescue_decisions,
            grouping: grouping_decisions,
            finalized,
        },
    );

    // 10. Every processed return requires complete typed construction
    // admission; `finish` also takes the draft through the media/timing
    // transition its source was admitted for.
    admission.finish(
        FaResult::from_execution(
            chat_file,
            fa_params.boundaries.word_gaps,
            fa_params.engine.as_wire_name(),
            FaExecutionEvidence::WithRecording(FaRecordingEvidence {
                cache_namespace: services.cache_namespace.clone(),
                group_evidence,
                fallback_events,
                supplied_retries: Some(supplied_retries),
                recovery: recovery.clone(),
            }),
        )
        .with_written_decisions(written_decisions),
    )
}

mod incremental;
mod reuse;
pub(crate) use incremental::{RetainedFaPrior, process_fa_incremental};
pub(crate) use reuse::ReusedFaGroup;

impl NoRecordingRoute {
    /// Finish the file on this route: a declared no-op is returned exactly as
    /// it was admitted, byte for byte; a complete-`%wor` file is refreshed
    /// from its own timing ([`refresh_from_complete_wor`]). No recording is
    /// read and no worker is probed or requested on either.
    pub(crate) fn run(
        self,
        fa_params: &FaParams,
        boundary_evidence: crate::chat_ops::fa::BoundaryEvidencePolicy,
    ) -> Result<AdmittedFaResult, ServerError> {
        match self {
            Self::PassThrough(source) => Ok(FaAdmission::pass_through(
                source,
                fa_params.boundaries.word_gaps,
                fa_params.engine.as_wire_name(),
            )),
            Self::RefreshOnly(complete) => {
                refresh_from_complete_wor(complete, fa_params, boundary_evidence)
            }
        }
    }
}

/// Refresh a file whose every alignable word already carries reusable `%wor`
/// timing: rebuild the main-tier bullets from it and optionally regenerate
/// `%wor`, with no recording read and no worker request made.
///
/// Reached only through [`CompleteWor`], the proof `AlignRoute::decide`
/// issues at admission, so the aligning entry points never see such a file
/// and this one never sees any other. Until 2026-11-03 this was a fast path
/// inside `run_fa_from_ast`, reached only after the recording had been
/// resolved, converted and probed; a complete `%wor` file whose recording was
/// absent therefore failed although nothing here reads audio.
///
/// A previous run may have written backward `%wor` timestamps (UTR anchor
/// drift placing utterances from task N into task N-1's audio window), and
/// without the two steps below every re-run reconstructed the backward
/// main-tier bullet from the stale `%wor`, so the E362 violation persisted
/// indefinitely. Step 1 strips the backward main-tier bullets; step 2 removes
/// `%wor` from the stripped utterances. Those utterances leave this run
/// untimed, and because the run read no audio, the completion account names
/// them as needing a run with the recording (the transcript-only execution route).
fn refresh_from_complete_wor(
    complete: CompleteWor,
    fa_params: &FaParams,
    boundary_evidence: crate::chat_ops::fa::BoundaryEvidencePolicy,
) -> Result<AdmittedFaResult, ServerError> {
    let input::CompleteWorAttempt {
        refreshed:
            crate::chat_ops::fa::RefreshedWorDocument {
                file: mut chat_file,
                touched,
            },
        admission,
        main_bullets,
    } = complete.refresh(fa_params.boundaries.existing_wor_boundaries);
    info!("FA refresh route: reusing existing %wor timing, no recording read");
    let write_wor = if is_ca(&chat_file) {
        info!("@Options: CA detected: suppressing %wor generation");
        false
    } else {
        fa_params.wor_tier.should_write()
    };
    let projection =
        crate::chat_ops::fa::FaProjection::new(fa_params.projection_policy(), main_bullets)
            .with_boundary_evidence(boundary_evidence);
    // Mechanical refresh only (no `%wor` write): the touched utterances are
    // folded into the SAME `FaApplied` write phase that runs monotonicity
    // below, so `%wor` (when requested) is always written after same-speaker
    // overlaps are resolved, never before (2026-09-01 review, item 2).
    let finalized = projection_without_injection_with_touched(projection, write_wor, touched)
        .then_finalize(
            &mut chat_file,
            BulletRepairPolicy::from(fa_params.bullet_repair),
        )
        .map_err(kept_bullets_failed)?;
    if fa_params.bullet_repair {
        tracing::info!(stats = %finalized.repair_stats(), "bullet repair applied");
    }
    strip_wor_from_monotonicity_stripped_utterances(&mut chat_file, finalized.monotonicity());
    let written = crate::chat_ops::fa::retain_decision_evidence(
        &mut chat_file,
        crate::chat_ops::fa::FaDecisions::without_injection(Vec::new(), Vec::new(), finalized),
    );
    admission.finish(
        FaResult::from_execution(
            chat_file,
            fa_params.boundaries.word_gaps,
            fa_params.engine.as_wire_name(),
            FaExecutionEvidence::TranscriptOnly,
        )
        .with_written_decisions(written),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_ops::fa::WordGapHealing;
    use talkbank_model::model::Line;

    /// An L2-valid file: participants, languages, terminator, main-tier
    /// content, and a `@Media` line so the media/timing transition admits it.
    const ALIGNED: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\thello world . \u{15}0_500\u{15}\n\
@End\n";

    /// An aligned fixture as the working edit align carries, opened from
    /// Chatter's error-free admission of the fixture text.
    fn parse_aligned(text: &str) -> talkbank_model::ChatFileEdit {
        talkbank_parser_tests::test_error::strict_parse(crate::chat_parser().parse_chat_file(text))
            .expect("fixture must parse cleanly")
            .into_editable()
    }

    fn source_admission() -> FaAdmission {
        let source = read_fa_source(ALIGNED).expect("the source is completely valid");
        match source.attempt() {
            FaInputDocument::Active(active) => active.admission,
            FaInputDocument::Preserved => panic!("fixture must use active alignment"),
        }
    }

    /// A fast-path-shaped result: no groups, built exactly as the `%wor`-reuse
    /// rerun route builds one.
    fn fast_path_result(
        file: talkbank_model::ChatFileEdit,
    ) -> FaResult<talkbank_model::ChatFileEdit> {
        FaResult::from_execution(
            file,
            WordGapHealing::PreserveMeasured,
            "test_engine",
            FaExecutionEvidence::TranscriptOnly,
        )
    }

    /// RED FIRST (review item 1): the `%wor`-reuse and no-groups fast paths
    /// used to return `Ok(FaResult ...)` without running the gate at all, and
    /// the `%wor`-reuse path is the ordinary rerun route. A finalized model
    /// that fails construction validation must be REFUSED, not returned.
    /// Guards: Fast-path output refuses invalid CHAT despite a valid starting source.
    /// Kind: transcript
    /// Not a type: Mutated output bytes can still fail parser and semantic admission after timing processing.
    /// State: A real parsed fixture and deliberately invalid output cases.
    /// Concurrency: The mutations are local to the test.
    #[test]
    fn a_fast_path_result_failing_the_align_output_check_is_refused() {
        let admission = source_admission();

        let mut degraded = parse_aligned(ALIGNED);
        for line in degraded.lines_mut() {
            if let Line::Utterance(utt) = line {
                utt.edit_tiers().main.content.terminator = None;
            }
        }

        let Err(failure) = admission.finish(fast_path_result(degraded)) else {
            panic!("a fast-path output that lost a terminator must be refused");
        };
        let rendered = failure.to_string();
        // Chatter's own terminator rule names it (BA3's removed partial
        // gate used to say "lost its terminator").
        assert!(
            rendered.contains("E305"),
            "the refusal must name what broke, got: {rendered}"
        );
    }

    /// Complete construction refuses an empty main tier.
    /// Guards: Output degraded from L2 to L1 is refused by post-validation.
    /// Kind: transcript
    /// Not a type: A structurally valid model can lose required utterance content during processing.
    /// State: A deliberately degraded CHAT result and its validation facts.
    /// Concurrency: The test owns the intermediate document.
    #[test]
    fn output_degraded_from_l2_to_l1_is_refused() {
        let admission = source_admission();

        let mut degraded = parse_aligned(ALIGNED);
        for line in degraded.lines_mut() {
            if let Line::Utterance(utt) = line {
                // Empty main tier: still L1 (speaker declared, terminator
                // present), no longer L2.
                utt.edit_tiers().main.content.content =
                    talkbank_model::model::TierContentItems::new(Vec::new());
            }
        }

        let Err(failure) = admission.finish(fast_path_result(degraded)) else {
            panic!("output degraded below its admission level must be refused");
        };
        assert!(
            failure.to_string().contains("E306"),
            "the refusal must retain Chatter's empty-utterance diagnostic, got: {failure}"
        );
    }

    /// An output that still meets the bar its input was admitted at passes.
    /// Guards: Valid fast-path output completes its actual CHAT admission.
    /// Kind: transcript
    /// Not a type: A fast-path document still has to meet the real output validator and writer contract.
    /// State: One valid source submitted through the final output boundary.
    /// Concurrency: Single owned model and no media effect.
    #[test]
    fn an_undegraded_fast_path_result_is_admitted() {
        let admission = source_admission();
        const COMPLETE: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\thello world . \u{15}0_500\u{15}\n\
%wor:\thello \u{15}0_250\u{15} world \u{15}250_500\u{15} .\n\
@End\n";
        assert!(
            admission
                .finish(fast_path_result(parse_aligned(COMPLETE)))
                .is_ok(),
            "complete retained timing must still pass its own gate"
        );
    }

    /// THE BOUNDARY (align recovery step 2): a file where part of the
    /// transcript cannot be aligned runs through the real FA entry point and
    /// comes back admitted and partial. The timed utterance keeps its timing
    /// (reused from its `%wor`, so no worker is needed), the untimed one stays
    /// in the transcript without bullets, and the shortfall names it with the
    /// window grouping refused. The writer's report is diagnosed, not clean.
    /// Guards: Partly alignable CHAT carries the reused source intervals and the exact account of untimed utterances into final output.
    /// Kind: transcript
    /// Not a type: Group ownership preserves the timing slots. The actual trace must identify their transcript origin, and the writer must report the separate untimed utterance.
    /// State: One actual partly timed source and its structured completion report.
    /// Concurrency: The admitted model and output are private.
    #[tokio::test]
    async fn a_partly_alignable_file_is_written_with_its_untimed_account() {
        use crate::pipeline::post_validate::{OutputReport, ProducedOutput};
        use crate::types::traces::{FaEvidenceSourceTrace, FaGroupSpanTrace, OriginTrace};

        const PARTLY: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\thello world . \u{15}0_500\u{15}\n\
%wor:\thello \u{15}0_200\u{15} world \u{15}200_500\u{15} .\n\
*CHI:\tmore words here .\n\
@End\n";
        let admitted = run_on_a_long_recording(PARTLY)
            .await
            .expect("a partly alignable file is written, not refused");

        let (written, timeline) = admitted.into_document_and_timeline();
        assert!(matches!(
            timeline.groups.as_slice(),
            [group] if matches!(group.span, FaGroupSpanTrace::Single { source: FaEvidenceSourceTrace::WorReuse, .. })
        ));
        let [group] = timeline.pre_injection_timings.as_slice() else {
            panic!("one reused group has source intervals");
        };
        let [Some(hello), Some(world)] = group.as_slice() else {
            panic!("both reused words have intervals");
        };
        for (word, expected) in [(hello, (0, 200)), (world, (200, 500))] {
            assert_eq!((word.start_ms, word.end_ms), expected);
            assert!(matches!(
                word.start_origin,
                Some(OriginTrace::TranscriptBullet)
            ));
            assert!(matches!(
                word.end_origin,
                Some(OriginTrace::TranscriptBullet)
            ));
        }

        let crate::fa::AlignedOutput {
            document,
            shortfalls,
            exclusions,
        } = written;
        assert!(exclusions.is_empty(), "no utterance is left out on purpose");
        insta::assert_json_snapshot!(shortfalls, @r#"
        [
          {
            "kind": "timing_incomplete",
            "required_words": 5,
            "untimed_words": 3,
            "untimed_utterances": 1,
            "first_untimed": [
              {
                "utterance": 2,
                "main_tier": "*CHI:\tmore words here .",
                "words": 3,
                "untimed_words": 3,
                "cause": {
                  "kind": "localization_unavailable"
                }
              }
            ]
          }
        ]
        "#);
        let text = document.as_str();
        assert!(
            text.contains("%wor:\thello \u{15}0_200\u{15} world \u{15}200_500\u{15} ."),
            "{text}"
        );
        assert!(text.contains("*CHI:\tmore words here .\n"), "{text}");
        assert!(matches!(
            OutputReport::of(&ProducedOutput::from(document), &shortfalls),
            OutputReport::Diagnosed(_)
        ));
    }

    /// The parameters of an ordinary align run that asked for no re-alignment
    /// and no bullet repair, so what the finalizer does to a backward
    /// utterance is the start-regression strip and nothing else.
    fn refresh_params() -> FaParams {
        FaParams {
            boundaries: crate::options::AlignBoundaryOptions {
                word_gaps: WordGapHealing::Heal,
                existing_wor_boundaries: crate::chat_ops::fa::ExistingWorBoundaryPolicy::Preserve,
                end_overlap_policy: crate::chat_ops::fa::EndOverlapPolicy::ClampAllAdjacent,
                main_bullets: crate::chat_ops::fa::MainBulletPolicy::DeriveFromWords,
            },
            whisper_text: crate::chat_ops::fa::WhisperTextMode::SpaceJoined,
            engine: crate::types::engines::FaEngineName::Wave2Vec,
            cache_policy: crate::types::params::CachePolicy::UseCache,
            wor_tier: crate::types::params::WorTierPolicy::Include,
            bullet_repair: false,
            review_level: crate::chat_ops::fa::ReviewLevel::None,
        }
    }

    /// The refresh route's proof for `source`, which the test knows is a
    /// complete-`%wor` file.
    fn complete_wor(source: &str, params: &FaParams) -> CompleteWor {
        let read = read_fa_source_named(
            source,
            talkbank_model::model::TranscriptName::for_path(std::path::Path::new("sample.cha")),
            crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
        )
        .expect("the fixture is admitted");
        match AlignRoute::decide(read, RealignmentRequest::from(params.cache_policy)) {
            AlignRoute::WithoutRecording(NoRecordingRoute::RefreshOnly(complete)) => complete,
            AlignRoute::WithoutRecording(NoRecordingRoute::PassThrough(_)) => {
                panic!("the fixture is aligned, not preserved")
            }
            AlignRoute::NeedsAudio(_) => panic!("the fixture's %wor is complete"),
        }
    }

    /// A file whose every alignable word carries reusable `%wor` is refreshed
    /// with only the admitted CHAT and its parameters, its timing stands, and its stamp says
    /// where the timing came from.
    /// Guards: Complete word timing refreshes without a recording, preserving the exact slots around a compound filler and naming the provenance.
    /// Kind: transcript
    /// Not a type: Real source timing tiers can permit refresh even when audio is unavailable.
    /// State: Complete word-level CHAT and the actual refresh output and stamp.
    /// Concurrency: The test supplies no audio resources.
    #[test]
    fn a_complete_wor_file_is_refreshed_without_the_recording_and_says_so() {
        const COMPLETE: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\thello &-uh_huh world . \u{15}0_600\u{15}\n\
%wor:\thello \u{15}0_150\u{15} &-uh_huh \u{15}200_350\u{15} world \u{15}400_550\u{15} .\n\
@End\n";
        let params = refresh_params();
        let complete = complete_wor(COMPLETE, &params);

        let refreshed = refresh_from_complete_wor(
            complete,
            &params,
            crate::chat_ops::fa::BoundaryEvidencePolicy::Retain,
        )
        .expect("a complete %wor file is refreshed");
        let retained = refreshed
            .stamp(&crate::api::LanguageCode3::eng())
            .expect("the stamp keeps the document admitted")
            .retain_evidence();
        let (
            AlignedOutput {
                document,
                shortfalls,
                ..
            },
            _,
        ) = retained.into_parts();
        assert!(shortfalls.is_empty(), "{shortfalls:?}");
        let text = document.as_str();
        assert!(text.contains("timing=refreshed_from_wor"), "{text}");
        let written = talkbank_parser_tests::test_error::ParseProductTestExt::expect_error_free(
            crate::chat_parser().parse_chat_file(text),
        )
        .into_document();
        let tier = written
            .utterances()
            .next()
            .and_then(|utterance| utterance.wor_tier())
            .expect("written word tier");
        let intervals: Vec<_> = tier
            .words()
            .map(|word| {
                let timing = &word
                    .inline_bullet
                    .as_ref()
                    .expect("each written word is timed")
                    .timing;
                (word.cleaned_text(), timing.start_ms, timing.end_ms)
            })
            .collect();
        assert_eq!(
            intervals,
            [("hello", 0, 150), ("uh_huh", 200, 350), ("world", 400, 550)],
        );
    }

    /// The refresh strips a retained utterance whose `%wor` timing runs
    /// backward (the start regression the finalizer enforces: an earlier run
    /// wrote stale `%wor` behind a main bullet that stands in order, the shape
    /// of the UTR anchor-drift incident) and removes its `%wor`, and because
    /// the run read no audio, the completion account names those words as
    /// needing a run with the recording, not as a measurement that came out
    /// empty. The file is written, diagnosed.
    /// Guards: Backward timings stripped on refresh reach the diagnostic and trace, while the other utterance keeps its exact intervals in CHAT.
    /// Kind: transcript
    /// Not a type: Chronological repair can leave real speech untimed even after complete source word bullets existed.
    /// State: Authored CHAT with a backward word interval passes through the production refresh, final writer projection and evidence assembly.
    /// Concurrency: One immutable source and its produced result.
    #[test]
    fn a_backward_utterance_stripped_on_the_refresh_route_is_named_as_needing_the_recording() {
        const BACKWARD: &str = "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\thello world . \u{15}1000_1500\u{15}\n\
%wor:\thello \u{15}1000_1250\u{15} world \u{15}1250_1500\u{15} .\n\
*CHI:\tagain . \u{15}1500_2000\u{15}\n\
%wor:\tagain \u{15}0_500\u{15} .\n\
@End\n";
        let params = refresh_params();
        let complete = complete_wor(BACKWARD, &params);

        let (output, timeline) = refresh_from_complete_wor(
            complete,
            &params,
            crate::chat_ops::fa::BoundaryEvidencePolicy::Retain,
        )
        .expect("the file is written with the stripped utterance named")
        .into_document_and_timeline();
        let AlignedOutput {
            document,
            shortfalls,
            ..
        } = output;
        let [
            crate::api::OutputShortfallRecord::TimingIncomplete {
                untimed_utterances: 1,
                first_untimed,
                ..
            },
        ] = shortfalls.as_slice()
        else {
            panic!("one timing shortfall, got {shortfalls:?}");
        };
        let [stripped] = first_untimed.as_slice() else {
            panic!("one untimed utterance, got {first_untimed:?}");
        };
        assert!(
            matches!(
                &stripped.cause,
                crate::api::StoredUntimedCause::Written(
                    crate::api::UntimedCauseRecord::NeedsRecording { .. }
                )
            ),
            "the cause names the recording, got {:?}\n{}\n{shortfalls:?}",
            stripped.cause,
            document.as_str()
        );
        assert!(
            stripped
                .cause
                .to_string()
                .contains("need a run with the recording"),
            "{}",
            stripped.cause
        );
        let text = document.as_str();
        assert!(
            text.contains("*CHI:\tagain .\n"),
            "the stripped utterance is untimed: {text}"
        );
        assert_eq!(
            text.matches("%wor:").count(),
            1,
            "its %wor is removed: {text}"
        );
        assert!(
            text.contains("*CHI:\thello world . \u{15}1000_1500\u{15}"),
            "{text}"
        );
        assert!(
            text.contains("%wor:\thello \u{15}1000_1250\u{15} world \u{15}1250_1500\u{15} ."),
            "{text}"
        );
        assert!(
            timeline.timing_decisions.iter().any(|effect| matches!(
                effect,
                crate::types::traces::FaTimingDecisionTrace::StartRegressionStripped {
                    utterance_idx: 1,
                    start_ms: 0,
                    previous_start_ms: 1000,
                    ..
                }
            )),
            "{:?}",
            timeline.timing_decisions
        );
    }

    /// The refresh route keeps the time `%wor` records for an untranscribed
    /// stretch. Each stretch's time is written back on the main-tier marker
    /// it was bound to, so the regenerated tier carries it at that marker:
    /// the middle `xxx` of three keeps its interval while the omitted outer
    /// two stay omitted, a timed `yyy` keeps its interval, and a `www`
    /// written without a bullet stays untimed.
    /// Guards: A refreshed `%wor` keeps each timed `xxx` and `yyy` at its own
    ///   marker, leaves untimed stretches untimed and leaves every word
    ///   interval, both main tiers and both utterance bullets unchanged.
    ///   The utterance language precode appears only on its main tier.
    /// Kind: transcript
    /// Not a type: `MainStretchTimes` carries each bound stretch to its
    ///   marker and the writer cannot skip the field, but that the written
    ///   tier places the time at the right one of three `xxx` depends on
    ///   Chatter's placement of a partly supplied run and on
    ///   `generate_wor_tier` reading the marker's bullet, which only the
    ///   bytes the refresh route writes show. Those bytes also show whether
    ///   regeneration duplicated the language precode onto `%wor`.
    /// State: Authored CHAT, validated by Chatter and CLAN CHECK, through the
    ///   production refresh route and its CHAT writer, with no recording.
    /// Concurrency: The test owns its source and its output; no audio,
    ///   worker or cache is involved.
    #[test]
    fn the_refresh_route_keeps_the_time_wor_records_for_an_untranscribed_stretch() {
        const STRETCHES: &str = "@UTF8\n@Begin\n@Languages:\teng, spa\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
@Media:\tsample, audio\n\
*CHI:\t[- spa] xxx uno xxx dos xxx . \u{15}0_500\u{15}\n\
%wor:\tuno \u{15}100_200\u{15} xxx \u{15}200_300\u{15} dos \u{15}300_400\u{15} .\n\
*CHI:\tthree yyy four www . \u{15}600_1000\u{15}\n\
%wor:\tthree \u{15}600_700\u{15} yyy \u{15}700_800\u{15} four \u{15}800_900\u{15} www .\n\
@End\n";
        let params = refresh_params();
        let complete = complete_wor(STRETCHES, &params);

        let (output, _) = refresh_from_complete_wor(
            complete,
            &params,
            crate::chat_ops::fa::BoundaryEvidencePolicy::Retain,
        )
        .expect("a complete %wor file is refreshed")
        .into_document_and_timeline();
        assert!(output.shortfalls.is_empty(), "{:?}", output.shortfalls);
        let text = output.document.as_str();
        for line in [
            "*CHI:\t[- spa] xxx uno xxx dos xxx . \u{15}0_500\u{15}\n",
            "%wor:\tuno \u{15}100_200\u{15} xxx \u{15}200_300\u{15} dos \u{15}300_400\u{15} .\n",
            "*CHI:\tthree yyy four www . \u{15}600_1000\u{15}\n",
            "%wor:\tthree \u{15}600_700\u{15} yyy \u{15}700_800\u{15} four \u{15}800_900\u{15} .\n",
        ] {
            assert!(text.contains(line), "missing {line:?} in:\n{text}");
        }
    }

    /// Run the real FA entry point on `source` against a real 300 s
    /// recording, with a pool that has no workers: every case using it is
    /// decided without inference. Unsupported untimed utterances have no
    /// authorized request, regardless of recording length or engine budget.
    async fn run_on_a_long_recording(source: &str) -> Result<AdmittedFaResult, ServerError> {
        use crate::cache::UtteranceCache;
        use crate::worker::pool::{PoolConfig, WorkerPool};
        let dir = tempfile::tempdir().expect("tempdir");
        let audio_path = dir.path().join("sample.mp3");
        crate::media::probe::fixtures::write_unpadded_cbr_mp3(&audio_path);
        let identity = crate::chat_ops::fa::RecordingIdentity::stable_for_tests();
        let measured = crate::ensure_wav::MeasuredAudio::probe_fixture(&audio_path).await;
        let audio = AudioContext::new(&measured, &identity);
        let pool = WorkerPool::new(PoolConfig {
            python_path: dir
                .path()
                .join("inference-is-forbidden")
                .to_string_lossy()
                .into_owned(),
            ..PoolConfig::for_tests()
        });
        let cache = UtteranceCache::sqlite(Some(dir.path().join("cache")))
            .await
            .expect("cache");
        let gpu = crate::worker::pool::GpuModelPlan::alignment(
            crate::types::engines::FaEngineName::Wave2Vec,
            None,
        );
        let namespace = FaCacheNamespace::for_test("test-fa-wave-v1");
        let services =
            FaServices::for_tests(PipelineServices::new(&pool, &cache), &namespace, &gpu);
        let params = FaParams {
            boundaries: crate::options::AlignBoundaryOptions {
                word_gaps: WordGapHealing::Heal,
                existing_wor_boundaries: crate::chat_ops::fa::ExistingWorBoundaryPolicy::Preserve,
                end_overlap_policy: crate::chat_ops::fa::EndOverlapPolicy::ClampAllAdjacent,
                main_bullets: crate::chat_ops::fa::MainBulletPolicy::DeriveFromWords,
            },
            whisper_text: crate::chat_ops::fa::WhisperTextMode::SpaceJoined,
            engine: crate::types::engines::FaEngineName::Wave2Vec,
            cache_policy: crate::types::params::CachePolicy::UseCache,
            wor_tier: crate::types::params::WorTierPolicy::Include,
            bullet_repair: true,
            review_level: crate::chat_ops::fa::ReviewLevel::None,
        };
        let source = read_fa_source_named(
            source,
            talkbank_model::model::TranscriptName::for_path(std::path::Path::new("sample.cha")),
            crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
        )?;
        let FaInputDocument::Active(active) = source.attempt() else {
            panic!("the fixture is aligned, not preserved");
        };
        run_fa_from_ast(
            active,
            &audio,
            &crate::api::LanguageCode3::eng(),
            services,
            &params,
            None,
        )
        .await
    }

    /// A never-aligned transcript of `sample.cha`, two untimed utterances,
    /// with the case's `@Media` line.
    fn never_aligned(media_line: &str) -> String {
        format!(
            "@UTF8\n@Begin\n@Languages:\teng\n\
@Participants:\tCHI Target_Child\n\
@ID:\teng|test|CHI|||||Target_Child|||\n\
{media_line}*CHI:\thello world .\n\
*CHI:\tmore words .\n@End\n"
        )
    }

    /// A long untimed transcript must not acquire narrow FA windows merely
    /// because dividing the recording by its word count fits the model budget.
    /// The deliberately unavailable worker makes any inference attempt fail;
    /// this exercises request planning through durable completion without ML.
    /// Guards: Unsupported utterances stay untimed without invented proportional audio requests.
    /// Kind: contract
    /// Not a type: Actual words can lack localization even though the recording and surrounding timing are valid.
    /// State: Measured MP3, anchored source and a worker path that must remain unused.
    /// Concurrency: A bounded run owns its cache and evidence.
    #[tokio::test]
    async fn unsupported_utterances_do_not_acquire_proportional_request_windows() {
        let source = never_aligned("@Media:\tsample, audio, unlinked\n").replace(
            "*CHI:\thello world .\n*CHI:\tmore words .\n",
            &"*CHI:\thello world .\n".repeat(80),
        );
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            run_on_a_long_recording(&source),
        )
        .await
        .expect("planning must not wait for inference")
        .expect("unsupported speech is explicitly diagnosed");
        let AlignedOutput {
            document,
            shortfalls,
            ..
        } = result.into_document();
        assert!(
            document
                .as_str()
                .contains("@Media:\tsample, audio, unlinked")
        );
        assert!(
            !document.as_str().contains("%wor:"),
            "no inferred timing was produced"
        );
        let [
            crate::api::OutputShortfallRecord::TimingIncomplete {
                required_words,
                untimed_words,
                untimed_utterances,
                first_untimed,
            },
        ] = shortfalls.as_slice()
        else {
            panic!("expected one incomplete-timing report: {shortfalls:?}")
        };
        assert_eq!(
            (*required_words, *untimed_words, *untimed_utterances),
            (160, 160, 80)
        );
        // The record names the first utterances, each located, and only
        // counts the rest: the bound is admission's, not a reader's.
        assert_eq!(
            first_untimed.len(),
            crate::api::FileOutputDiagnostics::FIRST_FINDINGS
        );
        assert!(
            first_untimed
                .iter()
                .all(|utterance| utterance.location.main_tier().is_some())
        );
        assert!(first_untimed.iter().all(|utterance| matches!(
            &utterance.cause,
            crate::api::StoredUntimedCause::Written(
                crate::api::UntimedCauseRecord::LocalizationUnavailable
            )
        )));
        insta::assert_json_snapshot!(first_untimed[0].cause, @r#"
        {
          "kind": "localization_unavailable"
        }
        "#);
    }

    /// Through the real entry point: a linked
    /// transcript whose only timing was the bullet on a `[+ diary]` note.
    /// Align never uses that bullet and `derive` does not write it, so when
    /// no speech can be aligned (every window is refused here) the output
    /// would be linked and untimed. It used to fail the output gate with a
    /// generic E544, reported as an internal fault; it is refused before any
    /// inference as unavailable evidence, naming the note and the remedies.
    /// Guards: Note-only timing produces an evidence refusal with the operator remedy.
    /// Kind: transcript
    /// Not a type: Valid note timing in raw CHAT cannot establish timing of different lexical utterances.
    /// State: A real note-only timing fixture and typed failure rendering.
    /// Concurrency: Only local in-memory diagnostics.
    #[tokio::test]
    async fn a_file_timed_only_on_a_note_bullet_is_refused_with_its_remedy() {
        let source = never_aligned("@Media:\tsample, audio\n").replace(
            "*CHI:\tmore words .\n",
            "*CHI:\tmore words .\n*CHI:\tthe note . [+ diary] \u{15}1000_2000\u{15}\n",
        );
        let Err(refused) = run_on_a_long_recording(&source).await else {
            panic!("a linked transcript that gains no timing cannot be written");
        };
        assert!(
            matches!(
                &refused,
                ServerError::RequiredEvidenceUnavailable(
                    crate::error::MissingRequiredEvidence::TimingRegeneration(_)
                )
            ),
            "{refused}"
        );
        assert_eq!(
            crate::runner::util::classify_server_error(&refused),
            crate::scheduling::FailureCategory::EvidenceUnavailable
        );
        let message = refused.to_string();
        for phrase in ["[+ diary]", "--main-bullets keep", ", unlinked", "E544"] {
            assert!(message.contains(phrase), "{phrase}: {message}");
        }
        assert!(!message.contains("internal"), "{message}");
    }

    /// THE BOUNDARY for a never-aligned transcript, through the real entry
    /// point. Neither declaration is refused at input any more; what each
    /// one owes decides the outcome when alignment finds no admissible
    /// window. `unlinked` is written untimed, still `unlinked`, diagnosed.
    /// Linked owes timing (E544), so it is refused, as unavailable evidence
    /// with the header change named, never as an internal error.
    /// Guards: Linked and unlinked never-aligned CHAT reach timing admission with correct limitations.
    /// Kind: transcript
    /// Not a type: Actual source header states can encode different valid routes before receiving any evidence.
    /// State: Named sources under both declarations and one undeclared refusal.
    /// Concurrency: The test owns text and its typed outputs.
    #[tokio::test]
    async fn a_never_aligned_transcript_reaches_alignment_under_either_declaration() {
        let unlinked =
            run_on_a_long_recording(&never_aligned("@Media:\tsample, audio, unlinked\n"))
                .await
                .expect("an unlinked never-aligned transcript is written");
        let crate::fa::AlignedOutput {
            document,
            shortfalls,
            ..
        } = unlinked.into_document();
        assert!(
            document
                .as_str()
                .contains("@Media:\tsample, audio, unlinked\n"),
            "untimed output stays unlinked: {}",
            document.as_str()
        );
        assert_eq!(shortfalls.len(), 1, "its untimed words are its shortfall");

        let Err(linked) = run_on_a_long_recording(&never_aligned("@Media:\tsample, audio\n")).await
        else {
            panic!("a linked transcript that gains no timing cannot be written");
        };
        let category = crate::runner::util::classify_server_error(&linked);
        assert_eq!(
            category,
            crate::scheduling::FailureCategory::EvidenceUnavailable
        );
        let message = linked.to_string();
        assert!(message.contains("add `, unlinked`"), "{message}");
        assert!(message.contains("no output was written"), "{message}");
        assert!(!message.contains("regeneration"), "{message}");

        let Err(undeclared) = run_on_a_long_recording(&never_aligned("")).await else {
            panic!("no @Media is refused");
        };
        assert!(
            matches!(undeclared, ServerError::AlignmentMedia(_)),
            "refused at admission, not after alignment: {undeclared}"
        );
    }

    /// Timing written into a never-aligned source takes the media transition
    /// its admission proved: `unlinked` is consumed, a plain declaration
    /// stays, and the written document is valid CHAT. The same untimed
    /// output from a linked source is refused, because E544 forbids writing it.
    /// Guards: Timing from a proper completion links the never-aligned source's media.
    /// Kind: transcript
    /// Not a type: An admitted source can contain a media declaration whose link changes only after actual timing.
    /// State: Synthetic CHAT and actual completed timing or missing evidence outcomes.
    /// Concurrency: No external media reads.
    #[test]
    fn timing_written_into_a_never_aligned_source_links_its_media() {
        const TIMED: &str = "*CHI:\thello world . \u{15}0_500\u{15}\n\
%wor:\thello \u{15}0_200\u{15} world \u{15}200_500\u{15} .\n\
*CHI:\tmore words . \u{15}600_900\u{15}\n\
%wor:\tmore \u{15}600_700\u{15} words \u{15}700_900\u{15} .\n@End\n";
        let untimed_body = "*CHI:\thello world .\n*CHI:\tmore words .\n@End\n";
        let attempt = |source: &str| {
            let working = read_fa_source_named(
                source,
                talkbank_model::model::TranscriptName::for_path(std::path::Path::new("sample.cha")),
                crate::chat_ops::fa::DEFAULT_MAIN_BULLET_POLICY,
            )
            .expect("a never-aligned source is admitted");
            match working.attempt() {
                FaInputDocument::Active(active) => active.admission,
                FaInputDocument::Preserved => panic!("a never-aligned source is aligned"),
            }
        };
        for (declared, written) in [
            ("sample, audio, unlinked", "sample, audio"),
            ("sample, audio", "sample, audio"),
            ("sample, video, unlinked", "sample, video"),
        ] {
            let source = never_aligned(&format!("@Media:\t{declared}\n"));
            let output = source.replace(untimed_body, TIMED);
            let admitted = attempt(&source)
                .finish(fast_path_result(parse_aligned(&output)))
                .expect("timed output of an admitted source is written");
            let document = admitted.into_document().document;
            let text = document.as_str();
            assert!(text.contains(&format!("@Media:\t{written}\n")), "{text}");
            assert!(!text.contains("unlinked"), "{text}");
            batchalign_transform::parse_and_validate(
                text,
                talkbank_model::ParseValidateOptions::default().with_validation(),
            )
            .expect("aligned output is valid CHAT");
        }

        let linked = never_aligned("@Media:\tsample, audio\n");
        let Err(refused) = attempt(&linked).finish(fast_path_result(parse_aligned(&linked))) else {
            panic!("an untimed output of a linked source cannot be written");
        };
        assert!(
            matches!(
                refused,
                ServerError::RequiredEvidenceUnavailable(
                    crate::error::MissingRequiredEvidence::TimingRegeneration(_)
                )
            ),
            "{refused}"
        );
        assert!(
            refused
                .to_string()
                .starts_with("alignment produced no timing"),
            "{refused}"
        );
    }

    /// Guards: The two FA cache namespaces retain the SQLite key vocabulary.
    /// Kind: wire
    /// Not a type: Persistent keys are compared by literal names across independently built versions.
    /// State: The task constants and exact retained storage names.
    /// Concurrency: No database or mutable state.
    #[test]
    fn cache_task_name_is_stable() {
        assert_eq!(FORCED_ALIGNMENT.name().as_str(), "forced_alignment");
        assert_eq!(
            FORCED_ALIGNMENT_RAW_EVIDENCE.name().as_str(),
            "forced_alignment_raw_evidence"
        );
    }

    /// Guards: A legacy bare timing vector cannot enter versioned derived cache replay.
    /// Kind: wire
    /// Not a type: Older SQLite JSON can lack the envelope needed to prove its engine and schema.
    /// State: An actual bare JSON cache payload sent to the decoder.
    /// Concurrency: Only immutable JSON and typed cache identity.
    #[test]
    fn cached_group_timing_admission_refuses_legacy_bare_vectors() {
        let value = serde_json::json!([null]);

        let error = AdmittedCachedFaTimings::decode(
            value,
            crate::types::engines::FaEngineName::Wave2Vec,
            &FaCacheNamespace::for_test("test-fa-wave-v1"),
            1,
            &CacheKey::from_content("legacy-derived"),
        )
        .expect_err("an unversioned bare vector must not become replayable evidence");

        assert!(matches!(error, FaDerivedEvidenceError::InvalidJson(_)));
    }

    /// Guards: Interval and onset cache evidence use distinct schema admission rules.
    /// Kind: wire
    /// Not a type: Stored schemas can name a different timing semantics from the request they are read for.
    /// State: Two typed engine recipes and a matrix of stored version envelopes.
    /// Concurrency: Each candidate owns its serialized values.
    #[test]
    fn derived_cache_schema_admission_distinguishes_interval_and_onset_evidence() {
        use crate::types::engines::FaEngineName;
        let key = CacheKey::from_content("derived-schema");
        let namespace = FaCacheNamespace::for_test("test-fa-v1");
        for (schema, engine, admitted) in [
            (1, FaEngineName::Wave2Vec, true),
            (1, FaEngineName::Whisper, false),
            (2, FaEngineName::Wave2Vec, true),
            (2, FaEngineName::Whisper, true),
            (3, FaEngineName::Wave2Vec, false),
            (3, FaEngineName::Whisper, true),
        ] {
            let value = serde_json::to_value(VersionedCachedFaTimings {
                schema_version: schema,
                requested_engine: engine,
                request_engine_version: namespace.name().clone(),
                expected_words: 1,
                cache_key: key.clone(),
                timings: vec![None],
            })
            .unwrap();
            let result = AdmittedCachedFaTimings::decode(value, engine, &namespace, 1, &key);
            assert_eq!(
                result.is_ok(),
                admitted,
                "schema {schema}, engine {engine:?}"
            );
            if !admitted {
                assert!(matches!(
                    result,
                    Err(FaDerivedEvidenceError::SchemaVersion(_))
                ));
            }
        }
    }

    /// Guards: Worker version drift invalidates derived cache evidence.
    /// Kind: wire
    /// Not a type: A structurally valid cache entry can come from a different engine implementation.
    /// State: One encoded timing envelope whose declared version differs from admission.
    /// Concurrency: Cache record decoding uses only owned bytes.
    #[test]
    fn cached_group_timing_admission_refuses_worker_version_drift() {
        let key = CacheKey::from_content("derived-version-drift");
        let mut value = serde_json::to_value(VersionedCachedFaTimings {
            schema_version: FA_DERIVED_EVIDENCE_SCHEMA_VERSION,
            requested_engine: crate::types::engines::FaEngineName::Wave2Vec,
            request_engine_version: crate::api::ReportedEngineName::try_from("test-fa-wave-v1")
                .expect("valid engine name"),
            expected_words: 1,
            cache_key: key.clone(),
            timings: vec![None],
        })
        .expect("serialize versioned timing fixture");
        value["request_engine_version"] = serde_json::json!("test-fa-wave-v0");

        let error = AdmittedCachedFaTimings::decode(
            value,
            crate::types::engines::FaEngineName::Wave2Vec,
            &FaCacheNamespace::for_test("test-fa-wave-v1"),
            1,
            &key,
        )
        .expect_err("derived timings from another worker build must not replay");

        assert!(matches!(
            error,
            FaDerivedEvidenceError::EngineVersionDrift { .. }
        ));
    }

    /// Guards: Qwen accepts current admission evidence and refuses both old cache layers.
    /// Kind: wire
    /// Not a type: Persistent raw and derived records can each carry superseded model evidence independently.
    /// State: Paired real-shaped old/new replay envelopes and an expected matching request.
    /// Concurrency: Each record is mutated and admitted in isolation.
    #[test]
    fn qwen_admission_revision_refuses_both_old_cache_layers_and_accepts_current_evidence() {
        use crate::api::NonNegativeSeconds;
        use crate::types::engines::FaEngineName;
        use crate::types::worker_v2::{
            ExecuteResponseV2, IndexedWordTimingResultV2, TaskResultV2, WorkerRequestIdV2,
        };

        #[derive(serde::Deserialize)]
        struct IdentityFixture {
            legacy: String,
            current: String,
        }
        let identity: IdentityFixture = serde_json::from_str(include_str!(
            "../../../../test-fixtures/qwen_fa_admission_identity.json"
        ))
        .expect("shared producer/consumer identity fixture");
        let legacy = FaCacheNamespace::for_test(&identity.legacy);
        let current = FaCacheNamespace::for_test(&identity.current);
        let key = CacheKey::from_content("qwen-admission-cache-boundary");
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("qwen-admission-cache-boundary"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![None],
            }),
            NonNegativeSeconds::ZERO,
        );
        enum ExpectedReplay {
            RefusedLegacyAdmission,
            AdmittedCurrentEvidence,
        }
        for (namespace, expected) in [
            (&legacy, ExpectedReplay::RefusedLegacyAdmission),
            (&current, ExpectedReplay::AdmittedCurrentEvidence),
        ] {
            let raw = raw_evidence::FaRawEvidence::admit_requested(
                &response,
                FaEngineName::Qwen3,
                namespace,
                raw_evidence::ExpectedFaWords::new(1),
                &key,
                raw_evidence::FaEvidenceRoute::Direct,
            )
            .expect("fixture response admitted under producing revision")
            .into_replayable()
            .expect("direct evidence is replayable");
            let raw_value = serde_json::to_value(&raw).expect("serialize raw evidence");
            let derived = AdmittedCachedFaTimings::encode_from_raw(vec![None], &raw)
                .expect("serialize derived evidence");
            let replay = raw_evidence::ReplayableFaRawEvidence::decode(
                raw_value,
                FaEngineName::Qwen3,
                &current,
                raw_evidence::ExpectedFaWords::new(1),
                &key,
            );
            let timings =
                AdmittedCachedFaTimings::decode(derived, FaEngineName::Qwen3, &current, 1, &key);
            match expected {
                ExpectedReplay::RefusedLegacyAdmission => {
                    assert!(matches!(
                        replay,
                        Err(raw_evidence::FaRawEvidenceError::EngineVersionDrift { .. })
                    ));
                    assert!(matches!(
                        timings,
                        Err(FaDerivedEvidenceError::EngineVersionDrift { .. })
                    ));
                }
                ExpectedReplay::AdmittedCurrentEvidence => {
                    assert!(replay.is_ok(), "current evidence must remain reusable");
                    assert_eq!(timings.expect("current timings").into_timings(), vec![None]);
                }
            }
        }
    }
}
