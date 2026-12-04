//! Immutable model-returned forced-alignment evidence.

use serde::{Deserialize, Serialize};

use crate::api::ReportedEngineName;
use crate::chat_ops::CacheKey;
use crate::chat_ops::fa::coordinates::{DecodedTerminalOffset, FaProjectionWindow, FaWindow};
use crate::engine_reports::FaCacheNamespace;
use crate::types::engines::{FaEngineName, FaTimingResolution};
use crate::types::worker_v2::ExecuteResponseV2;

const FA_RAW_EVIDENCE_SCHEMA_VERSION: u8 = 2;
const FA_RAW_EVIDENCE_WITH_DECODE_LIMIT: u8 = 3;

/// Where the request-engine namespace attached to raw evidence came from.
///
/// New evidence receives the exact live capability of the worker selected for
/// the request. Schema-1 evidence had no such field; when it is admitted from
/// an exact-version cache lookup, that weaker provenance remains visible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FaRequestEngineVersionOrigin {
    SelectedWorkerCapability,
    LegacyCacheNamespace,
}

/// Requested model identity carried with the evidence rather than paired
/// later by convention.
///
/// This is deliberately not called the producing-engine identity: a fallback
/// response may be produced by another engine. The payload proves that
/// effective engine family separately; fully versioning both fallback legs is
/// a distinct cache-key design.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FaRequestEngineIdentity {
    /// The FA engine name the request was namespaced by, byte for byte.
    version: ReportedEngineName,
    origin: FaRequestEngineVersionOrigin,
}

/// The request identity of admitted evidence: the FA cache namespace itself,
/// not its name.
///
/// Admitted evidence was either built under the live namespace or proven,
/// when decoded, to name the namespace it is being read under, so it holds
/// that [`FaCacheNamespace`] rather than a name that must be compared again.
/// It serializes as the wire [`FaRequestEngineIdentity`] (`version`, `origin`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct FaRequestNamespace {
    namespace: FaCacheNamespace,
    origin: FaRequestEngineVersionOrigin,
}

impl Serialize for FaRequestNamespace {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Wire<'a> {
            version: &'a ReportedEngineName,
            origin: FaRequestEngineVersionOrigin,
        }
        Wire {
            version: self.namespace.name(),
            origin: self.origin,
        }
        .serialize(serializer)
    }
}

/// Expected main-tier word cardinality attached to one FA request.
///
/// This is a separate type because a raw response's payload cardinality is
/// meaningful only relative to the exact request that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct ExpectedFaWords(usize);

impl ExpectedFaWords {
    pub(super) const fn new(value: usize) -> Self {
        Self(value)
    }

    pub(super) const fn get(self) -> usize {
        self.0
    }
}

/// How the effective response relates to the engine selected by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FaEvidenceRoute {
    /// The selected engine produced the response directly.
    Direct,
    /// A retry engine produced the response after the primary engine met
    /// this input constraint: the reason is the constraint, never free text.
    Fallback {
        constraint: crate::worker::fa_result_v2::FaEngineConstraint,
    },
}

/// Raw worker response admitted against the request facts needed for use.
///
/// A fallback response is valid for the current run but cannot enter the
/// replay cache: its effective Whisper model version is not part of the
/// primary Wave request namespace. Only [`ReplayableFaRawEvidence`] crosses
/// the persistence boundary.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct FaRawEvidence {
    schema_version: u8,
    request_engine_identity: FaRequestNamespace,
    requested_engine: FaEngineName,
    effective_engine: FaEngineName,
    expected_words: ExpectedFaWords,
    cache_key: CacheKey,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoded_terminal_offset_ms: Option<DecodedTerminalOffset>,
    /// The constraint the fallback answered, written as its reason. Only
    /// fresh evidence can carry one: it never reaches the cache
    /// ([`Self::into_replayable`]).
    #[serde(serialize_with = "serialize_fallback_reason")]
    fallback_reason: Option<crate::worker::fa_result_v2::FaEngineConstraint>,
    response: ExecuteResponseV2,
    /// The response's timing payload, read once where the evidence was
    /// admitted. Derived from `response`, so never persisted.
    #[serde(skip)]
    payload: crate::chat_ops::nlp::FaRawResponse,
}

/// A fallback constraint as the reason evidence has always carried.
fn serialize_fallback_reason<S: serde::Serializer>(
    reason: &Option<crate::worker::fa_result_v2::FaEngineConstraint>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    reason
        .map(crate::worker::fa_result_v2::FaEngineConstraint::reason)
        .serialize(serializer)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFaRawEvidence {
    schema_version: u8,
    #[serde(default)]
    request_engine_identity: Option<FaRequestEngineIdentity>,
    requested_engine: FaEngineName,
    effective_engine: FaEngineName,
    expected_words: ExpectedFaWords,
    cache_key: CacheKey,
    #[serde(default)]
    decoded_terminal_offset_ms: Option<DecodedTerminalOffset>,
    fallback_reason: Option<String>,
    response: ExecuteResponseV2,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum FaRawEvidenceError {
    #[error("raw FA evidence has an incompatible decoded terminal limit")]
    InvalidDecodedTerminalLimit,
    #[error("forced-alignment raw evidence JSON is invalid: {0}")]
    InvalidJson(#[from] serde_json::Error),
    #[error("unsupported forced-alignment raw evidence schema version {0}")]
    SchemaVersion(u8),
    #[error("forced-alignment raw evidence schema {schema_version} has no engine identity")]
    MissingEngineIdentity { schema_version: u8 },
    #[error("legacy forced-alignment raw evidence unexpectedly carries a version identity")]
    UnexpectedLegacyEngineIdentity,
    #[error(
        "cached forced-alignment request namespace {cached} does not match selected worker version {current}"
    )]
    EngineVersionDrift {
        cached: ReportedEngineName,
        current: ReportedEngineName,
    },
    #[error(
        "cached forced-alignment evidence requested {cached:?}, not current engine {current:?}"
    )]
    RequestedEngineDrift {
        cached: FaEngineName,
        current: FaEngineName,
    },
    #[error(
        "cached forced-alignment evidence expected {cached} words, not current cardinality {current}"
    )]
    ExpectedWordsDrift { cached: usize, current: usize },
    #[error("cached forced-alignment evidence belongs to a different semantic cache key")]
    CacheKeyDrift,
    #[error(
        "cached forced-alignment evidence claims effective engine {cached:?}, but its payload proves {proven:?}"
    )]
    EffectiveEngineDrift {
        cached: FaEngineName,
        proven: FaEngineName,
    },
    /// The worker answered with a failure, classified by its protocol code
    /// where the response is read, so the transport decides retry or skip by
    /// matching the variant rather than the rendered message.
    #[error("forced-alignment worker returned an error: {0}")]
    WorkerFailure(crate::worker::fa_result_v2::FaWorkerFailure),
    #[error("forced-alignment worker returned the wrong task-result kind")]
    UnexpectedResult,
    #[error("indexed forced-alignment evidence cannot satisfy requested engine {0:?}")]
    IndexedEngineMismatch(FaEngineName),
    #[error(
        "indexed forced-alignment evidence contains {actual} timings for {expected} request words"
    )]
    WordCardinality { expected: usize, actual: usize },
    #[error("direct forced-alignment evidence was produced by a different engine")]
    UnexpectedDirectEngine,
    #[error("forced-alignment fallback did not change the effective engine")]
    IneffectiveFallback,
    #[error(transparent)]
    UnversionedFallbackEvidence(#[from] UnversionedFallbackEvidence),
}

/// Fallback evidence: valid for the run that produced it, never persisted.
///
/// Its own type because it is the ONE way [`FaRawEvidence::into_replayable`]
/// can refuse, so a caller matches it without an arm for the rest of
/// [`FaRawEvidenceError`], which closing admitted evidence cannot produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "forced-alignment fallback evidence is valid for this run but lacks a versioned effective-engine cache identity"
)]
pub(super) struct UnversionedFallbackEvidence;

/// Raw evidence proven safe to persist and replay.
///
/// Construction consumes admitted evidence and refuses fallback output. This
/// wrapper is the only raw-evidence type exposed to cache-writing code, so a
/// future caller cannot accidentally persist a response whose effective model
/// version is absent from the cache identity.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub(super) struct ReplayableFaRawEvidence(FaRawEvidence);

impl FaRawEvidence {
    /// Admit a newly returned worker response against its request facts.
    pub(super) fn admit_requested(
        response: &ExecuteResponseV2,
        requested_engine: FaEngineName,
        cache_namespace: &FaCacheNamespace,
        expected_words: ExpectedFaWords,
        cache_key: &CacheKey,
        route: FaEvidenceRoute,
    ) -> Result<Self, FaRawEvidenceError> {
        use crate::chat_ops::nlp::FaRawResponse;
        use crate::worker::fa_result_v2::FaPayloadRefusal;
        // The one read of the response: a failed response is the worker's
        // report, classified once, never evidence; a result for another task
        // is no evidence either. Alignment consumes the payload kept here.
        let payload = crate::worker::fa_result_v2::read_fa_payload(response).map_err(
            |refusal| match refusal {
                FaPayloadRefusal::Failed(failure) => FaRawEvidenceError::WorkerFailure(failure),
                FaPayloadRefusal::WrongResult(_) => FaRawEvidenceError::UnexpectedResult,
            },
        )?;
        let effective_engine = match &payload {
            FaRawResponse::IndexedWordLevel { indexed_timings } => {
                // An indexed payload carries a start AND an end per word, so
                // only an engine whose row says it reports word INTERVALS can
                // have produced it. Read from the table rather than compared
                // against a literal `Whisper`: the literal was right only for
                // as long as Whisper stayed the single token-onset engine, and
                // it is the failing engine's own row that the fallback policy
                // next door now reasons about.
                if requested_engine.timing_resolution() == FaTimingResolution::TokenOnsets {
                    return Err(FaRawEvidenceError::IndexedEngineMismatch(requested_engine));
                }
                if indexed_timings.len() != expected_words.get() {
                    return Err(FaRawEvidenceError::WordCardinality {
                        expected: expected_words.get(),
                        actual: indexed_timings.len(),
                    });
                }
                requested_engine
            }
            // The one literal left, and it is a WIRE fact rather than a
            // policy: `WhisperTokenTimingResult` is Whisper's own protocol
            // shape, named for it, and it is the ONLY token-onset payload the
            // worker protocol defines. Whichever engine was requested, a
            // response of this shape came from Whisper.
            //
            // This is what makes a fallback recognisable at all, since an
            // effective engine differing from the requested one is the whole
            // proof, and it is why the `const` block beside `FA_ENGINES`
            // refuses a fallback target that reports word intervals: such a
            // retry would return the indexed shape above, be credited to the
            // engine that was requested, and have its timings thrown away by
            // the `Fallback` arm below as an ineffective fallback.
            FaRawResponse::TokenLevel { .. } => FaEngineName::Whisper,
        };

        let fallback_reason = match route {
            FaEvidenceRoute::Direct if effective_engine == requested_engine => None,
            FaEvidenceRoute::Direct => return Err(FaRawEvidenceError::UnexpectedDirectEngine),
            FaEvidenceRoute::Fallback { .. } if effective_engine == requested_engine => {
                return Err(FaRawEvidenceError::IneffectiveFallback);
            }
            FaEvidenceRoute::Fallback { constraint } => Some(constraint),
        };

        Ok(Self {
            schema_version: FA_RAW_EVIDENCE_SCHEMA_VERSION,
            request_engine_identity: FaRequestNamespace {
                namespace: cache_namespace.clone(),
                origin: FaRequestEngineVersionOrigin::SelectedWorkerCapability,
            },
            requested_engine,
            effective_engine,
            expected_words,
            cache_key: cache_key.clone(),
            decoded_terminal_offset_ms: None,
            fallback_reason,
            response: response.clone(),
            payload,
        })
    }

    pub(super) fn retain_projection_window(mut self, window: FaProjectionWindow) -> Self {
        if let FaTimingResolution::TokenOnsets = self.effective_engine.timing_resolution()
            && let Some(offset) = window.decoded_offset()
        {
            self.schema_version = FA_RAW_EVIDENCE_WITH_DECODE_LIMIT;
            self.decoded_terminal_offset_ms = Some(offset);
        }
        self
    }

    pub(super) fn replay_window(
        &self,
        window: FaWindow,
    ) -> Result<FaProjectionWindow, FaRawEvidenceError> {
        match self.decoded_terminal_offset_ms {
            None => Ok(FaProjectionWindow::nominal(window)),
            Some(offset) => FaProjectionWindow::with_decoded_offset(window, offset)
                .ok_or(FaRawEvidenceError::InvalidDecodedTerminalLimit),
        }
    }

    /// Close fresh evidence into the persistence-capable state.
    pub(super) fn into_replayable(
        self,
    ) -> Result<ReplayableFaRawEvidence, UnversionedFallbackEvidence> {
        if self.fallback_reason.is_some() {
            return Err(UnversionedFallbackEvidence);
        }
        Ok(ReplayableFaRawEvidence(self))
    }

    #[cfg(test)]
    pub(super) const fn requested_engine(&self) -> FaEngineName {
        self.requested_engine
    }

    pub(super) const fn effective_engine(&self) -> FaEngineName {
        self.effective_engine
    }

    #[cfg(test)]
    pub(super) const fn expected_words(&self) -> ExpectedFaWords {
        self.expected_words
    }

    /// The timing payload read once at admission.
    pub(super) const fn payload(&self) -> &crate::chat_ops::nlp::FaRawResponse {
        &self.payload
    }

    #[cfg(test)]
    pub(super) const fn fallback_reason(
        &self,
    ) -> Option<crate::worker::fa_result_v2::FaEngineConstraint> {
        self.fallback_reason
    }
}

impl ReplayableFaRawEvidence {
    /// This reply can supply a decoded terminal limit to its derived timings.
    pub(super) const fn has_decoded_terminal_limit(&self) -> bool {
        self.0.decoded_terminal_offset_ms.is_some()
    }

    /// Decode persisted evidence only after proving it still matches the request.
    pub(super) fn decode(
        value: serde_json::Value,
        requested_engine: FaEngineName,
        cache_namespace: &FaCacheNamespace,
        expected_words: ExpectedFaWords,
        cache_key: &CacheKey,
    ) -> Result<Self, FaRawEvidenceError> {
        Self::decode_stored(
            value,
            requested_engine,
            cache_namespace,
            expected_words,
            cache_key,
            cache_key,
        )
    }

    /// Decode evidence the same request stored under the recording's earlier
    /// identity: admitted against the key it was stored under, exactly as
    /// [`Self::decode`] admits a current row, and returned under the current
    /// key, so it can be written forward there and replayed from it.
    pub(super) fn decode_carried(
        value: serde_json::Value,
        requested_engine: FaEngineName,
        cache_namespace: &FaCacheNamespace,
        expected_words: ExpectedFaWords,
        carried: crate::chat_ops::fa::CarriedKey<'_>,
    ) -> Result<Self, FaRawEvidenceError> {
        Self::decode_stored(
            value,
            requested_engine,
            cache_namespace,
            expected_words,
            carried.stored(),
            carried.current(),
        )
    }

    /// Admit a row stored under `stored_under` and hold it as the evidence of
    /// the request keyed `admitted_as`. The two differ only for a carried row,
    /// whose pair [`crate::chat_ops::fa::CarriedKey`] proves is one request.
    fn decode_stored(
        value: serde_json::Value,
        requested_engine: FaEngineName,
        cache_namespace: &FaCacheNamespace,
        expected_words: ExpectedFaWords,
        stored_under: &CacheKey,
        admitted_as: &CacheKey,
    ) -> Result<Self, FaRawEvidenceError> {
        let raw: RawFaRawEvidence = serde_json::from_value(value)?;
        let request_engine_identity = match (raw.schema_version, raw.request_engine_identity) {
            (1, None) => FaRequestEngineIdentity {
                version: cache_namespace.name().clone(),
                origin: FaRequestEngineVersionOrigin::LegacyCacheNamespace,
            },
            (1, Some(_)) => return Err(FaRawEvidenceError::UnexpectedLegacyEngineIdentity),
            (
                FA_RAW_EVIDENCE_SCHEMA_VERSION | FA_RAW_EVIDENCE_WITH_DECODE_LIMIT,
                Some(identity),
            ) => identity,
            (FA_RAW_EVIDENCE_SCHEMA_VERSION | FA_RAW_EVIDENCE_WITH_DECODE_LIMIT, None) => {
                return Err(FaRawEvidenceError::MissingEngineIdentity {
                    schema_version: raw.schema_version,
                });
            }
            (version, _) => return Err(FaRawEvidenceError::SchemaVersion(version)),
        };
        if &request_engine_identity.version != cache_namespace.name() {
            return Err(FaRawEvidenceError::EngineVersionDrift {
                cached: request_engine_identity.version,
                current: cache_namespace.name().clone(),
            });
        }
        // Proven equal just above, so the evidence holds the namespace it is
        // read under from here on.
        let request_engine_identity = FaRequestNamespace {
            namespace: cache_namespace.clone(),
            origin: request_engine_identity.origin,
        };
        if raw.requested_engine != requested_engine {
            return Err(FaRawEvidenceError::RequestedEngineDrift {
                cached: raw.requested_engine,
                current: requested_engine,
            });
        }
        if raw.expected_words != expected_words {
            return Err(FaRawEvidenceError::ExpectedWordsDrift {
                cached: raw.expected_words.get(),
                current: expected_words.get(),
            });
        }
        if &raw.cache_key != stored_under {
            return Err(FaRawEvidenceError::CacheKeyDrift);
        }

        // Fallback evidence is never persisted ([`FaRawEvidence::into_replayable`]),
        // so a stored reason is refused as the fallback evidence it would be.
        if raw.fallback_reason.is_some() {
            return Err(UnversionedFallbackEvidence.into());
        }
        let admitted = FaRawEvidence::admit_requested(
            &raw.response,
            requested_engine,
            cache_namespace,
            expected_words,
            admitted_as,
            FaEvidenceRoute::Direct,
        )?;
        if raw.effective_engine != admitted.effective_engine {
            return Err(FaRawEvidenceError::EffectiveEngineDrift {
                cached: raw.effective_engine,
                proven: admitted.effective_engine,
            });
        }
        match (raw.schema_version, raw.decoded_terminal_offset_ms) {
            (FA_RAW_EVIDENCE_WITH_DECODE_LIMIT, Some(_))
                if admitted.effective_engine.timing_resolution()
                    == FaTimingResolution::TokenOnsets => {}
            (1 | FA_RAW_EVIDENCE_SCHEMA_VERSION, None) => {}
            _ => return Err(FaRawEvidenceError::InvalidDecodedTerminalLimit),
        }
        let replayable = admitted.into_replayable()?;
        Ok(Self(FaRawEvidence {
            request_engine_identity,
            schema_version: if raw.schema_version == 1 {
                FA_RAW_EVIDENCE_SCHEMA_VERSION
            } else {
                raw.schema_version
            },
            decoded_terminal_offset_ms: raw.decoded_terminal_offset_ms,
            ..replayable.0
        }))
    }

    pub(super) fn into_inner(self) -> FaRawEvidence {
        self.0
    }

    pub(super) const fn requested_engine(&self) -> FaEngineName {
        self.0.requested_engine
    }

    /// The FA cache namespace this evidence was requested, and admitted,
    /// under.
    pub(super) const fn request_engine_version(&self) -> &FaCacheNamespace {
        &self.0.request_engine_identity.namespace
    }

    pub(super) const fn expected_words(&self) -> ExpectedFaWords {
        self.0.expected_words
    }

    pub(super) const fn cache_key(&self) -> &CacheKey {
        &self.0.cache_key
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{AudioPositionSeconds, DurationMs, NonNegativeSeconds};
    use crate::types::engines::FaEngineName;
    use crate::types::worker_v2::{
        ExecuteResponseV2, IndexedWordTimingResultV2, IndexedWordTimingV2, TaskResultV2,
        WhisperTokenTimingResultV2, WhisperTokenTimingV2, WorkerRequestIdV2,
    };

    fn cache_key(label: &str) -> CacheKey {
        CacheKey::from_content(label)
    }

    fn engine_version() -> FaCacheNamespace {
        FaCacheNamespace::for_test("test-fa-wave-v1")
    }

    #[test]
    fn admitted_raw_evidence_round_trips_without_losing_engine_or_cardinality() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-1"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![Some(IndexedWordTimingV2 {
                    start_ms: DurationMs(10),
                    end_ms: DurationMs(30),
                    confidence: Some(0.75),
                })],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("roundtrip"),
            FaEvidenceRoute::Direct,
        )
        .expect("valid indexed evidence");
        let encoded = serde_json::to_value(&evidence).expect("serialize evidence");
        let replayed = ReplayableFaRawEvidence::decode(
            encoded,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("roundtrip"),
        )
        .expect("decode evidence")
        .into_inner();

        assert_eq!(replayed.requested_engine(), FaEngineName::Wave2Vec);
        assert_eq!(replayed.effective_engine(), FaEngineName::Wave2Vec);
        assert_eq!(replayed.expected_words().get(), 1);
    }

    #[test]
    fn cached_evidence_for_a_different_requested_engine_is_refused() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-2"),
            TaskResultV2::WhisperTokenTimingResult(WhisperTokenTimingResultV2 {
                attention_capture: None,
                tokens: vec![WhisperTokenTimingV2 {
                    text: "hello".to_owned(),
                    time_s: AudioPositionSeconds::try_from(0.1).expect("fixture onset"),
                }],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );
        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Whisper,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("engine-drift"),
            FaEvidenceRoute::Direct,
        )
        .expect("valid token evidence");

        let error = ReplayableFaRawEvidence::decode(
            serde_json::to_value(evidence).expect("serialize evidence"),
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("engine-drift"),
        )
        .expect_err("a key for another engine cannot admit this evidence");

        assert!(matches!(
            error,
            FaRawEvidenceError::RequestedEngineDrift { .. }
        ));
    }

    #[test]
    fn indexed_raw_evidence_with_wrong_word_cardinality_is_refused() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-3"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let error = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("cardinality"),
            FaEvidenceRoute::Direct,
        )
        .expect_err("short indexed evidence must not become replayable");

        assert!(matches!(error, FaRawEvidenceError::WordCardinality { .. }));
    }

    #[test]
    fn cached_evidence_for_a_different_semantic_key_is_refused() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-4"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![None],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );
        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("first-group"),
            FaEvidenceRoute::Direct,
        )
        .expect("valid indexed evidence");

        let error = ReplayableFaRawEvidence::decode(
            serde_json::to_value(evidence).expect("serialize evidence"),
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("second-group"),
        )
        .expect_err("same-cardinality evidence from another group must not replay");

        assert!(matches!(error, FaRawEvidenceError::CacheKeyDrift));
    }

    #[test]
    fn fallback_route_is_usable_now_but_cannot_enter_the_replay_cache() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-fallback"),
            TaskResultV2::WhisperTokenTimingResult(WhisperTokenTimingResultV2 {
                attention_capture: None,
                tokens: vec![WhisperTokenTimingV2 {
                    text: "hello".to_owned(),
                    time_s: AudioPositionSeconds::try_from(0.1).expect("fixture onset"),
                }],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );
        let key = cache_key("fallback");
        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &key,
            FaEvidenceRoute::Fallback {
                constraint: crate::worker::fa_result_v2::FaEngineConstraint::CtcTargetsTooLong,
            },
        )
        .expect("valid fallback evidence");

        assert_eq!(evidence.effective_engine(), FaEngineName::Whisper);
        assert_eq!(
            evidence.fallback_reason(),
            Some(crate::worker::fa_result_v2::FaEngineConstraint::CtcTargetsTooLong)
        );
        assert_eq!(
            serde_json::to_value(&evidence).expect("serialize")["fallback_reason"],
            "targets length is too long for CTC",
            "the reason is written in the vocabulary evidence has always used"
        );
        assert_eq!(
            evidence
                .into_replayable()
                .expect_err("fallback evidence has no effective-model cache identity"),
            UnversionedFallbackEvidence
        );
    }

    #[test]
    fn direct_route_cannot_hide_an_effective_engine_change() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-unlabelled-fallback"),
            TaskResultV2::WhisperTokenTimingResult(WhisperTokenTimingResultV2 {
                attention_capture: None,
                tokens: Vec::new(),
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        let error = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("unlabelled-fallback"),
            FaEvidenceRoute::Direct,
        )
        .expect_err("a fallback response needs an explicit fallback route");

        assert!(matches!(error, FaRawEvidenceError::UnexpectedDirectEngine));
    }

    /// An interval payload is refused for every engine the table says reports
    /// token onsets, and admitted for every engine it says reports intervals.
    ///
    /// A ROUNDTRIP between `FA_ENGINES` and the admission that reads it, which
    /// no signature pins: the row states a resolution, and only running the
    /// admission shows that a payload of the other shape is refused rather
    /// than credited to the engine that cannot have produced it.
    ///
    /// Written as a loop over the roster rather than as
    /// `FaEngineName::Whisper`, because naming one engine here would be the
    /// very defect it exists to catch: this refusal WAS a literal `Whisper`
    /// comparison, which was correct only for as long as Whisper stayed the
    /// single token-onset engine.
    #[test]
    fn an_interval_payload_is_refused_for_every_token_onset_engine() {
        use crate::types::engines::{FaTimingResolution, SelectableEngine};

        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-interval-shape"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![None],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );

        for engine in FaEngineName::ALL.iter().copied() {
            let admitted = FaRawEvidence::admit_requested(
                &response,
                engine,
                &engine_version,
                ExpectedFaWords::new(1),
                &cache_key("interval-shape"),
                FaEvidenceRoute::Direct,
            );
            match engine.timing_resolution() {
                FaTimingResolution::TokenOnsets => assert!(
                    matches!(
                        admitted,
                        Err(FaRawEvidenceError::IndexedEngineMismatch(refused))
                            if refused == engine
                    ),
                    "{engine:?} reports token onsets, so an indexed interval payload \
                     cannot be its own work and must not be admitted as it",
                ),
                FaTimingResolution::WordIntervals => {
                    let evidence =
                        admitted.expect("an interval engine's own payload shape must be admitted");
                    assert_eq!(evidence.effective_engine(), engine);
                }
            }
        }
    }

    #[test]
    fn schema_two_evidence_is_refused_after_worker_version_drift() {
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-version-drift"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![None],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );
        let admitted_version = FaCacheNamespace::for_test("test-fa-wave-v1");
        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &admitted_version,
            ExpectedFaWords::new(1),
            &cache_key("version-drift"),
            FaEvidenceRoute::Direct,
        )
        .expect("fixture evidence is valid");

        let error = ReplayableFaRawEvidence::decode(
            serde_json::to_value(evidence).expect("serialize evidence"),
            FaEngineName::Wave2Vec,
            &FaCacheNamespace::for_test("test-fa-wave-v2"),
            ExpectedFaWords::new(1),
            &cache_key("version-drift"),
        )
        .expect_err("evidence from another worker version must not replay");

        assert!(matches!(
            error,
            FaRawEvidenceError::EngineVersionDrift { .. }
        ));
    }

    #[test]
    fn schema_one_evidence_retains_its_weaker_cache_namespace_origin() {
        let engine_version = engine_version();
        let response = ExecuteResponseV2::success(
            WorkerRequestIdV2::from("fa-raw-schema-one"),
            TaskResultV2::IndexedWordTimingResult(IndexedWordTimingResultV2 {
                indexed_timings: vec![None],
            }),
            NonNegativeSeconds::try_from(0.01).expect("fixture elapsed"),
        );
        let evidence = FaRawEvidence::admit_requested(
            &response,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("schema-one"),
            FaEvidenceRoute::Direct,
        )
        .expect("fixture evidence is valid");
        let mut encoded = serde_json::to_value(evidence).expect("serialize evidence");
        let object = encoded.as_object_mut().expect("evidence object");
        object.insert("schema_version".to_owned(), serde_json::json!(1));
        object.remove("request_engine_identity");

        let replayed = ReplayableFaRawEvidence::decode(
            encoded,
            FaEngineName::Wave2Vec,
            &engine_version,
            ExpectedFaWords::new(1),
            &cache_key("schema-one"),
        )
        .expect("schema-one evidence was already selected by exact cache namespace")
        .into_inner();

        assert_eq!(
            replayed.request_engine_identity.origin,
            FaRequestEngineVersionOrigin::LegacyCacheNamespace
        );
    }
}
