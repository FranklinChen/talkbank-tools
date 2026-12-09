//! Worker protocol V2 schema types shared across batchalign crates.
//!
//! These types define the next worker boundary described in
//! `book/src/batchalign/developer/worker-protocol-v2.md`. Unlike the current
//! JSON-lines protocol in [`super::worker`], this schema is intentionally
//! staged for migration:
//!
//! - the types are drift-tested against Python
//! - canonical fixtures live under `tests/fixtures/worker_protocol_v2/`
//! - production code now dispatches FA, ASR, and speaker requests through
//!   these typed envelopes, while the remaining tasks are still staged
//!
//! The design goal is to keep Python as a thin model host while Rust owns
//! preprocessing, postprocessing, document semantics, and cache policy.
//!
//! ## Timing field validation contract
//!
//! Several response structs carry floating-point or integer timing fields
//! (`start_s`, `end_s`, `time_s`, `start_ms`, `end_ms`).  On the Python side,
//! Pydantic V2 models in `_types_v2.py` enforce upstream validation:
//! non-finite values (NaN, ±Inf) are rejected, and reversed ranges
//! (`start > end`) are rejected via `@model_validator`.  Rust deserializes
//! these fields permissively: `serde_json` will accept any valid JSON number
//!, because the Python worker has already sanitised the data before it
//! reaches the wire.  If a new producer is added that bypasses Python
//! validation, Rust-side checks must be added to the affected structs.

use serde::{Deserialize, Serialize};

use crate::api::{
    AudioPositionSeconds, LanguageCode3, NumSpeakers, PositiveSeconds, WorkerLanguage,
};
use crate::worker::WorkerPid;

string_id!(
    /// Stable identifier for one V2 protocol request/response pair.
    pub WorkerRequestIdV2
);

string_id!(
    /// Stable identifier for one prepared worker artifact.
    pub WorkerArtifactIdV2
);

string_id!(
    /// Filesystem path to a prepared worker artifact.
    pub WorkerArtifactPathV2
);

string_id!(
    /// Caller-chosen name for one span of a speaker-embedding request.
    ///
    /// Echoed verbatim in the response so the control plane pairs an outcome
    /// with the span it asked about BY NAME. Pairing two sequences by position
    /// is the shape that silently attributes one speaker's acoustic evidence
    /// to another utterance, and no arity check catches a reordering.
    pub SpeakerEmbeddingSpanIdV2
);

numeric_id!(
    /// Worker protocol major version.
    pub WorkerProtocolVersionV2(u16) [Eq]
);

numeric_id!(
    /// Audio sample rate in Hz carried by prepared artifacts.
    pub SampleRateHzV2(u32) [Eq]
);

numeric_id!(
    /// Number of channels in a prepared audio artifact.
    pub ChannelCountV2(u16) [Eq]
);

numeric_id!(
    /// Number of audio frames in a prepared artifact.
    pub FrameCountV2(u64) [Eq]
);

numeric_id!(
    /// Byte offset inside a prepared artifact file.
    pub ByteOffsetV2(u64) [Eq]
);

numeric_id!(
    /// Byte length inside a prepared artifact file.
    pub ByteLengthV2(u64) [Eq]
);

/// Wall-clock decode budget for one ASR request, in seconds.
///
/// Named apart from a bare `NonNegativeSeconds` length because this quantity
/// carries a specific provenance contract: it is derived once, at
/// request-build time, from the audio's own duration and
/// [`DEADLINE_REALTIME_FACTOR`], and it is the value both the Python
/// decode loop (`_qwen_chunking.DecodeBudget`) and the Rust transport
/// ceiling (`TaskRequestV2::transport_timeout`) are computed
/// FROM. A generic duration carries no such contract, so reusing one
/// here would let a caller pass an unrelated seconds value where this
/// one is required.
///
/// HAND-WRITTEN rather than built with `numeric_id!`: that macro gives its
/// type a PUBLIC inner field plus `From<f64>` and `Default` (a zero budget
/// any caller could construct from nothing), which would make the "only
/// sanctioned constructor" claim on [`Self::for_audio`] false -- a
/// `DecodeBudgetSeconds(1.0)` or `DecodeBudgetSeconds::default()` written
/// anywhere in the crate would compile and produce a budget with no
/// audio duration behind it. The field here is private; [`Self::for_audio`]
/// and [`Self::for_duration_ms`] are the only ways to construct one, and
/// [`Self::as_seconds`] is the only way to read one back out.
///
/// The tuple constructor is unreachable from outside this module (proved
/// by the `compile_fail` doctest below); `Default` and `From<f64>` are
/// proved absent crate-wide by a `static_assertions::assert_not_impl_any!`
/// beneath this type, which runs on every `cargo test --lib`.
///
/// ```compile_fail
/// use batchalign_types::worker_v2::DecodeBudgetSeconds;
/// // The inner field is private: this must not compile from outside
/// // `batchalign_types::worker_v2::requests`.
/// let _ = DecodeBudgetSeconds(1.0);
/// ```
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    PartialOrd,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct DecodeBudgetSeconds(f64);

// Compile-time proof, checked on every `cargo test`/`cargo check --tests`
// (dev-dependency, so `#[cfg(test)]`; the plain `cargo build`/library path
// does not compile this crate's dev-dependencies at all): neither
// `Default` nor `From<f64>` exists for this type. Either would let a
// caller fabricate a budget with no audio duration behind it -- `Default`
// a silent zero, `From<f64>` an arbitrary one -- exactly the hole
// `numeric_id!` used to leave open. If either is ever (re)implemented,
// this line stops compiling, immediately, the next time anyone runs
// `cargo test -p batchalign-types --lib` (already one of this crate's
// standing gates, not a separate harness to remember).
#[cfg(test)]
static_assertions::assert_not_impl_any!(DecodeBudgetSeconds: Default, From<f64>);

/// Wall-clock decode-budget seconds per second of audio.
///
/// Must equal Python's `DEADLINE_REALTIME_FACTOR` in
/// `batchalign/inference/languages/cantonese/_qwen_chunking.py`
/// (`_MEASURED_REALTIME_FACTOR * _REALTIME_FACTOR_SAFETY_MARGIN` there).
/// The two definitions are pinned together by a conformance test in
/// `batchalign/tests/test_ipc_type_conformance.py`
/// (`test_decode_budget_realtime_factor_matches_rust`) rather than by a
/// single generated source: the Python V2 models are deliberately
/// hand-written (see `scripts/generate_ipc_types.sh`), so there is no
/// existing codegen seam that would carry a bare numeric constant across
/// the language boundary. Update both together.
pub const DEADLINE_REALTIME_FACTOR: f64 = 12.8;

/// Seconds added atop a request's own decode budget when deriving the
/// worker-transport read timeout.
///
/// The decode budget alone bounds only the model's own decode loop; the
/// transport ceiling additionally has to cover audio load, alignment
/// postprocessing, and IPC framing around that loop, so it must always be
/// strictly larger than the budget it was computed from.
pub const TRANSPORT_CEILING_MARGIN: PositiveSeconds = PositiveSeconds::literal::<300>();

/// Transport ceiling used for an ASR request whose audio duration is not
/// knowable to Rust before dispatch (a provider-media request whose file
/// could not be probed).
///
/// Generous on purpose, the same posture the flat 1800s ceiling this
/// replaces used to take for every request: this is a fallback for the
/// case where [`DecodeBudgetSeconds`] genuinely cannot be derived, not a
/// normal-case value, so it errs toward "wait longer" rather than toward a
/// tight number a real long file could exceed.
pub const PROVIDER_MEDIA_ASR_TRANSPORT_CEILING: PositiveSeconds =
    PositiveSeconds::literal::<3600>();

impl DecodeBudgetSeconds {
    /// Derive a request's decode budget from a prepared audio artifact's
    /// own duration.
    ///
    /// The only sanctioned constructor: every caller with a known audio
    /// duration goes through this so the budget and the realtime factor it
    /// was computed from can never drift apart at different call sites. A
    /// zero sample rate (never a real artifact, but not excluded by
    /// [`SampleRateHzV2`]'s own type) yields a zero budget rather than
    /// dividing by zero.
    #[must_use]
    pub fn for_audio(frame_count: FrameCountV2, sample_rate_hz: SampleRateHzV2) -> Self {
        let audio_seconds = if sample_rate_hz.0 == 0 {
            0.0
        } else {
            frame_count.0 as f64 / f64::from(sample_rate_hz.0)
        };
        Self(audio_seconds * DEADLINE_REALTIME_FACTOR)
    }

    /// Derive a request's decode budget from a probed duration in
    /// milliseconds (the shape [`crate::api::DurationMs`]-probing call
    /// sites already have).
    #[must_use]
    pub fn for_duration_ms(duration_ms: u64) -> Self {
        Self((duration_ms as f64 / 1000.0) * DEADLINE_REALTIME_FACTOR)
    }

    /// The transport read-timeout ceiling for a request carrying this
    /// budget: the budget itself plus the named margin, rounded up to the
    /// next whole second so the transport is never shorter than the
    /// fractional-second budget it was computed from.
    #[must_use]
    pub const fn transport_ceiling(self) -> PositiveSeconds {
        let budget_seconds = self.as_seconds().max(0.0).ceil() as u64;
        TRANSPORT_CEILING_MARGIN.saturating_add_seconds(budget_seconds)
    }

    /// The budget's raw seconds value.
    ///
    /// The only sanctioned way to read a budget back out: needed by
    /// `transport_ceiling_seconds` above and by the `PyO3` bridge
    /// (`batchalign-pyo3::worker_asr_exec`), which forwards this number
    /// to Python's `AsrBatchItem.decode_budget_seconds` verbatim. A read
    /// accessor does not reopen the construction hole the private field
    /// closes: it cannot manufacture a budget, only report one that was
    /// already built by `for_audio` or `for_duration_ms`.
    #[must_use]
    pub const fn as_seconds(self) -> f64 {
        self.0
    }
}

/// Worker role selected during the protocol handshake.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkerKindV2 {
    /// Stateless inference worker process.
    Infer,
}

/// High-level V2 task family.
#[derive(
    Debug,
    Clone,
    Copy,
    Serialize,
    Deserialize,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum InferenceTaskV2 {
    /// Morphosyntax tagging.
    Morphosyntax,
    /// Word segmentation of Han-character text.
    WordSegmentation,
    /// Utterance segmentation.
    Utseg,
    /// Machine translation.
    Translate,
    /// Coreference annotation.
    Coref,
    /// Automatic speech recognition.
    Asr,
    /// Forced alignment.
    ForcedAlignment,
    /// Speaker diarization.
    Speaker,
    /// Speaker embedding over named spans of one prepared recording.
    SpeakerEmbedding,
    /// Universal Dependencies pieces of transcriber words, hosted by the
    /// morphosyntax worker.
    UdPieces,
    /// `OpenSMILE` feature extraction.
    Opensmile,
    /// AVQI feature extraction.
    Avqi,
}

/// ASR backend selected by the Rust control plane.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AsrBackendV2 {
    /// Local Whisper runtime hosted in Python.
    LocalWhisper,
    /// `HuggingFace` Whisper community fine-tune, resolved per-language.
    /// The same worker-side ``WhisperASRHandle`` hosts the model; this
    /// enum variant exists so the control-plane pool key and the worker
    /// bootstrap can select the fine-tune loader over the stock loader.
    WhisperHub,
    /// Tencent Cantonese ASR provider.
    HkTencent,
    /// Aliyun Cantonese ASR provider.
    HkAliyun,
    /// `FunASR` Cantonese provider.
    HkFunaudio,
    /// Qwen3-ASR Cantonese provider (local model via qwen-asr package).
    HkQwen,
    /// Rev.AI provider.
    Revai,
}

impl AsrBackendV2 {
    /// Every backend the ASR wire can name.
    ///
    /// THE owner of "which ASR backends exist", for the same reason
    /// [`FaBackendV2::ALL`] is: the fixture-coverage test used to iterate four
    /// string literals, so three of these seven had no request fixture and
    /// nothing said so.
    pub const ALL: [Self; 7] = [
        Self::LocalWhisper,
        Self::WhisperHub,
        Self::HkTencent,
        Self::HkAliyun,
        Self::HkFunaudio,
        Self::HkQwen,
        Self::Revai,
    ];
}

/// Forced-alignment backend selected by the Rust control plane.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FaBackendV2 {
    /// Whisper token-timestamp alignment.
    Whisper,
    /// MMS `Wave2Vec` forced alignment.
    Wave2vec,
    /// Cantonese `Wave2Vec` forced alignment.
    Wav2vecCanto,
    /// Qwen3 forced alignment, the standalone form of the aligner the
    /// Qwen3-ASR engine loads for its own word timestamps.
    Qwen3,
}

impl FaBackendV2 {
    /// Every backend the FA wire can name.
    ///
    /// THE owner of "which FA backends exist" for tests that must cover the
    /// whole matrix. The fixture-coverage test in
    /// `crates/batchalign/tests/worker_protocol_matrix.rs` iterates this
    /// instead of a hand-written list of three literals, which is how a fourth
    /// backend came to have no request fixture while the test stayed green.
    pub const ALL: [Self; 4] = [
        Self::Whisper,
        Self::Wave2vec,
        Self::Wav2vecCanto,
        Self::Qwen3,
    ];
}

/// Speaker diarization backend selected by Rust: the engine AND, for the
/// hosted engine, the model, because evidence from two models is not the same
/// evidence (the cache namespace, the turns' `source` label and the provider's
/// `model` parameter are all derived from this one value).
///
/// This is the live wire spelling only. What is persisted (cache keys and
/// speaker traces) has its own record type in the speaker evidence cache,
/// which keeps the spelling Precision-2 had before Precision-3 existed.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub enum SpeakerBackendV2 {
    /// pyannoteAI hosted diarization, model Precision-3 (released by
    /// pyannoteAI 2026-09-17). Requested with `turnLevelConfidence`.
    #[serde(rename = "pyannote_ai_precision_3")]
    PyannoteAiPrecision3,
    /// pyannoteAI hosted diarization, model Precision-2. Its provider request
    /// is byte-identical to the one sent before Precision-3 was selectable.
    #[serde(rename = "pyannote_ai_precision_2")]
    PyannoteAiPrecision2,
    /// Local pyannote diarization (the TalkBank-pinned community graph).
    #[serde(rename = "pyannote")]
    Pyannote,
}

impl SpeakerBackendV2 {
    /// Every backend the speaker wire can name.
    ///
    /// THE owner of "which speaker backends exist"; the fixture-coverage test
    /// iterated two literals and so never noticed that the DEFAULT engine,
    /// `pyannote_ai`, had no request fixture.
    pub const ALL: [Self; 3] = [
        Self::PyannoteAiPrecision3,
        Self::PyannoteAiPrecision2,
        Self::Pyannote,
    ];

    /// How the worker runs this backend: which loaded host, and what that
    /// host is told with each call. The one place a backend is split into
    /// host and what the host is asked.
    pub const fn host_call(self) -> SpeakerHostCallV2 {
        match self {
            Self::PyannoteAiPrecision3 => {
                SpeakerHostCallV2::PyannoteAi(PyannoteAiModelV2::Precision3.job_options())
            }
            Self::PyannoteAiPrecision2 => {
                SpeakerHostCallV2::PyannoteAi(PyannoteAiModelV2::Precision2.job_options())
            }
            Self::Pyannote => SpeakerHostCallV2::Pyannote,
        }
    }

    /// The loaded host that serves this backend.
    pub const fn runtime(self) -> SpeakerRuntimeV2 {
        self.host_call().runtime()
    }
}

/// A pyannoteAI model, spelled as the provider's `model` parameter spells it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PyannoteAiModelV2 {
    /// Precision-3, requested with turn-level confidence.
    #[serde(rename = "precision-3")]
    Precision3,
    /// Precision-2.
    #[serde(rename = "precision-2")]
    Precision2,
}

impl PyannoteAiModelV2 {
    /// What BA3 asks pyannoteAI for on a job of this model: the one place
    /// that decides it. The Python client sends exactly these options'
    /// [`PyannoteAiJobOptionsV2::provider_keys`], the speaker cache namespace
    /// is derived from them, and the provider-turn dump records them.
    ///
    /// Precision-3 asks for turn-level confidence and the three frame-level
    /// scores (Franklin, 2026-12-09, before the first Precision-3 deploy, so
    /// no Precision-3 evidence is paid for twice). Precision-2 asks for
    /// neither, so its request body is byte-identical to the one sent before
    /// Precision-3 existed and the Precision-2 evidence already paid for
    /// still replays.
    pub const fn job_options(self) -> PyannoteAiJobOptionsV2 {
        PyannoteAiJobOptionsV2(match self {
            Self::Precision3 => PyannoteAiJobAskV2::Precision3 {
                turn_level_confidence: PyannoteAiTurnConfidenceV2::Requested,
                frame_scores: PyannoteAiFrameScoresV2::Requested,
            },
            Self::Precision2 => PyannoteAiJobAskV2::Precision2 {
                turn_level_confidence: PyannoteAiTurnConfidenceV2::NotRequested,
            },
        })
    }
}

/// Whether a pyannoteAI job asks for `turnLevelConfidence`: a per-speaker
/// 0-100 confidence on each overlapping `diarization` turn (pyannoteAI API
/// reference; measured 2026-12-09 present on `diarization`, absent from
/// `exclusiveDiarization`).
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PyannoteAiTurnConfidenceV2 {
    /// The request carries `"turnLevelConfidence": true`.
    Requested,
    /// The request does not carry the key.
    NotRequested,
}

/// Whether a Precision-3 job asks for the three frame-level scores together:
/// `speechProbability`, `crosstalkProbability` and `speakerProbability`,
/// each 0-100 on one shared 20 ms axis (pyannoteAI API reference and its
/// "Output Scores" tutorial, read 2026-12-09). The API offers them on
/// Precision-3 only, so only [`PyannoteAiJobAskV2::Precision3`] carries this
/// choice. Measured 2026-12-09 on pyannoteAI's 79.3 s public sample with two
/// speakers: 43.2 KB of compact JSON, about 2 MB per recording-hour. Billing
/// is unconfirmed: the pricing page lists no surcharge, but no invoice line
/// for a job that asked for them has been seen.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PyannoteAiFrameScoresV2 {
    /// The request carries all three keys as `true`.
    Requested,
    /// The request carries none of them.
    NotRequested,
}

/// What a pyannoteAI job asks for, per model: Precision-2 has no frame-score
/// choice, because the API refuses it there. Anyone may build one to match
/// on, but only [`PyannoteAiModelV2::job_options`] turns one into the
/// [`PyannoteAiJobOptionsV2`] a request is sent and keyed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyannoteAiJobAskV2 {
    /// A Precision-3 job.
    Precision3 {
        /// Whether it asks for turn-level confidence.
        turn_level_confidence: PyannoteAiTurnConfidenceV2,
        /// Whether it asks for the frame-level scores.
        frame_scores: PyannoteAiFrameScoresV2,
    },
    /// A Precision-2 job.
    Precision2 {
        /// Whether it asks for turn-level confidence.
        turn_level_confidence: PyannoteAiTurnConfidenceV2,
    },
}

/// What BA3 asks pyannoteAI for on one job. Its field is private and its
/// only constructor is [`PyannoteAiModelV2::job_options`], so a job cannot
/// ask for something its model's choice does not.
///
/// Serializes in BA3's own spelling, one field per option (`model`,
/// `turn_level_confidence`, `speech_probability`, `crosstalk_probability`,
/// `speaker_probability`, each `requested` or `not_requested`), for the
/// evidence it is recorded in; [`Self::provider_keys`] is the provider's
/// spelling of the same choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PyannoteAiJobOptionsV2(PyannoteAiJobAskV2);

impl PyannoteAiJobOptionsV2 {
    /// What the job asks for, to match on.
    pub const fn ask(self) -> PyannoteAiJobAskV2 {
        self.0
    }

    /// The model the job runs.
    pub const fn model(self) -> PyannoteAiModelV2 {
        match self.0 {
            PyannoteAiJobAskV2::Precision3 { .. } => PyannoteAiModelV2::Precision3,
            PyannoteAiJobAskV2::Precision2 { .. } => PyannoteAiModelV2::Precision2,
        }
    }

    /// Whether the job asks for turn-level confidence.
    pub const fn turn_level_confidence(self) -> PyannoteAiTurnConfidenceV2 {
        match self.0 {
            PyannoteAiJobAskV2::Precision3 {
                turn_level_confidence,
                ..
            }
            | PyannoteAiJobAskV2::Precision2 {
                turn_level_confidence,
            } => turn_level_confidence,
        }
    }

    /// Whether the job asks for the frame-level scores: never on
    /// Precision-2, where the API does not offer them.
    pub const fn frame_scores(self) -> PyannoteAiFrameScoresV2 {
        match self.0 {
            PyannoteAiJobAskV2::Precision3 { frame_scores, .. } => frame_scores,
            PyannoteAiJobAskV2::Precision2 { .. } => PyannoteAiFrameScoresV2::NotRequested,
        }
    }

    /// These options as the keys of pyannoteAI's diarize request body,
    /// which the Python client merges unchanged: `model`, and each option
    /// key as `true` only when it is requested.
    pub const fn provider_keys(self) -> PyannoteAiProviderKeysV2 {
        let frame_scores = matches!(self.frame_scores(), PyannoteAiFrameScoresV2::Requested);
        PyannoteAiProviderKeysV2 {
            model: self.model(),
            turn_level_confidence: matches!(
                self.turn_level_confidence(),
                PyannoteAiTurnConfidenceV2::Requested
            ),
            speech_probability: frame_scores,
            crosstalk_probability: frame_scores,
            speaker_probability: frame_scores,
        }
    }
}

impl Serialize for PyannoteAiJobOptionsV2 {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        /// The options in BA3's spelling, one field per provider option, so
        /// a reader sees the request state of each without knowing which
        /// options travel together.
        #[derive(Serialize)]
        struct Record {
            model: PyannoteAiModelV2,
            turn_level_confidence: PyannoteAiTurnConfidenceV2,
            speech_probability: PyannoteAiFrameScoresV2,
            crosstalk_probability: PyannoteAiFrameScoresV2,
            speaker_probability: PyannoteAiFrameScoresV2,
        }
        let frame_scores = self.frame_scores();
        Record {
            model: self.model(),
            turn_level_confidence: self.turn_level_confidence(),
            speech_probability: frame_scores,
            crosstalk_probability: frame_scores,
            speaker_probability: frame_scores,
        }
        .serialize(serializer)
    }
}

/// [`PyannoteAiJobOptionsV2`] in the provider's own request-body spelling.
/// Serialize-only: it is written once, at the Python boundary, and never
/// read back. A `false` option is left out rather than sent, which is what
/// keeps the Precision-2 body as it always was.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct PyannoteAiProviderKeysV2 {
    model: PyannoteAiModelV2,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    turn_level_confidence: bool,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    speech_probability: bool,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    crosstalk_probability: bool,
    #[serde(skip_serializing_if = "core::ops::Not::not")]
    speaker_probability: bool,
}

/// A speaker backend split into the host that runs it and what that host is
/// told: the hosted client is told the job's options; the local pipeline is
/// told nothing beyond the audio and the count. Not on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerHostCallV2 {
    /// The pyannoteAI client, asked for these options.
    PyannoteAi(PyannoteAiJobOptionsV2),
    /// The local pyannote pipeline.
    Pyannote,
}

impl SpeakerHostCallV2 {
    /// The loaded host this call goes to.
    pub const fn runtime(self) -> SpeakerRuntimeV2 {
        match self {
            Self::PyannoteAi(_) => SpeakerRuntimeV2::PyannoteAi,
            Self::Pyannote => SpeakerRuntimeV2::Pyannote,
        }
    }
}

/// The worker host a speaker backend runs on, as the Python worker's loaded
/// diarization host names itself. Distinct from [`SpeakerBackendV2`]: a host
/// is a load, and one load (the hosted API client) serves several models.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerRuntimeV2 {
    /// The pyannoteAI API client; nothing is loaded.
    PyannoteAi,
    /// The local pyannote pipeline.
    Pyannote,
}

/// Speaker-embedding backend selected by the Rust control plane.
///
/// One variant today, and deliberately an enum rather than an implied
/// constant: the wire already has to say which acoustic model produced a
/// vector, because vectors from two models are not comparable and a cache that
/// could not tell them apart would replay one against the other.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerEmbeddingBackendV2 {
    /// The embedding node of the released local Pyannote model graph.
    Pyannote,
}

impl SpeakerEmbeddingBackendV2 {
    /// The serde spelling, written out so the worker's `speaker_embedding`
    /// engine override can name the model without a JSON round trip.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Pyannote => "pyannote",
        }
    }

    /// Parse [`Self::wire_name`], or `None` for any other spelling.
    #[must_use]
    pub fn from_wire_name(name: &str) -> Option<Self> {
        match name {
            "pyannote" => Some(Self::Pyannote),
            _ => None,
        }
    }
}

/// Small artifact-kind vocabulary advertised in task capabilities.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkerAttachmentKindV2 {
    /// File-backed prepared PCM audio.
    PreparedAudio,
    /// File-backed prepared text/JSON.
    PreparedText,
    /// Inline JSON attachment carried inside the envelope.
    InlineJson,
    /// Provider-local media path that Rust still has not replaced.
    ProviderMedia,
    /// Previously submitted provider job identifier.
    SubmittedJob,
}

/// PCM encoding used for prepared audio artifacts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreparedAudioEncodingV2 {
    /// Little-endian float32 PCM frames.
    PcmF32le,
}

/// Encoding used for prepared text artifacts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreparedTextEncodingV2 {
    /// UTF-8 JSON text stored on disk.
    Utf8Json,
}

/// Error category for protocol-level failures.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProtocolErrorCodeV2 {
    /// Worker/runtime does not understand the requested protocol version.
    UnsupportedProtocol,
    /// Request payload shape was invalid for the task.
    InvalidPayload,
    /// Required attachment was not supplied.
    MissingAttachment,
    /// Attachment existed logically but could not be read.
    AttachmentUnreadable,
    /// Model or SDK runtime for the task is unavailable.
    ModelUnavailable,
    /// Runtime failed while executing the task.
    RuntimeFailure,
    /// Inference ran, but its generated result cannot become valid evidence.
    /// Distinct from malformed input and transient runtime failures.
    ModelOutputInvalid,
    /// The provider refused execution because its quota/resource pack is
    /// exhausted. Requires account intervention, not input repair or retry.
    ProviderQuotaExhausted,
    /// A pinned Hugging Face Hub artifact refused this machine's request: a
    /// gated repository requiring accepted terms, a missing/invalid token,
    /// or no cached copy while offline. Distinct from `RuntimeFailure` so
    /// callers can categorize it as a configuration/credential condition on
    /// the OPERATOR's machine rather than a batchalign defect.
    ModelAccessDenied,
    /// The worker has no pipeline for the requested language: its Stanza
    /// catalog lacks the language, or lacks a processor the task needs.
    /// Distinct from `InvalidPayload` (the request was well formed) and from
    /// `RuntimeFailure` (nothing ran): the same request fails identically on
    /// every retry until the worker's catalog changes.
    UnsupportedLanguage,
    /// A model or catalog download the task needed failed in transit (a
    /// connection, a timeout, the Hub's own outage). The worker
    /// configuration is sound and a later attempt may get through, so it is
    /// retried; distinct from `ModelAccessDenied`, which a retry cannot fix.
    ModelDownloadFailed,
    /// The accelerator ran out of memory while running the task
    /// (`torch.OutOfMemoryError`). The input is not at fault: the same
    /// request may fit once concurrent work releases memory.
    DeviceOutOfMemory,
}

impl ProtocolErrorCodeV2 {
    /// The wire spelling of this code, as it appears in serialized responses.
    ///
    /// Exists so callers that must hand the category to another language (the
    /// `PyO3` boundary passes it to the Python worker layer) can name it without
    /// inventing a second spelling. The test below pins every variant against
    /// what serde actually emits, which is the one case where a second
    /// representation earns a test: this is a WIRE FORMAT, and no type can
    /// state that a `#[serde(rename_all)]` attribute and a match arm agree.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::UnsupportedProtocol => "unsupported_protocol",
            Self::InvalidPayload => "invalid_payload",
            Self::MissingAttachment => "missing_attachment",
            Self::AttachmentUnreadable => "attachment_unreadable",
            Self::ModelUnavailable => "model_unavailable",
            Self::RuntimeFailure => "runtime_failure",
            Self::ModelOutputInvalid => "model_output_invalid",
            Self::ProviderQuotaExhausted => "provider_quota_exhausted",
            Self::ModelAccessDenied => "model_access_denied",
            Self::UnsupportedLanguage => "unsupported_language",
            Self::ModelDownloadFailed => "model_download_failed",
            Self::DeviceOutOfMemory => "device_out_of_memory",
        }
    }
}

#[cfg(test)]
mod protocol_error_code_tests {
    use super::ProtocolErrorCodeV2;

    /// Every variant's `as_wire_str` must equal what serde serializes it to.
    /// Exhaustive by construction: adding a variant without extending the list
    /// leaves the new arm unproven, and adding one without extending
    /// `as_wire_str` fails to compile.
    #[test]
    fn wire_spelling_matches_serde() {
        let all = [
            ProtocolErrorCodeV2::UnsupportedProtocol,
            ProtocolErrorCodeV2::InvalidPayload,
            ProtocolErrorCodeV2::MissingAttachment,
            ProtocolErrorCodeV2::AttachmentUnreadable,
            ProtocolErrorCodeV2::ModelUnavailable,
            ProtocolErrorCodeV2::RuntimeFailure,
            ProtocolErrorCodeV2::ModelOutputInvalid,
            ProtocolErrorCodeV2::ProviderQuotaExhausted,
            ProtocolErrorCodeV2::ModelAccessDenied,
            ProtocolErrorCodeV2::UnsupportedLanguage,
            ProtocolErrorCodeV2::ModelDownloadFailed,
            ProtocolErrorCodeV2::DeviceOutOfMemory,
        ];
        for code in all {
            // Compared as `Option`, so a serialization failure shows up as a
            // mismatch rather than needing an `expect` the crate's lints ban.
            assert_eq!(
                serde_json::to_string(&code).ok(),
                Some(format!("\"{}\"", code.as_wire_str())),
                "wire spelling drifted for {code:?}"
            );
        }
    }
}

/// Text-joining mode for forced-alignment payloads.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FaTextModeV2 {
    /// Join words with spaces before model invocation.
    SpaceJoined,
    /// Join words as character stream.
    CharJoined,
    /// Space-join the words, then separate every CHARACTER with a space.
    ///
    /// Gives the decoder one token per character, so its onsets land inside
    /// words rather than only at their starts, which is what makes a real
    /// silence visible as a gap. Selected by `--pauses`.
    ///
    /// This was a second boolean on the request until 2026-08-14, applied by
    /// the Python host AFTER the mode above had already joined the text. Two
    /// fields decided one thing, and the boolean was documented as preserving
    /// pause markers, which it never did.
    CharSpaced,
}

/// Runtime information returned during the V2 handshake.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct WorkerRuntimeInfoV2 {
    /// Python runtime version used by the worker.
    pub python_version: String,
    /// Whether the runtime is free-threaded.
    pub free_threaded: bool,
}

/// Initial V2 handshake request sent by Rust.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct HelloRequestV2 {
    /// Requested protocol version.
    pub protocol_version: WorkerProtocolVersionV2,
    /// Worker role the parent process expects.
    pub worker_kind: WorkerKindV2,
}

/// Initial V2 handshake response sent by Python.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct HelloResponseV2 {
    /// Agreed protocol version.
    pub protocol_version: WorkerProtocolVersionV2,
    /// OS process id of the worker.
    pub worker_pid: WorkerPid,
    /// Runtime metadata needed by the pool.
    pub runtime: WorkerRuntimeInfoV2,
}

/// File-backed prepared audio artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct PreparedAudioRefV2 {
    /// Stable artifact id referenced by request payloads.
    pub id: WorkerArtifactIdV2,
    /// Filesystem path to the prepared artifact.
    pub path: WorkerArtifactPathV2,
    /// PCM encoding for the prepared audio.
    pub encoding: PreparedAudioEncodingV2,
    /// Number of channels in the artifact view.
    pub channels: ChannelCountV2,
    /// Sample rate in Hz.
    pub sample_rate_hz: SampleRateHzV2,
    /// Number of frames in the view.
    pub frame_count: FrameCountV2,
    /// Byte offset inside the artifact file.
    pub byte_offset: ByteOffsetV2,
    /// Byte length inside the artifact file.
    pub byte_len: ByteLengthV2,
}

/// File-backed prepared text artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct PreparedTextRefV2 {
    /// Stable artifact id referenced by request payloads.
    pub id: WorkerArtifactIdV2,
    /// Filesystem path to the prepared artifact.
    pub path: WorkerArtifactPathV2,
    /// Encoding used by the file content.
    pub encoding: PreparedTextEncodingV2,
    /// Byte offset inside the artifact file.
    pub byte_offset: ByteOffsetV2,
    /// Byte length inside the artifact file.
    pub byte_len: ByteLengthV2,
}

/// Small inline JSON attachment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct InlineJsonRefV2 {
    /// Stable artifact id referenced by request payloads.
    pub id: WorkerArtifactIdV2,
    /// Inline JSON payload carried with the envelope.
    pub value: serde_json::Value,
}

/// Prepared artifact reference carried alongside one execute request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ArtifactRefV2 {
    /// Prepared PCM audio view.
    PreparedAudio(PreparedAudioRefV2),
    /// Prepared UTF-8 JSON or text view.
    PreparedText(PreparedTextRefV2),
    /// Small inline JSON attachment.
    InlineJson(InlineJsonRefV2),
}

/// Request-time reference to a prepared audio artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct PreparedAudioInputV2 {
    /// Artifact id of the audio descriptor included in `attachments`.
    pub audio_ref_id: WorkerArtifactIdV2,
}

/// How many speakers a provider is being asked to separate a recording into.
///
/// At least two, and the bound is the type's rather than a comment's. One
/// speaker is not a separation request but a contradiction (submission refuses
/// it by name), and zero names nobody at all, so neither is a count this can
/// hold. The backend-aware request builder and deserialization enforce this
/// bound, so a count of one has no spelling in this protocol: not in a
/// constructor, not on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct SeparatedSpeakersV2(u32);

impl SeparatedSpeakersV2 {
    /// The count, as the number to hand a provider's own parameter.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<NumSpeakers> for SeparatedSpeakersV2 {
    type Error = TooFewSeparatedSpeakers;

    fn try_from(value: NumSpeakers) -> Result<Self, Self::Error> {
        if value.0 < 2 {
            return Err(TooFewSeparatedSpeakers { value: value.0 });
        }
        Ok(Self(value.0))
    }
}

impl TryFrom<u32> for SeparatedSpeakersV2 {
    type Error = TooFewSeparatedSpeakers;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::try_from(NumSpeakers(value))
    }
}

impl std::fmt::Display for SeparatedSpeakersV2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<'de> Deserialize<'de> for SeparatedSpeakersV2 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::try_from(raw).map_err(serde::de::Error::custom)
    }
}

impl schemars::JsonSchema for SeparatedSpeakersV2 {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "SeparatedSpeakersV2".into()
    }

    fn json_schema(_generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "type": "integer",
            "format": "uint32",
            "minimum": 2,
            "description": "How many speakers a provider is asked to separate a recording into: at least two, because one is not a separation request and zero names nobody.",
        })
    }
}

/// A separation request naming fewer than two speakers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "a diarization request must name at least two speakers, and {value} does not: \
     one speaker is not a request to separate speakers, and zero names nobody"
)]
pub struct TooFewSeparatedSpeakers {
    /// The count as the caller supplied it.
    pub value: u32,
}

/// Whether a provider is being asked to separate speakers, and into how many.
///
/// This replaces a bare `num_speakers`, which could not say the one thing the
/// bridge needs to know when a provider returns a monologue with no speaker:
/// whether separation was ASKED FOR. Without that, an absent label had to be
/// given a number, and the number given was zero.
///
/// The count lives inside `Integrated` because it is meaningless without it,
/// and it is at least two because [`SeparatedSpeakersV2`] cannot hold less.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProviderDiarizationV2 {
    /// One track is expected, and the provider must not separate speakers.
    NotRequested,
    /// The provider separates speakers itself, into this many.
    Integrated {
        /// How many speakers the provider is asked to find, at least two.
        speakers: SeparatedSpeakersV2,
    },
}

impl AsrBackendV2 {
    /// Whether this recognizer separates speakers itself when asked to, into
    /// a count it is given. The ONE table of integrated diarization: the
    /// request builder derives what to ask the provider from it, and the
    /// control plane's speaker plan reads it to refuse a count the provider
    /// cannot take (none of these infers the count on this wire). Exhaustive,
    /// so a new backend must say which it is.
    #[must_use]
    pub const fn separates_speakers(self) -> bool {
        match self {
            Self::HkTencent | Self::Revai => true,
            Self::LocalWhisper
            | Self::WhisperHub
            | Self::HkAliyun
            | Self::HkFunaudio
            | Self::HkQwen => false,
        }
    }
}

impl ProviderDiarizationV2 {
    /// Derive separation from the backend's output contract and the expected count.
    /// A count alone cannot promise a capability the selected adapter lacks.
    #[must_use]
    pub fn for_backend(backend: AsrBackendV2, num_speakers: NumSpeakers) -> Self {
        if backend.separates_speakers() {
            SeparatedSpeakersV2::try_from(num_speakers)
                .map_or(Self::NotRequested, |speakers| Self::Integrated { speakers })
        } else {
            Self::NotRequested
        }
    }

    /// Whether the provider was asked to attribute speakers at all.
    #[must_use]
    pub const fn is_requested(self) -> bool {
        matches!(self, Self::Integrated { .. })
    }

    /// The count to hand the provider's own parameter, if separation was asked
    /// for. `None` is "do not separate", never "separate into zero".
    #[must_use]
    pub const fn requested_speakers(self) -> Option<SeparatedSpeakersV2> {
        match self {
            Self::Integrated { speakers } => Some(speakers),
            Self::NotRequested => None,
        }
    }
}

/// Temporary cloud-provider media input retained during migration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct ProviderMediaInputV2 {
    /// Media file path readable by the worker host.
    pub media_path: WorkerArtifactPathV2,
    /// Whether this provider must separate speakers, and into how many.
    pub diarization: ProviderDiarizationV2,
}

/// Previously submitted provider job id.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SubmittedJobInputV2 {
    /// Provider job identifier to poll.
    pub provider_job_id: WorkerArtifactIdV2,
}

/// ASR input variants for V2.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsrInputV2 {
    /// Local prepared audio path.
    PreparedAudio(PreparedAudioInputV2),
    /// Provider-local media path.
    ProviderMedia(ProviderMediaInputV2),
    /// Previously submitted provider job.
    SubmittedJob(SubmittedJobInputV2),
}

/// V2 ASR request payload.
///
/// No `Eq`: `decode_budget_seconds` is derived from a floating-point audio
/// duration, and `f64` cannot support a total-equality contract (NaN != NaN).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct AsrRequestV2 {
    /// Worker-runtime language hint for the transcript.
    ///
    /// This may be a concrete ISO 639-3 code or the `"auto"` worker sentinel
    /// used by local Whisper auto-detect.
    pub lang: WorkerLanguage,
    /// Backend selected by Rust.
    pub backend: AsrBackendV2,
    /// The exact models the worker must load, resolved from BA3's own manifest
    /// before dispatch.
    ///
    /// The identity travels WITH the plan rather than being discovered after a
    /// model has loaded, which is what lets a cache key be built without
    /// loading anything and lets the worker's report be checked against what
    /// was asked for. The composition is closed per engine, so a Qwen request
    /// without its aligner cannot be built at all.
    pub models: super::asr_model::AsrRequestedModelsV2,
    /// Backend-specific input transport.
    pub input: AsrInputV2,
    /// Per-engine configuration extras (e.g. `qwen_model`,
    /// `qwen_device`, `funaudio_model`). Opaque string-keyed map carried
    /// verbatim from the user's `--engine-overrides` JSON through every
    /// dispatch layer down to the worker spawn argv and the Python
    /// engine-load function. Empty when no per-engine knob is set.
    ///
    /// Why this lives on the typed V2 request rather than only on
    /// `EngineOverrides`: a CLI override like
    /// `{"asr":"qwen","qwen_model":"Qwen/Qwen3-ASR-0.6B"}` would otherwise
    /// be silently truncated to `{"asr":"qwen"}` at this typed boundary,
    /// and the worker would default to the 1.7B model regardless of what
    /// the user asked for, the bug fixed 2026-05-27. The `#[serde(default)]`
    /// keeps older daemons that don't emit the field forward-compatible.
    #[serde(
        default,
        deserialize_with = "null_as_empty_string_map",
        skip_serializing_if = "std::collections::BTreeMap::is_empty"
    )]
    pub extras: std::collections::BTreeMap<String, String>,
    /// The request's own wall-clock decode budget, derived once at
    /// request-build time from the audio's duration and
    /// [`DEADLINE_REALTIME_FACTOR`].
    ///
    /// `None` means the audio duration was not knowable to Rust before
    /// dispatch (see the request builder in
    /// `batchalign::worker::asr_request_v2`), never "no budget applies";
    /// the transport ceiling falls back to
    /// [`PROVIDER_MEDIA_ASR_TRANSPORT_CEILING`] in that case. When
    /// present, this is also the value Python's native Qwen3-ASR decode
    /// loop uses in place of re-deriving its own budget from the file it
    /// is given (`_qwen_chunking.DecodeBudget`), so the two ceilings are
    /// computed from one duration instead of drifting apart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_budget_seconds: Option<DecodeBudgetSeconds>,
}

/// Deserialize an optional string map where JSON `null` means "empty".
///
/// The schemars output for a `default + skip_serializing_if` map field is
/// an OPTIONAL field, and the Python models generated from that schema
/// spell "absent" as `None`, which crosses the `PyO3` JSON bridge as
/// explicit `null`. Plain `#[serde(default)]` only covers the MISSING
/// case, so `null` used to fail with "invalid type: null, expected a
/// map"; both spellings must mean "no extras".
fn null_as_empty_string_map<'de, D>(
    deserializer: D,
) -> Result<std::collections::BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<std::collections::BTreeMap<String, String>>::deserialize(deserializer)?;
    Ok(value.unwrap_or_default())
}

/// V2 forced-alignment request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct ForcedAlignmentRequestV2 {
    /// Candidate, metadata-only preparation, or admitted execution packet.
    pub phase: super::FaRequestPhaseV2,
    /// Opt-in file-backed diagnostic capture, supported only by Whisper.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_capture: Option<super::WhisperAttentionCaptureRequestV2>,
    /// Backend selected by Rust.
    pub backend: FaBackendV2,
    /// Reference to the prepared text/JSON payload for the word arrays.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Reference to the prepared audio span.
    pub audio_ref_id: WorkerArtifactIdV2,
    /// Text shaping mode requested by Rust.
    pub text_mode: FaTextModeV2,
}

/// V2 morphosyntax request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct MorphosyntaxRequestV2 {
    /// Primary language routed by Rust.
    pub lang: LanguageCode3,
    /// Reference to the prepared text batch payload.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of utterance items frozen into the prepared batch payload.
    pub item_count: u32,
    /// Whether Stanza/PyCantonese should re-tokenize the input.
    ///
    /// When `true`, CJK word segmentation is applied before POS tagging:
    /// - Cantonese (`yue`): `PyCantonese` `segment()` groups characters into words
    /// - Mandarin (`cmn`/`zho`): Stanza neural tokenizer segments the text
    ///
    /// Defaults to `false` for backward compatibility with workers that do not
    /// yet understand this field.
    #[serde(default)]
    pub retokenize: bool,
}

/// V2 utterance-segmentation request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UtsegRequestV2 {
    /// Primary language routed by Rust.
    pub lang: LanguageCode3,
    /// Reference to the prepared text batch payload.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of utterance items frozen into the prepared batch payload.
    pub item_count: u32,
    /// The segmenter the control plane admitted for this language. The
    /// worker runs exactly this one: it never chooses between them from what
    /// it happens to have loaded.
    pub segmenter: UtsegSegmenterV2,
}

/// The utterance segmenter a request names, decided by the Rust control
/// plane from the language and the operator's fallback policy, and admitted
/// against the worker's Stanza catalog when it runs Stanza.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UtsegSegmenterV2 {
    /// The language's pinned `TalkBank` boundary model, which the worker loaded
    /// at startup from the pin the control plane sent it.
    BoundaryModel,
    /// Stanza constituency parsing, the operator-authorized fallback for a
    /// language with no boundary model.
    StanzaConstituency,
}

impl UtsegSegmenterV2 {
    /// Every segmenter; the wire-spelling test below iterates it.
    pub const ALL: [Self; 2] = [Self::BoundaryModel, Self::StanzaConstituency];

    /// The wire spelling of this segmenter, which the `PyO3` executor hands to
    /// the Python runner. Pinned against serde by the test below.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::BoundaryModel => "boundary_model",
            Self::StanzaConstituency => "stanza_constituency",
        }
    }
}

#[cfg(test)]
mod utseg_segmenter_tests {
    use super::UtsegSegmenterV2;

    /// Every variant's `as_wire_str` must equal what serde serializes it to.
    #[test]
    fn wire_spelling_matches_serde() {
        for segmenter in UtsegSegmenterV2::ALL {
            assert_eq!(
                serde_json::to_string(&segmenter).ok(),
                Some(format!("\"{}\"", segmenter.as_wire_str())),
                "wire spelling drifted for {segmenter:?}"
            );
        }
    }
}

/// Translation backend selected by the Rust control plane.
///
/// Mirrors the Python `TranslationBackend` wire values. A request names its
/// engine for the same reason an ASR or FA request names its backend: the
/// worker pool keys workers by engine, and a request that named none keyed
/// onto a worker with no translate override, which loads the default engine
/// whatever the job asked for.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TranslateBackendV2 {
    /// Public Google Translate through `googletrans`.
    Google,
    /// Local Meta `SeamlessM4T`.
    Seamless,
    /// Local Meta NLLB-200.
    Nllb,
    /// Tencent Cloud TMT.
    Tencent,
    /// Alibaba Cloud Machine Translation.
    Aliyun,
}

/// V2 translation request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct TranslateRequestV2 {
    /// Source language determined by Rust.
    pub source_lang: LanguageCode3,
    /// Target language requested by Rust.
    pub target_lang: LanguageCode3,
    /// The engine the job selected; part of the worker's identity.
    pub engine: TranslateBackendV2,
    /// Reference to the prepared text batch payload.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of utterance items frozen into the prepared batch payload.
    pub item_count: u32,
}

/// The word segmenter a request names, decided by the Rust control plane.
///
/// A closed set: each variant is one segmenter and one lexicon, so a request
/// cannot reach a worker that would segment with something else.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WordSegmenterV2 {
    /// Taiwanese: taibun's dictionary tokeniser, whose lexicon comes from the
    /// Taiwanese-Chinese Online Dictionary and iTaigi (via `ChhoeTaigi`).
    TaibunTaiwanese,
}

impl WordSegmenterV2 {
    /// Every segmenter, the one owner of which exist; the wire-spelling test
    /// below iterates it.
    pub const ALL: [Self; 1] = [Self::TaibunTaiwanese];

    /// The segmenter a transcript in `lang` uses, if any. A language absent
    /// here keeps the recognizer's words unchanged.
    #[must_use]
    pub fn for_language(lang: &LanguageCode3) -> Option<Self> {
        match lang.as_ref() {
            "nan" => Some(Self::TaibunTaiwanese),
            _ => None,
        }
    }

    /// The wire spelling of this segmenter, which the `PyO3` executor hands to
    /// the Python runner. Pinned against serde by the test below, as for
    /// [`ProtocolErrorCodeV2::as_wire_str`].
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::TaibunTaiwanese => "taibun_taiwanese",
        }
    }
}

#[cfg(test)]
mod word_segmenter_tests {
    use super::{LanguageCode3, WordSegmenterV2};

    #[test]
    fn only_taiwanese_is_segmented() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            WordSegmenterV2::for_language(&LanguageCode3::try_new("nan")?),
            Some(WordSegmenterV2::TaibunTaiwanese)
        );
        for other in ["yue", "zho", "cmn", "eng"] {
            assert_eq!(
                WordSegmenterV2::for_language(&LanguageCode3::try_new(other)?),
                None,
                "{other}"
            );
        }
        Ok(())
    }

    /// Every variant's `as_wire_str` must equal what serde serializes it to.
    #[test]
    fn wire_spelling_matches_serde() {
        for segmenter in WordSegmenterV2::ALL {
            assert_eq!(
                serde_json::to_string(&segmenter).ok(),
                Some(format!("\"{}\"", segmenter.as_wire_str())),
                "wire spelling drifted for {segmenter:?}"
            );
        }
    }
}

/// V2 word-segmentation request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct WordSegmentationRequestV2 {
    /// The segmenter the job's language selects.
    pub segmenter: WordSegmenterV2,
    /// Reference to the prepared batch payload: one Han-character run per item.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of runs frozen into the prepared batch payload.
    pub item_count: u32,
}

/// The model that divides transcriber words into Universal Dependencies
/// pieces, decided by the Rust control plane.
///
/// A closed set: each variant is one tokenizer, one tagger and one package,
/// so a request cannot reach a worker that would divide words some other way.
/// Only Japanese is divided today; a language absent here is never sent.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum UdPiecesModelV2 {
    /// Japanese: Stanza `tokenize,pos` with the `combined` package (GSD and
    /// BCCWJ-derived treebanks), the same package Japanese morphosyntax uses.
    StanzaJapaneseCombined,
}

impl UdPiecesModelV2 {
    /// Every model, the one owner of which exist; the wire-spelling test
    /// below iterates it.
    pub const ALL: [Self; 1] = [Self::StanzaJapaneseCombined];

    /// The model a transcript in the ISO 639-3 language `code` is divided
    /// with, if any. Takes the code's spelling so the transcript's language
    /// (Chatter's code) and the wire's (`LanguageCode3`) ask the one table.
    #[must_use]
    pub fn for_language(code: &str) -> Option<Self> {
        match code {
            "jpn" => Some(Self::StanzaJapaneseCombined),
            _ => None,
        }
    }

    /// The wire spelling of this model, which the `PyO3` executor hands to
    /// the Python runner. Pinned against serde by the test below.
    #[must_use]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::StanzaJapaneseCombined => "stanza_japanese_combined",
        }
    }
}

#[cfg(test)]
mod ud_pieces_model_tests {
    use super::{LanguageCode3, UdPiecesModelV2};

    /// Guards: only Japanese selects a dividing model, and each model's wire
    /// spelling is the one serde writes.
    /// Kind: wire
    /// Not a type: `LanguageCode3` is an open ISO code read from the file, so
    /// which codes map to a model is a table lookup, and the Python runner
    /// matches the spelling as a string across the process boundary.
    /// State: none; compares pure enum values and serde strings.
    /// Concurrency: none.
    #[test]
    fn only_japanese_is_divided_and_spellings_match_serde() -> Result<(), Box<dyn std::error::Error>>
    {
        assert_eq!(
            UdPiecesModelV2::for_language(LanguageCode3::try_new("jpn")?.as_ref()),
            Some(UdPiecesModelV2::StanzaJapaneseCombined)
        );
        for other in ["eng", "zho", "yue", "kor"] {
            assert_eq!(UdPiecesModelV2::for_language(other), None);
        }
        for model in UdPiecesModelV2::ALL {
            assert_eq!(
                serde_json::to_string(&model)?,
                format!("\"{}\"", model.as_wire_str())
            );
        }
        Ok(())
    }
}

/// V2 request for the Universal Dependencies pieces of transcriber words.
///
/// Each prepared item is one utterance's ordered transcriber words. The
/// worker runs the model with those words as forced token boundaries, so no
/// returned piece can span two transcriber words, and returns each item's
/// pieces in order. The Rust side regroups them under the words.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct UdPiecesRequestV2 {
    /// The dividing model the transcript's language selects.
    pub model: UdPiecesModelV2,
    /// Reference to the prepared batch payload: one word list per item.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of items frozen into the prepared batch payload.
    pub item_count: u32,
}

/// V2 coreference request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct CorefRequestV2 {
    /// Primary language routed by Rust.
    pub lang: LanguageCode3,
    /// Reference to the prepared text batch payload.
    pub payload_ref_id: WorkerArtifactIdV2,
    /// Number of document items frozen into the prepared batch payload.
    pub item_count: u32,
}

/// How many speakers a diarizer is asked to find.
///
/// Three states, because the callers have three answers: no count (the
/// diarizer estimates), an exact count (an interview of two), or a lower
/// bound (a lab roster that names the child and a clinician but may miss a
/// parent who walked in). Until 2026-12-09 this was `Option<NumSpeakers>`,
/// which could say the first two and not the third, so a roster that was
/// only a minimum had to be sent as an exact count or not at all.
///
/// Both diarizers take all three: pyannoteAI as `numSpeakers` or
/// `minSpeakers` (its API forbids sending both), local pyannote as
/// `num_speakers` or `min_speakers`. The count is a `NonZeroU8`: zero names
/// nobody, and no recording has 256 speakers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeakerCountV2 {
    /// The diarizer estimates the count.
    Estimate,
    /// Exactly this many speakers.
    Exactly {
        /// The count.
        count: std::num::NonZeroU8,
    },
    /// At least this many speakers; the diarizer decides how many more.
    AtLeast {
        /// The lower bound.
        count: std::num::NonZeroU8,
    },
}

/// V2 speaker diarization request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerRequestV2 {
    /// Backend selected by Rust.
    pub backend: SpeakerBackendV2,
    /// Input transport for the speaker runtime.
    pub input: SpeakerInputV2,
    /// How many speakers to find. Required on the wire: the worker ships in
    /// the same wheel as the server, so no older sender omits it, and an
    /// absent field must not be read as "estimate".
    pub speakers: SpeakerCountV2,
}

/// One span of the prepared recording to embed, in PREPARED-AUDIO FRAMES.
///
/// Frames, not milliseconds. The prepared PCM view is the only coordinate
/// system the worker holds, and the conversion from the recording's file
/// milliseconds happens once, on the Rust side, at the single place that owns
/// both the sample rate and the frame count. A request carrying milliseconds
/// would make the worker re-derive a frame index from a rate it was told about
/// separately, which is the same number arriving twice by two routes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerEmbeddingSpanV2 {
    /// Caller-chosen name echoed in the response.
    pub span_id: SpeakerEmbeddingSpanIdV2,
    /// First frame of the span, inclusive.
    pub start_frame: FrameCountV2,
    /// Last frame of the span, exclusive.
    pub end_frame: FrameCountV2,
}

/// V2 speaker-embedding request payload.
///
/// Exactly ONE prepared-audio attachment carries the whole recording, and
/// every span indexes into it. That is not a transport optimisation: two
/// embeddings computed from separately decoded files can differ for reasons
/// that have nothing to do with who was speaking, so enrollment material and
/// the utterances scored against it have to come from the same decode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerEmbeddingRequestV2 {
    /// Backend selected by Rust.
    pub backend: SpeakerEmbeddingBackendV2,
    /// Artifact id of the prepared mono PCM view of the whole recording.
    pub audio_ref_id: WorkerArtifactIdV2,
    /// Spans to embed, in the order the response must echo them.
    pub spans: Vec<SpeakerEmbeddingSpanV2>,
}

/// V2 openSMILE request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct OpenSmileRequestV2 {
    /// Reference to the prepared audio attachment.
    pub audio_ref_id: WorkerArtifactIdV2,
    /// Requested openSMILE feature-set name.
    pub feature_set: String,
    /// Requested openSMILE feature-level name.
    pub feature_level: String,
}

/// V2 AVQI request payload.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct AvqiRequestV2 {
    /// Reference to the prepared continuous-speech audio attachment.
    pub cs_audio_ref_id: WorkerArtifactIdV2,
    /// Reference to the prepared sustained-vowel audio attachment.
    pub sv_audio_ref_id: WorkerArtifactIdV2,
}

/// Prepared-audio speaker input owned by Rust.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
pub struct SpeakerPreparedAudioInputV2 {
    /// Artifact id of the prepared mono PCM audio view.
    pub audio_ref_id: WorkerArtifactIdV2,
}

/// Current input variants for speaker diarization.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpeakerInputV2 {
    /// Prepared mono PCM audio owned by Rust.
    PreparedAudio(SpeakerPreparedAudioInputV2),
}

/// Typed execute payload carried by one V2 request.
///
/// No `Eq`: the `Asr` variant carries a floating-point decode budget (see
/// `AsrRequestV2`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskRequestV2 {
    /// Automatic speech recognition request.
    Asr(AsrRequestV2),
    /// Forced-alignment request.
    ForcedAlignment(ForcedAlignmentRequestV2),
    /// Morphosyntax request.
    Morphosyntax(MorphosyntaxRequestV2),
    /// Utterance-segmentation request.
    Utseg(UtsegRequestV2),
    /// Translation request.
    Translate(TranslateRequestV2),
    /// Coreference request.
    Coref(CorefRequestV2),
    /// Word-segmentation request.
    WordSegmentation(WordSegmentationRequestV2),
    /// Universal Dependencies pieces request.
    UdPieces(UdPiecesRequestV2),
    /// Speaker diarization request.
    Speaker(SpeakerRequestV2),
    /// Speaker-embedding request.
    SpeakerEmbedding(SpeakerEmbeddingRequestV2),
    /// `OpenSMILE` request.
    Opensmile(OpenSmileRequestV2),
    /// AVQI request.
    Avqi(AvqiRequestV2),
}

/// One top-level V2 execution request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct ExecuteRequestV2 {
    /// Correlation id for the request.
    pub request_id: WorkerRequestIdV2,
    /// Task family being executed.
    pub task: InferenceTaskV2,
    /// Typed task payload.
    pub payload: TaskRequestV2,
    /// Prepared artifacts attached to the request.
    pub attachments: Vec<ArtifactRefV2>,
}

impl ExecuteRequestV2 {
    /// How long the worker transport waits for this request's reply, under
    /// the operator's overrides for audio and analysis tasks.
    #[must_use]
    pub fn transport_timeout(&self, overrides: TaskTimeoutOverrides) -> PositiveSeconds {
        self.payload.transport_timeout(overrides)
    }
}

/// The transport ceiling for forced alignment and speaker diarization when the
/// operator set no audio override.
pub const DEFAULT_AUDIO_TASK_TIMEOUT: PositiveSeconds = PositiveSeconds::literal::<1800>();

/// The transport ceiling for `OpenSMILE` and AVQI when the operator set no
/// analysis override.
pub const DEFAULT_ANALYSIS_TASK_TIMEOUT: PositiveSeconds = PositiveSeconds::literal::<120>();

/// The minimum wait for a batched request, however few items it carries.
const BATCHED_ITEMS_TIMEOUT_FLOOR: PositiveSeconds = PositiveSeconds::literal::<120>();

/// Seconds a batched request is allowed per item above the floor.
const BATCHED_ITEMS_SECONDS_PER_ITEM: u64 = 5;

/// How long to wait for a batched request of `items` items: five seconds per
/// item, never less than two minutes. Shared by the V2 text tasks, speaker
/// embedding (per span) and the V1 `batch_infer` transport.
#[must_use]
pub const fn batched_items_timeout(items: u64) -> PositiveSeconds {
    PositiveSeconds::at_least(
        items.saturating_mul(BATCHED_ITEMS_SECONDS_PER_ITEM),
        BATCHED_ITEMS_TIMEOUT_FLOOR,
    )
}

/// The operator's overrides of the worker transport ceilings, each absent
/// unless the operator set it (`server.yaml`'s `audio_task_timeout_s` and
/// `analysis_task_timeout_s`, or `--timeout` for the audio one).
///
/// Absence is `None`, never a zero: the two used to travel as a pair of `u64`
/// parameters in which `0` meant "the built-in default", through the pool,
/// every worker handle and the registry, and each reader of the pair had to
/// know that.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskTimeoutOverrides {
    /// Override for audio-heavy tasks (ASR, forced alignment, speaker).
    pub audio: Option<PositiveSeconds>,
    /// Override for lightweight analysis tasks (`OpenSMILE`, AVQI).
    pub analysis: Option<PositiveSeconds>,
}

impl TaskTimeoutOverrides {
    /// No overrides: every task gets its built-in ceiling.
    pub const NONE: Self = Self {
        audio: None,
        analysis: None,
    };
}

impl TaskRequestV2 {
    /// The task family this payload belongs to, derived from the variant.
    ///
    /// [`ExecuteRequestV2`] carries the discriminant twice: as `task` and again
    /// as the payload variant. This accessor is what lets the agreement between
    /// them be checked in ONE place (the executor control plane) instead of
    /// re-checked by every executor with its own message.
    #[must_use]
    pub const fn task(&self) -> InferenceTaskV2 {
        match self {
            Self::Asr(_) => InferenceTaskV2::Asr,
            Self::ForcedAlignment(_) => InferenceTaskV2::ForcedAlignment,
            Self::Morphosyntax(_) => InferenceTaskV2::Morphosyntax,
            Self::Utseg(_) => InferenceTaskV2::Utseg,
            Self::Translate(_) => InferenceTaskV2::Translate,
            Self::Coref(_) => InferenceTaskV2::Coref,
            Self::WordSegmentation(_) => InferenceTaskV2::WordSegmentation,
            Self::UdPieces(_) => InferenceTaskV2::UdPieces,
            Self::Speaker(_) => InferenceTaskV2::Speaker,
            Self::SpeakerEmbedding(_) => InferenceTaskV2::SpeakerEmbedding,
            Self::Opensmile(_) => InferenceTaskV2::Opensmile,
            Self::Avqi(_) => InferenceTaskV2::Avqi,
        }
    }

    /// How long the worker transport waits for this task's reply, under the
    /// operator's overrides.
    ///
    /// An absent override leaves the task's built-in ceiling
    /// ([`DEFAULT_AUDIO_TASK_TIMEOUT`], [`DEFAULT_ANALYSIS_TASK_TIMEOUT`],
    /// or the budget the request carries).
    #[must_use]
    pub fn transport_timeout(&self, overrides: TaskTimeoutOverrides) -> PositiveSeconds {
        let audio_override = overrides.audio;
        match self {
            Self::Morphosyntax(request) => batched_items_timeout(u64::from(request.item_count)),
            Self::Utseg(request) => batched_items_timeout(u64::from(request.item_count)),
            Self::Translate(request) => batched_items_timeout(u64::from(request.item_count)),
            Self::Coref(request) => batched_items_timeout(u64::from(request.item_count)),
            Self::WordSegmentation(request) => batched_items_timeout(u64::from(request.item_count)),
            Self::UdPieces(request) => batched_items_timeout(u64::from(request.item_count)),
            // The ASR request carries its own decode budget, derived from
            // the audio's actual duration (see `DecodeBudgetSeconds`), so
            // its transport ceiling scales with the file rather than using
            // one flat number for a 30s clip and a 2-hour recording alike.
            // `audio_timeout_s` remains available as an operator override,
            // but it can only RAISE the ceiling above what the request's
            // own budget needs, never lower it below.
            Self::Asr(request) => {
                let derived = match request.decode_budget_seconds {
                    Some(budget) => budget.transport_ceiling(),
                    None => PROVIDER_MEDIA_ASR_TRANSPORT_CEILING,
                };
                match audio_override {
                    Some(seconds) => derived.max(seconds),
                    None => derived,
                }
            }
            // Forced alignment and speaker diarization do not yet carry a
            // request-level duration the way ASR now does. A generous flat
            // ceiling remains here as their transport bound; scoped out of
            // the ASR decode-budget change (2026-09-02).
            Self::ForcedAlignment(_) | Self::Speaker(_) => match audio_override {
                Some(seconds) => seconds,
                None => DEFAULT_AUDIO_TASK_TIMEOUT,
            },
            // Speaker embedding scales with the NUMBER OF SPANS rather than
            // with the recording, because the model runs once per span over a
            // few seconds of audio each and never over the whole file. The
            // shape is the batched-text one, not the whole-recording one, so
            // it reuses that budget rather than inheriting a flat 1800 that
            // says nothing about the work actually asked for.
            Self::SpeakerEmbedding(request) => {
                let per_span = batched_items_timeout(request.spans.len() as u64);
                match audio_override {
                    Some(seconds) => per_span.max(seconds),
                    None => per_span,
                }
            }
            // Lightweight audio analysis: 120s is sufficient.
            Self::Opensmile(_) | Self::Avqi(_) => match overrides.analysis {
                Some(seconds) => seconds,
                None => DEFAULT_ANALYSIS_TASK_TIMEOUT,
            },
        }
    }
}

/// One raw Whisper chunk as a producer emitted it: its words, and whichever
/// bounds the model reported.
///
/// Raw on purpose: a chunk may overlap its neighbour or arrive inverted, and
/// neither producer (the Python worker, the in-process whisper.cpp backend)
/// repairs that. The consumer does, once, through `MonotoneChunkSpans` in
/// `batchalign::worker::chunk_spans`; the only invariant the wire carries is
/// that a bound, when present, is a finite non-negative position in the
/// audio, which its type proves.
///
/// A bound is absent when the model predicted no timestamp for it: the
/// `HuggingFace` pipeline reports `(start, None)` for a chunk cut off
/// mid-word, and `(None, None)` for a whole transcript when timestamps were
/// suppressed. A missing bound is an absence of TIMING, never of words, and
/// the words travel untimed exactly as a Tencent or Aliyun word with a
/// missing offset does. Between 536f29c8 and this change such a chunk was
/// dropped, which emptied every Cantonese Whisper transcript.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct WhisperChunkSpanV2 {
    /// Surface text for the chunk.
    pub text: String,
    /// Start timestamp in seconds, when the model reported one.
    #[serde(default)]
    pub start_s: Option<AudioPositionSeconds>,
    /// End timestamp in seconds, when the model reported one.
    #[serde(default)]
    pub end_s: Option<AudioPositionSeconds>,
}

#[cfg(test)]
// Test code: the panic-family lints are relaxed in source by house policy;
// the workspace [lints] table holds production code to deny. This module was
// missing the header its siblings carry, so it warned on every clippy run.
#[allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{NumSpeakers, ProviderDiarizationV2, SeparatedSpeakersV2};

    #[test]
    fn provider_capability_controls_separation() {
        use super::AsrBackendV2;
        for backend in AsrBackendV2::ALL {
            for count in [0, 1, 2, 3] {
                let actual = ProviderDiarizationV2::for_backend(backend, NumSpeakers(count));
                assert_eq!(
                    actual.is_requested(),
                    count >= 2 && matches!(backend, AsrBackendV2::HkTencent | AsrBackendV2::Revai),
                    "{backend:?} with {count}"
                );
            }
        }
    }

    #[test]
    fn a_count_below_two_is_not_a_separation_request() {
        // The contradiction submission refuses, and half the reason this type
        // exists: a count of one used to reach the provider as a request to
        // separate, which is what produced a single PAR0 track for a recording
        // the caller had asked to have separated.
        for count in [0, 1] {
            assert_eq!(
                ProviderDiarizationV2::for_backend(
                    super::AsrBackendV2::HkTencent,
                    NumSpeakers(count)
                ),
                ProviderDiarizationV2::NotRequested,
            );
        }
    }

    #[test]
    fn two_or_more_expected_speakers_asks_for_exactly_that_many() {
        let diarization =
            ProviderDiarizationV2::for_backend(super::AsrBackendV2::HkTencent, NumSpeakers(3));

        assert!(diarization.is_requested());
        assert_eq!(
            diarization
                .requested_speakers()
                .map(SeparatedSpeakersV2::get),
            Some(3),
        );
    }

    #[test]
    fn a_separation_count_below_two_has_no_constructor_and_no_wire_form() {
        // Both routes, because a type whose constructor refuses what its
        // deserializer accepts is a label rather than a proof. The wire case is
        // the one that matters in production: this value arrives from another
        // process, which no constructor of ours ran in.
        assert!(SeparatedSpeakersV2::try_from(1u32).is_err());
        assert!(SeparatedSpeakersV2::try_from(NumSpeakers(0)).is_err());

        let refused = serde_json::from_str::<ProviderDiarizationV2>(
            r#"{"kind": "integrated", "speakers": 1}"#,
        );
        assert!(refused.is_err(), "a wire count of one must be refused");

        let admitted = serde_json::from_str::<ProviderDiarizationV2>(
            r#"{"kind": "integrated", "speakers": 2}"#,
        )
        .expect("two speakers is a separation request");
        assert_eq!(
            admitted.requested_speakers().map(SeparatedSpeakersV2::get),
            Some(2),
        );
    }

    #[test]
    fn asr_request_extras_accepts_null_missing_and_map() {
        // Python spells "no extras" as explicit null (Optional field in
        // the schema-generated models); Rust must treat null, missing,
        // and {} identically as the empty map.
        // The pinned composition every ASR request now carries. Held as a raw
        // literal and spliced in as text: `format!` does not re-read braces
        // inside an inserted value, so the JSON stays readable instead of being
        // brace-doubled by hand, which is how a fixture like this silently
        // becomes malformed. What this test is about is the three spellings of
        // `extras`, so the models only have to be present and well formed.
        const MODELS: &str = r#""models": {"engine": "whisper", "asr": {"id": "openai/whisper-large-v3", "revision": {"kind": "commit", "commit": "06f233fe06e710322aca913c1bc4249a0d71fce1"}}}"#;
        for extras_json in ["\"extras\": null,", "\"extras\": {},", ""] {
            let json = format!(
                "{{ {extras_json} \"kind\": \"asr\", \"lang\": \"eng\", \"backend\": \"local_whisper\", \"input\": {{\"kind\": \"prepared_audio\", \"audio_ref_id\": \"a-1\"}}, {MODELS} }}"
            );
            let request: super::AsrRequestV2 = serde_json::from_str(&json)
                .unwrap_or_else(|error| panic!("extras form {extras_json:?} rejected: {error}"));
            assert!(request.extras.is_empty());
        }
    }

    use super::*;

    #[test]
    fn morphosyntax_request_v2_retokenize_round_trips() -> Result<(), Box<dyn std::error::Error>> {
        let req = MorphosyntaxRequestV2 {
            lang: LanguageCode3::yue(),
            payload_ref_id: WorkerArtifactIdV2::from("payload-1"),
            item_count: 3,
            retokenize: true,
        };
        let json = serde_json::to_string(&req)?;
        let deserialized: MorphosyntaxRequestV2 = serde_json::from_str(&json)?;
        assert!(deserialized.retokenize);
        assert_eq!(deserialized.lang.as_ref(), "yue");
        Ok(())
    }

    #[test]
    fn morphosyntax_request_v2_retokenize_defaults_false() -> Result<(), Box<dyn std::error::Error>>
    {
        let json = r#"{"lang":"eng","payload_ref_id":"p1","item_count":1}"#;
        let req: MorphosyntaxRequestV2 = serde_json::from_str(json)?;
        assert!(
            !req.retokenize,
            "retokenize must default to false for backward compat"
        );
        Ok(())
    }

    fn asr_request(decode_budget_seconds: Option<DecodeBudgetSeconds>) -> AsrRequestV2 {
        AsrRequestV2 {
            lang: crate::api::WorkerLanguage::from(LanguageCode3::eng()),
            backend: AsrBackendV2::LocalWhisper,
            // This crate cannot reach the server's manifest, so the fixture
            // names the model directly. What it exercises is the decode
            // budget, not the pin.
            models: crate::worker_v2::AsrRequestedModelsV2::Whisper {
                asr: crate::worker_v2::RequestedModelV2 {
                    id: crate::worker_v2::ModelIdV2::from_static("openai/whisper-large-v3"),
                    revision: crate::worker_v2::RequestedRevisionV2::Unpinned,
                },
            },
            input: AsrInputV2::PreparedAudio(PreparedAudioInputV2 {
                audio_ref_id: WorkerArtifactIdV2::from("audio-1"),
            }),
            extras: std::collections::BTreeMap::new(),
            decode_budget_seconds,
        }
    }

    #[test]
    fn asr_ceiling_scales_with_decode_budget_not_a_flat_1800() {
        let short = asr_request(Some(DecodeBudgetSeconds::for_audio(
            FrameCountV2(30 * 16_000),
            SampleRateHzV2(16_000),
        )));
        let long = asr_request(Some(DecodeBudgetSeconds::for_audio(
            FrameCountV2(900 * 16_000),
            SampleRateHzV2(16_000),
        )));
        let short_ceiling = TaskRequestV2::Asr(short).transport_timeout(TaskTimeoutOverrides::NONE);
        let long_ceiling = TaskRequestV2::Asr(long).transport_timeout(TaskTimeoutOverrides::NONE);
        assert!(
            short_ceiling < long_ceiling,
            "a 30s file's ceiling ({short_ceiling}) must be below a 900s file's ({long_ceiling})"
        );
        assert_ne!(
            short_ceiling.get(),
            1800,
            "the flat 1800 ceiling must be gone for a request with a known decode budget"
        );
        assert_ne!(
            long_ceiling.get(),
            1800,
            "the flat 1800 ceiling must be gone for a request with a known decode budget"
        );
    }

    #[test]
    fn asr_ceiling_never_below_the_sent_budget() {
        let request = asr_request(Some(DecodeBudgetSeconds::for_audio(
            FrameCountV2(400 * 16_000),
            SampleRateHzV2(16_000),
        )));
        let sent_budget = request.decode_budget_seconds.expect("budget set above");
        let ceiling = TaskRequestV2::Asr(request).transport_timeout(TaskTimeoutOverrides::NONE);
        assert!(
            (ceiling.get() as f64) >= sent_budget.as_seconds(),
            "transport ceiling ({ceiling}) must never be shorter than the decode budget it sent ({})",
            sent_budget.as_seconds()
        );
    }

    #[test]
    fn asr_ceiling_falls_back_to_named_constant_when_budget_unknown() {
        let request = asr_request(None);
        let ceiling = TaskRequestV2::Asr(request).transport_timeout(TaskTimeoutOverrides::NONE);
        assert_eq!(ceiling, PROVIDER_MEDIA_ASR_TRANSPORT_CEILING);
    }

    /// Overrides naming only an audio ceiling.
    fn audio_override(seconds: u64) -> TaskTimeoutOverrides {
        TaskTimeoutOverrides {
            audio: Some(PositiveSeconds::try_from(seconds).expect("a positive fixture")),
            analysis: None,
        }
    }

    /// An absent override is the built-in ceiling, and a present one is the
    /// ceiling, for the flat-ceiling families.
    #[test]
    fn analysis_override_replaces_the_built_in_ceiling_only_when_set() {
        let avqi = TaskRequestV2::Avqi(AvqiRequestV2 {
            cs_audio_ref_id: WorkerArtifactIdV2::from("cs"),
            sv_audio_ref_id: WorkerArtifactIdV2::from("sv"),
        });
        assert_eq!(
            avqi.transport_timeout(TaskTimeoutOverrides::NONE),
            DEFAULT_ANALYSIS_TASK_TIMEOUT
        );
        let overrides = TaskTimeoutOverrides {
            audio: None,
            analysis: Some(PositiveSeconds::try_from(45).expect("positive")),
        };
        assert_eq!(avqi.transport_timeout(overrides).get(), 45);
    }

    #[test]
    fn asr_operator_override_can_only_raise_the_ceiling() {
        let request = asr_request(Some(DecodeBudgetSeconds::for_audio(
            FrameCountV2(30 * 16_000),
            SampleRateHzV2(16_000),
        )));
        let task = TaskRequestV2::Asr(request);
        let derived = task.transport_timeout(TaskTimeoutOverrides::NONE);

        // A tiny override below the derived ceiling must not lower it.
        let overridden_low = task.transport_timeout(audio_override(1));
        assert_eq!(
            overridden_low, derived,
            "an operator override below the derived ceiling must not shorten it"
        );

        // A large override must raise the ceiling.
        let overridden_high = task.transport_timeout(audio_override(derived.get() + 500));
        assert_eq!(overridden_high.get(), derived.get() + 500);
    }

    #[test]
    fn decode_budget_seconds_round_trips_over_json() {
        let request = asr_request(Some(DecodeBudgetSeconds::for_audio(
            FrameCountV2(60 * 16_000),
            SampleRateHzV2(16_000),
        )));
        let json = serde_json::to_string(&request).expect("serializes");
        let round_tripped: AsrRequestV2 = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(
            round_tripped.decode_budget_seconds,
            request.decode_budget_seconds
        );
    }

    #[test]
    fn decode_budget_seconds_absent_from_wire_when_none() {
        let request = asr_request(None);
        let json = serde_json::to_string(&request).expect("serializes");
        assert!(
            !json.contains("decode_budget_seconds"),
            "an unknown budget must not be serialized as a fabricated value on the wire"
        );
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod pyannote_ai_job_options_tests {
    use super::PyannoteAiModelV2;

    /// Guards: Precision-3 asks pyannoteAI for its model, turn-level confidence and the three frame-level scores, under the provider's key names, and Precision-2 for exactly `{"model": "precision-2"}`, the keys every Precision-2 request has carried, so a Precision-2 run asks the provider for what earlier runs asked.
    /// Kind: wire
    /// Not a type: The key names and values are pyannoteAI's API, and that the Precision-2 keys are unchanged is a fact about the bytes earlier builds sent.
    /// State: none
    /// Concurrency: none
    #[test]
    fn each_model_sends_its_own_provider_keys_and_precision_2_sends_what_it_always_has() {
        let keys = |model: PyannoteAiModelV2| {
            serde_json::to_string(&model.job_options().provider_keys()).expect("serializes")
        };
        assert_eq!(
            keys(PyannoteAiModelV2::Precision3),
            r#"{"model":"precision-3","turnLevelConfidence":true,"speechProbability":true,"crosstalkProbability":true,"speakerProbability":true}"#
        );
        assert_eq!(
            keys(PyannoteAiModelV2::Precision2),
            r#"{"model":"precision-2"}"#
        );
    }
}
