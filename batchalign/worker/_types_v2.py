"""Typed schema models for worker protocol V2.

These models mirror `crates/batchalign-types/src/worker_v2/` (re-exported via
`crates/batchalign/src/types/worker_v2.rs`). The ``*_v2`` namespace is
intentional: Rust and Python still ship the frozen V1 worker surface
(``worker`` / ``_types.py``), while ``worker_v2`` is the live typed execute
contract, checked against the JSON Schema layer (``ipc-schema/worker_v2``).

- define the canonical V2 protocol shape in Python
- validate canonical fixture files shared with Rust
- prevent drift while V1 and V2 coexist

The design goal is to make Python a thin model host. Request and response
models therefore describe model-ready inputs plus prepared-artifact references,
not CLI commands or document-processing workflows.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import (
    BaseModel,
    Field,
    FiniteFloat,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

from batchalign.inference._domain_types import (
    LanguageCode,
    NumSpeakers,
    SpeakerId,
    TranslationBackend,
)
from batchalign.inference._speaker_model_evidence import SpeakerLoadedModelGraph
from batchalign.worker._types import (
    FiniteNonNegativeFloat,
    ReportedEngineName,
    WorkerJSONValue,
)

WorkerRequestIdV2: TypeAlias = Annotated[str, StringConstraints(min_length=1)]
"""Stable identifier for one V2 protocol request/response pair."""

WorkerArtifactIdV2: TypeAlias = Annotated[str, StringConstraints(min_length=1)]
"""Stable identifier for one prepared worker artifact."""

WorkerArtifactPathV2: TypeAlias = Annotated[str, StringConstraints(min_length=1)]
"""Filesystem path to a prepared worker artifact."""

ProtocolVersionV2: TypeAlias = Annotated[int, Field(ge=2)]
"""Worker protocol major version."""


class WorkerKindV2(str, Enum):
    """Worker role selected during the V2 handshake."""

    INFER = "infer"


class InferenceTaskV2(str, Enum):
    """High-level V2 task family."""

    MORPHOSYNTAX = "morphosyntax"
    UTSEG = "utseg"
    TRANSLATE = "translate"
    COREF = "coref"
    ASR = "asr"
    FORCED_ALIGNMENT = "forced_alignment"
    SPEAKER = "speaker"
    SPEAKER_EMBEDDING = "speaker_embedding"
    OPENSMILE = "opensmile"
    AVQI = "avqi"
    WORD_SEGMENTATION = "word_segmentation"
    UD_PIECES = "ud_pieces"


class AsrBackendV2(str, Enum):
    """ASR backend selected by Rust."""

    LOCAL_WHISPER = "local_whisper"
    # HuggingFace Whisper fine-tune selected by model_id. Same worker-side
    # runtime shape as LOCAL_WHISPER, both host a ``WhisperASRHandle``,
    # but a distinct backend variant so the control-plane pool key and the
    # worker's engine dispatch select the fine-tune loader at bootstrap.
    WHISPER_HUB = "whisper_hub"
    HK_TENCENT = "hk_tencent"
    HK_ALIYUN = "hk_aliyun"
    HK_FUNAUDIO = "hk_funaudio"
    # Qwen3-ASR Cantonese provider (local model via qwen-asr package).
    # Mirrors `crates/batchalign-types/src/worker_v2/requests.rs::AsrBackendV2::HkQwen`.
    HK_QWEN = "hk_qwen"
    REVAI = "revai"


class FaBackendV2(str, Enum):
    """Forced-alignment backend selected by Rust."""

    WHISPER = "whisper"
    WAVE2VEC = "wave2vec"
    WAV2VEC_CANTO = "wav2vec_canto"
    # Mirrors `crates/batchalign-types/src/worker_v2/requests.rs::FaBackendV2::Qwen3`.
    QWEN3 = "qwen3"


class SpeakerBackendV2(str, Enum):
    """Speaker backend selected by Rust: the engine and, when hosted, the model.

    Mirrors ``crates/batchalign-types/src/worker_v2/requests.rs::SpeakerBackendV2``.
    """

    PYANNOTE_AI_PRECISION_3 = "pyannote_ai_precision_3"
    PYANNOTE_AI_PRECISION_2 = "pyannote_ai_precision_2"
    PYANNOTE = "pyannote"

    @property
    def runtime(self) -> SpeakerRuntimeV2:
        """The loaded host that serves this backend (Rust: ``runtime``)."""
        match self:
            case (
                SpeakerBackendV2.PYANNOTE_AI_PRECISION_3
                | SpeakerBackendV2.PYANNOTE_AI_PRECISION_2
            ):
                return SpeakerRuntimeV2.PYANNOTE_AI
            case SpeakerBackendV2.PYANNOTE:
                return SpeakerRuntimeV2.PYANNOTE


PyannoteAiProviderKeys: TypeAlias = Mapping[str, object]
"""The hosted runner's job options: keys of pyannoteAI's diarize request body
(``model``, and ``turnLevelConfidence`` when asked), built in Rust by
``PyannoteAiJobOptionsV2::provider_keys`` from the request's backend. The
client merges them into the body unchanged and decides nothing about them,
so what a job asks for is chosen in one place, which also derives the cache
namespace and records the options in the provider-turn dump. Not mirrored
field by field because Python never reads them."""


class SpeakerRuntimeV2(str, Enum):
    """The loaded diarization host a backend runs on: one hosted pyannoteAI
    client serves every hosted model.

    Mirrors ``crates/batchalign-types/src/worker_v2/requests.rs::SpeakerRuntimeV2``.
    """

    PYANNOTE_AI = "pyannote_ai"
    PYANNOTE = "pyannote"


class SpeakerEmbeddingBackendV2(str, Enum):
    """Speaker-embedding backend selected by Rust.

    One variant, and still an enum: a vector's meaning depends on which
    acoustic model produced it, so the wire has to say.
    """

    PYANNOTE = "pyannote"


class WorkerAttachmentKindV2(str, Enum):
    """Small attachment vocabulary advertised in capabilities."""

    PREPARED_AUDIO = "prepared_audio"
    PREPARED_TEXT = "prepared_text"
    INLINE_JSON = "inline_json"
    PROVIDER_MEDIA = "provider_media"
    SUBMITTED_JOB = "submitted_job"


class PreparedAudioEncodingV2(str, Enum):
    """PCM encoding used for prepared audio artifacts."""

    PCM_F32LE = "pcm_f32le"


class PreparedTextEncodingV2(str, Enum):
    """Encoding used for prepared text artifacts."""

    UTF8_JSON = "utf8_json"


class ProtocolErrorCodeV2(str, Enum):
    """Error category for protocol-level failures."""

    UNSUPPORTED_PROTOCOL = "unsupported_protocol"
    INVALID_PAYLOAD = "invalid_payload"
    MISSING_ATTACHMENT = "missing_attachment"
    ATTACHMENT_UNREADABLE = "attachment_unreadable"
    MODEL_UNAVAILABLE = "model_unavailable"
    RUNTIME_FAILURE = "runtime_failure"
    MODEL_OUTPUT_INVALID = "model_output_invalid"
    # Raised from a structured provider quota refusal, never message matching.
    PROVIDER_QUOTA_EXHAUSTED = "provider_quota_exhausted"
    # A pinned Hugging Face Hub artifact refused this machine's request: a
    # gated repository requiring accepted terms, a missing/invalid token, or
    # no cached copy while offline. Distinct from RUNTIME_FAILURE so the
    # server can categorize it as a configuration/credential condition on the
    # operator's machine rather than a batchalign defect. Set by the Rust
    # worker boundary when a Python runner call raises
    # `batchalign.inference._model_access_errors.ModelAccessDeniedError`.
    MODEL_ACCESS_DENIED = "model_access_denied"
    # The worker has no pipeline for the requested language. Set by the Rust
    # worker boundary when a runner call raises
    # `batchalign.worker._language_errors.UnsupportedLanguageError`; the same
    # request fails identically until the worker's catalog changes.
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    # A download the task needed failed in transit; retried. Set by the Rust
    # worker boundary when `batchalign.inference._transient_failures` says so.
    MODEL_DOWNLOAD_FAILED = "model_download_failed"
    # The accelerator ran out of memory (`torch.OutOfMemoryError`); retried
    # after a backoff. Set by the Rust worker boundary from the same module.
    DEVICE_OUT_OF_MEMORY = "device_out_of_memory"


class FaTextModeV2(str, Enum):
    """Text-joining mode for forced-alignment payloads."""

    SPACE_JOINED = "space_joined"
    CHAR_JOINED = "char_joined"
    #: Space-joined, then every character separated by a space. Selected by
    #: `--pauses`; Rust applies it, so the host receives shaped text.
    CHAR_SPACED = "char_spaced"


class WorkerRuntimeInfoV2(BaseModel):
    """Runtime information returned during the V2 handshake."""

    python_version: str
    free_threaded: bool


class HelloRequestV2(BaseModel):
    """Initial handshake request sent by Rust."""

    protocol_version: ProtocolVersionV2
    worker_kind: WorkerKindV2


class HelloResponseV2(BaseModel):
    """Initial handshake response sent by Python."""

    protocol_version: ProtocolVersionV2
    worker_pid: int
    runtime: WorkerRuntimeInfoV2


class PreparedAudioRefV2(BaseModel):
    """File-backed prepared audio artifact."""

    kind: Literal["prepared_audio"] = "prepared_audio"
    id: WorkerArtifactIdV2
    path: WorkerArtifactPathV2
    encoding: PreparedAudioEncodingV2
    channels: int = Field(ge=1)
    sample_rate_hz: int = Field(ge=1)
    frame_count: int = Field(ge=0)
    byte_offset: int = Field(ge=0)
    byte_len: int = Field(ge=0)


class PreparedTextRefV2(BaseModel):
    """File-backed prepared text artifact."""

    kind: Literal["prepared_text"] = "prepared_text"
    id: WorkerArtifactIdV2
    path: WorkerArtifactPathV2
    encoding: PreparedTextEncodingV2
    byte_offset: int = Field(ge=0)
    byte_len: int = Field(ge=0)


class InlineJsonRefV2(BaseModel):
    """Small inline JSON attachment."""

    kind: Literal["inline_json"] = "inline_json"
    id: WorkerArtifactIdV2
    value: WorkerJSONValue


ArtifactRefV2: TypeAlias = Annotated[
    PreparedAudioRefV2 | PreparedTextRefV2 | InlineJsonRefV2,
    Field(discriminator="kind"),
]
"""Prepared artifact descriptor carried alongside an execute request."""


class PreparedAudioInputV2(BaseModel):
    """Reference to a prepared audio attachment (internally tagged)."""

    kind: Literal["prepared_audio"] = "prepared_audio"
    audio_ref_id: WorkerArtifactIdV2


class NotRequestedDiarizationV2(BaseModel):
    """One track expected; the provider must not separate speakers."""

    kind: Literal["not_requested"] = "not_requested"


class IntegratedDiarizationV2(BaseModel):
    """The provider separates speakers itself, into this many."""

    kind: Literal["integrated"] = "integrated"
    speakers: NumSpeakers


ProviderDiarizationV2: TypeAlias = Annotated[
    NotRequestedDiarizationV2 | IntegratedDiarizationV2,
    Field(discriminator="kind"),
]
"""Whether a provider is asked to separate speakers, and into how many.

Replaces a bare ``num_speakers``, which could not say the one thing the bridge
needs when a provider returns a monologue with no speaker: whether separation
was ASKED FOR. Without that, an absent label had to be given a number, and the
number given was zero.
"""


class ProviderMediaInputV2(BaseModel):
    """Temporary cloud-provider media input (internally tagged)."""

    kind: Literal["provider_media"] = "provider_media"
    media_path: WorkerArtifactPathV2
    diarization: ProviderDiarizationV2


class SubmittedJobInputV2(BaseModel):
    """Previously submitted provider job id (internally tagged)."""

    kind: Literal["submitted_job"] = "submitted_job"
    provider_job_id: WorkerArtifactIdV2


# Backward-compatible aliases for ASR input wrappers.
PreparedAudioAsrInputV2 = PreparedAudioInputV2
ProviderMediaAsrInputV2 = ProviderMediaInputV2
SubmittedJobAsrInputV2 = SubmittedJobInputV2

AsrInputV2: TypeAlias = Annotated[
    PreparedAudioInputV2 | ProviderMediaInputV2 | SubmittedJobInputV2,
    Field(discriminator="kind"),
]
"""Backend-specific ASR input transport (internally tagged on ``kind``)."""


class AsrRequestV2(BaseModel):
    """V2 ASR request payload (internally tagged as ``"asr"``)."""

    kind: Literal["asr"] = "asr"
    lang: LanguageCode
    backend: AsrBackendV2
    input: AsrInputV2
    # The models this request pins, chosen by the Rust control plane. The
    # worker loads exactly these and reports back what it observed; the bridge
    # refuses a disagreement. Annotated as a forward reference because the
    # identity mirror is defined further down this module, next to the loaded
    # half it pairs with.
    models: AsrRequestedModelsV2
    # Per-engine configuration extras (qwen_model, funaudio_model, ...),
    # carried verbatim from --engine-overrides. Rust omits the field from
    # the wire when empty (serde skip_serializing_if), so None here means
    # "absent", matching the schema-generated model. Python engines
    # currently read these knobs from the worker spawn argv; the field
    # exists for wire conformance, not dispatch.
    extras: dict[str, str] | None = None
    # The request's own wall-clock decode budget in seconds, derived by
    # Rust from the audio's duration (see `DecodeBudgetSeconds` in
    # `crates/batchalign-types/src/worker_v2/requests.rs`). ``None`` means
    # Rust could not derive one (a provider-media request whose duration
    # could not be probed); the receiving engine then derives its own from
    # the file it is given, exactly the pre-existing fallback.
    decode_budget_seconds: float | None = None


class WhisperAttentionCaptureRequestV2(BaseModel):
    """Exclusive-create diagnostic destination and the semantic request key."""

    destination: WorkerArtifactPathV2
    semantic_key: str = Field(pattern=r"^[0-9a-f]{64}$")


class WhisperAttentionCaptureReceiptV2(BaseModel):
    """Small receipt; attention arrays stay in a SQLite data-plane artifact."""

    capture: WhisperAttentionCaptureRequestV2
    request_id: WorkerRequestIdV2
    blake3: str = Field(pattern=r"^[0-9a-f]{64}$")


class FaMmsCpuBasisV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["mms_cpu"] = "mms_cpu"
    torch_version: str
    torchaudio_revision: str


class FaWhisperBasisV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["whisper"] = "whisper"
    torch_version: str
    transformers_version: str


class FaQwenBasisV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["qwen"] = "qwen"
    torch_version: str
    transformers_version: str
    allocation_graph: str


FaAllocationBasisV2 = Annotated[
    FaMmsCpuBasisV2 | FaWhisperBasisV2 | FaQwenBasisV2, Field(discriminator="kind")
]


class FaNoModelMemoryV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["no_model"] = "no_model"


class FaProjectedMemoryV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["projected"] = "projected"
    workspace: int = Field(gt=0)
    model: int = Field(gt=0)
    basis: FaAllocationBasisV2


FaRequestMemoryV2 = Annotated[
    FaNoModelMemoryV2 | FaProjectedMemoryV2, Field(discriminator="kind")
]


class FaPreparationBindingV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    execution_request_id: WorkerRequestIdV2
    backend: FaBackendV2
    engine: ReportedEngineName
    payload_ref_id: WorkerArtifactIdV2
    audio_ref_id: WorkerArtifactIdV2
    samples: int = Field(gt=0)
    sample_rate_hz: int = Field(gt=0)
    text_mode: FaTextModeV2
    attention_capture: WhisperAttentionCaptureRequestV2 | None


class FaPreparationPlanV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    binding: FaPreparationBindingV2
    memory: FaRequestMemoryV2


class FaConstraintUnitV2(str, Enum):
    AUDIO_SAMPLES = "audio_samples"
    ENCODED_FRAMES = "encoded_frames"
    TEXT_LABELS = "text_labels"


class FaModelConstraintV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["model_constraint"] = "model_constraint"
    unit: FaConstraintUnitV2
    provided: int = Field(ge=0)
    maximum: int = Field(ge=0)
    engine: ReportedEngineName


class FaProjectionUnavailableV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["projection_unavailable"] = "projection_unavailable"
    message: str


class FaInsufficientInputV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["insufficient_input"] = "insufficient_input"
    unit: FaConstraintUnitV2
    provided: int = Field(ge=0)
    minimum: int = Field(gt=0)
    engine: ReportedEngineName


FaPreparationRefusalV2 = Annotated[
    FaModelConstraintV2 | FaInsufficientInputV2 | FaProjectionUnavailableV2,
    Field(discriminator="kind"),
]


class FaPreparedV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["prepared"] = "prepared"
    plan: FaPreparationPlanV2


class FaRefusedV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["refused"] = "refused"
    cause: FaPreparationRefusalV2


FaPreparationOutcomeV2 = Annotated[
    FaPreparedV2 | FaRefusedV2, Field(discriminator="kind")
]


class FaPreparationResultPayloadV2(BaseModel):
    kind: Literal["fa_preparation"] = "fa_preparation"
    outcome: FaPreparationOutcomeV2


class FaCandidateV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["candidate"] = "candidate"


class FaPrepareV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["prepare"] = "prepare"
    execution_request_id: WorkerRequestIdV2


class FaExecuteV2(BaseModel):
    model_config = {"extra": "forbid", "frozen": True}
    kind: Literal["execute"] = "execute"
    plan: FaPreparationPlanV2


FaRequestPhaseV2 = Annotated[
    FaCandidateV2 | FaPrepareV2 | FaExecuteV2, Field(discriminator="kind")
]


class ForcedAlignmentRequestV2(BaseModel):
    """V2 forced-alignment request payload (internally tagged as ``"forced_alignment"``)."""

    kind: Literal["forced_alignment"] = "forced_alignment"
    phase: FaRequestPhaseV2
    backend: FaBackendV2
    payload_ref_id: WorkerArtifactIdV2
    audio_ref_id: WorkerArtifactIdV2
    text_mode: FaTextModeV2
    attention_capture: WhisperAttentionCaptureRequestV2 | None = None


class MorphosyntaxRequestV2(BaseModel):
    """V2 morphosyntax request payload (internally tagged as ``"morphosyntax"``)."""

    kind: Literal["morphosyntax"] = "morphosyntax"
    lang: LanguageCode
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)
    retokenize: bool = False


class UtsegSegmenterV2(str, Enum):
    """Utterance segmenter named by Rust: the worker runs exactly this one.

    Mirrors `crates/batchalign-types/src/worker_v2/requests.rs::UtsegSegmenterV2`.
    """

    BOUNDARY_MODEL = "boundary_model"
    STANZA_CONSTITUENCY = "stanza_constituency"


class UtsegRequestV2(BaseModel):
    """V2 utterance-segmentation request payload (internally tagged as ``"utseg"``)."""

    kind: Literal["utseg"] = "utseg"
    lang: LanguageCode
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)
    # The segmenter the control plane admitted for the language (the
    # language's boundary model, or the operator-authorized Stanza
    # constituency fallback). Required: the worker never chooses one.
    segmenter: UtsegSegmenterV2


class TranslateRequestV2(BaseModel):
    """V2 translation request payload (internally tagged as ``"translate"``)."""

    kind: Literal["translate"] = "translate"
    source_lang: LanguageCode
    target_lang: LanguageCode
    # The job's engine; keys the worker that serves the request. Mirrors
    # `crates/batchalign-types/src/worker_v2/requests.rs::TranslateBackendV2`.
    engine: TranslationBackend
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)


class WordSegmenterV2(str, Enum):
    """Word segmenter named by Rust.

    Mirrors `crates/batchalign-types/src/worker_v2/requests.rs::WordSegmenterV2`.
    """

    TAIBUN_TAIWANESE = "taibun_taiwanese"


class WordSegmentationRequestV2(BaseModel):
    """V2 word-segmentation request (internally tagged as ``"word_segmentation"``)."""

    kind: Literal["word_segmentation"] = "word_segmentation"
    segmenter: WordSegmenterV2
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)


class UdPiecesModelV2(str, Enum):
    """Model that divides transcriber words into UD pieces, named by Rust.

    Mirrors `crates/batchalign-types/src/worker_v2/requests.rs::UdPiecesModelV2`.
    """

    STANZA_JAPANESE_COMBINED = "stanza_japanese_combined"


class UdPiecesRequestV2(BaseModel):
    """V2 UD-pieces request (internally tagged as ``"ud_pieces"``)."""

    kind: Literal["ud_pieces"] = "ud_pieces"
    model: UdPiecesModelV2
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)


class CorefRequestV2(BaseModel):
    """V2 coreference request payload (internally tagged as ``"coref"``)."""

    kind: Literal["coref"] = "coref"
    lang: LanguageCode
    payload_ref_id: WorkerArtifactIdV2
    item_count: int = Field(ge=0)


class EstimateSpeakersV2(BaseModel):
    """The diarizer estimates how many speakers there are."""

    kind: Literal["estimate"] = "estimate"


class ExactlySpeakersV2(BaseModel):
    """Exactly this many speakers."""

    kind: Literal["exactly"] = "exactly"
    count: int = Field(ge=1, le=255)


class AtLeastSpeakersV2(BaseModel):
    """At least this many speakers; the diarizer decides how many more."""

    kind: Literal["at_least"] = "at_least"
    count: int = Field(ge=1, le=255)


SpeakerCountV2: TypeAlias = Annotated[
    EstimateSpeakersV2 | ExactlySpeakersV2 | AtLeastSpeakersV2,
    Field(discriminator="kind"),
]
"""How many speakers a diarizer is asked to find (mirrors Rust's
``SpeakerCountV2``). Replaced ``expected_speakers: int | None`` on
2026-12-09, which could say "exactly" and "estimate" but not "at least", so a
lab roster that was only a lower bound had no way to reach the diarizer."""

SPEAKER_COUNT_V2: TypeAdapter[SpeakerCountV2] = TypeAdapter(SpeakerCountV2)
"""Parses the count the Rust executor serializes, once, at the pyo3 call."""


class SpeakerRequestV2(BaseModel):
    """V2 speaker diarization request payload (internally tagged as ``"speaker"``)."""

    kind: Literal["speaker"] = "speaker"
    backend: SpeakerBackendV2
    input: SpeakerInputV2
    # Required: the worker ships with the server, so no sender omits it, and
    # an absent count must not be read as "estimate".
    speakers: SpeakerCountV2


class SpeakerEmbeddingSpanV2(BaseModel):
    """One span to embed, in frames of the prepared recording."""

    span_id: str
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_range(self) -> SpeakerEmbeddingSpanV2:
        if self.end_frame < self.start_frame:
            raise ValueError("Speaker embedding span end_frame must be >= start_frame")
        return self


class SpeakerEmbeddingRequestV2(BaseModel):
    """V2 speaker-embedding request payload (tagged ``"speaker_embedding"``)."""

    kind: Literal["speaker_embedding"] = "speaker_embedding"
    backend: SpeakerEmbeddingBackendV2
    audio_ref_id: WorkerArtifactIdV2
    spans: list[SpeakerEmbeddingSpanV2]


class OpenSmileRequestV2(BaseModel):
    """V2 openSMILE request payload (internally tagged as ``"opensmile"``)."""

    kind: Literal["opensmile"] = "opensmile"
    audio_ref_id: WorkerArtifactIdV2
    feature_set: str = "eGeMAPSv02"
    feature_level: str = "functionals"


class AvqiRequestV2(BaseModel):
    """V2 AVQI request payload (internally tagged as ``"avqi"``)."""

    kind: Literal["avqi"] = "avqi"
    cs_audio_ref_id: WorkerArtifactIdV2
    sv_audio_ref_id: WorkerArtifactIdV2


class SpeakerPreparedAudioInputV2(BaseModel):
    """Prepared-audio speaker input owned by Rust (internally tagged)."""

    kind: Literal["prepared_audio"] = "prepared_audio"
    audio_ref_id: WorkerArtifactIdV2


# Backward-compatible alias.
SpeakerPreparedAudioRefInputV2 = SpeakerPreparedAudioInputV2

SpeakerInputV2: TypeAlias = Annotated[
    SpeakerPreparedAudioInputV2,
    Field(discriminator="kind"),
]
"""Speaker input transport (internally tagged on ``kind``)."""


TaskRequestV2: TypeAlias = Annotated[
    AsrRequestV2
    | ForcedAlignmentRequestV2
    | MorphosyntaxRequestV2
    | UtsegRequestV2
    | TranslateRequestV2
    | CorefRequestV2
    | WordSegmentationRequestV2
    | UdPiecesRequestV2
    | SpeakerRequestV2
    | SpeakerEmbeddingRequestV2
    | OpenSmileRequestV2
    | AvqiRequestV2,
    Field(discriminator="kind"),
]
"""Typed execute request payload (internally tagged on ``kind``)."""


class ExecuteRequestV2(BaseModel):
    """One top-level V2 execution request."""

    request_id: WorkerRequestIdV2
    task: InferenceTaskV2
    payload: TaskRequestV2
    attachments: list[ArtifactRefV2]


# ---------------------------------------------------------------------------
# Pinned ASR model identity
#
# The Python mirror of `crates/batchalign-types/src/worker_v2/asr_model.rs`.
# Rust resolves which models a worker must load and sends them with the spawn;
# the worker loads exactly those revisions and reports back what it loaded, and
# the bridge refuses a disagreement. Two hand-written parsers only agree while
# something pins the bytes: the Rust side pins them in
# `model_manifest::tests::the_pinned_composition_serializes_in_the_shape_python_parses`.
# ---------------------------------------------------------------------------

HubCommitV2: TypeAlias = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
"""An exact hub commit: 40 lowercase hexadecimal characters."""

ContentDigestV2: TypeAlias = Annotated[
    str, StringConstraints(pattern=r"^[0-9a-f]{64}$")
]
"""A SHA-256 content digest: 64 lowercase hexadecimal characters."""


class RequestedCommitV2(BaseModel):
    """Load exactly this hub commit."""

    kind: Literal["commit"] = "commit"
    commit: HubCommitV2


class RequestedTagV2(BaseModel):
    """Load exactly this published tag. Never recorded as a commit."""

    kind: Literal["tag"] = "tag"
    tag: str


class RequestedContentDigestV2(BaseModel):
    """Load the file with exactly these contents."""

    kind: Literal["content_digest"] = "content_digest"
    digest: ContentDigestV2


class RequestedProviderParameterV2(BaseModel):
    """Select the provider's model with this parameter."""

    kind: Literal["provider_parameter"] = "provider_parameter"
    parameter: str


class RequestedUnpinnedV2(BaseModel):
    """The plan could not pin this model.

    The worker loads the hub default and MUST report the commit it observed;
    it may never substitute a name for a revision.
    """

    kind: Literal["unpinned"] = "unpinned"


RequestedRevisionV2: TypeAlias = Annotated[
    RequestedCommitV2
    | RequestedTagV2
    | RequestedContentDigestV2
    | RequestedProviderParameterV2
    | RequestedUnpinnedV2,
    Field(discriminator="kind"),
]
"""What the plan asked a worker to load."""


class ObservedCommitV2(BaseModel):
    """The runtime reported the hub commit it loaded."""

    kind: Literal["commit"] = "commit"
    commit: HubCommitV2


class ObservedContentDigestV2(BaseModel):
    """The runtime loaded a file with these contents."""

    kind: Literal["content_digest"] = "content_digest"
    digest: ContentDigestV2


class ObservedNotExposedV2(BaseModel):
    """The runtime exposes no revision at all.

    True of every ModelScope loader and every cloud provider. Provider-side
    drift is invisible, and this variant says so rather than inventing a value.
    """

    kind: Literal["not_exposed"] = "not_exposed"


ObservedRevisionV2: TypeAlias = Annotated[
    ObservedCommitV2 | ObservedContentDigestV2 | ObservedNotExposedV2,
    Field(discriminator="kind"),
]
"""What the runtime actually loaded, as the worker observed it."""


class RequestedModelV2(BaseModel):
    """One model the plan pinned, before anything loaded it."""

    id: str
    revision: RequestedRevisionV2


class LoadedModelV2(BaseModel):
    """One model a worker loaded: what was asked for, and what was seen."""

    id: str
    requested: RequestedRevisionV2
    observed: ObservedRevisionV2


class WhisperModelsV2(BaseModel):
    """Hugging Face Whisper, stock or fine-tune."""

    engine: Literal["whisper"] = "whisper"
    asr: RequestedModelV2


class ChunkerDefaultWindowV2(BaseModel):
    """The chunker's own default window (the forced aligner's input ceiling)."""

    model_config = {"extra": "forbid", "frozen": True}

    kind: Literal["chunker_default"] = "chunker_default"


class BoundedSecondsWindowV2(BaseModel):
    """At most this many seconds per decoding window."""

    model_config = {"extra": "forbid", "frozen": True}

    kind: Literal["bounded_seconds"] = "bounded_seconds"
    seconds: int = Field(gt=0)


DecodeWindowV2: TypeAlias = Annotated[
    ChunkerDefaultWindowV2 | BoundedSecondsWindowV2,
    Field(discriminator="kind"),
]
"""The decoding window a Qwen recognizer splits a recording into."""


class RecognitionPunctuationV2(str, Enum):
    """What becomes of the punctuation in a recognizer's text."""

    RESTORE = "restore"
    DISCARD = "discard"


class QwenRecognitionV2(BaseModel):
    """How a Qwen recognizer runs, decided by the control plane per language.

    Sent to every Qwen worker at spawn under ``QWEN_RECOGNITION_KEY``. The
    worker reads it rather than deciding again from the language code. Strict:
    a field only Rust knows is refused, not silently ignored.
    """

    model_config = {"extra": "forbid", "frozen": True}

    window: DecodeWindowV2
    punctuation: RecognitionPunctuationV2


class DetectWhisperLanguageV2(BaseModel):
    """Whisper detects the language itself."""

    model_config = {"extra": "forbid", "frozen": True}

    kind: Literal["detect"] = "detect"


class ForceWhisperLanguageV2(BaseModel):
    """Whisper decodes in this language, named by its own token, and transcribes.

    The token is one of stock Whisper's (``el``, ``yue``, ``jw``), chosen by
    the control plane; the loader refuses one the loaded checkpoint lacks.
    """

    model_config = {"extra": "forbid", "frozen": True}

    kind: Literal["force"] = "force"
    token: str


WhisperDecodeLanguageV2: TypeAlias = Annotated[
    DetectWhisperLanguageV2 | ForceWhisperLanguageV2,
    Field(discriminator="kind"),
]
"""How a stock Whisper worker is told its language, decided by the control plane.

Sent to every stock Whisper worker at spawn under
``WHISPER_DECODE_LANGUAGE_KEY``; the worker never maps a language code itself.
"""


class QwenModelsV2(BaseModel):
    """Qwen3-ASR and the forced aligner it needs for word timings."""

    engine: Literal["qwen"] = "qwen"
    asr: RequestedModelV2
    aligner: RequestedModelV2


class ParaformerModelsV2(BaseModel):
    """FunASR Paraformer, with its voice-activity and punctuation models."""

    engine: Literal["paraformer"] = "paraformer"
    asr: RequestedModelV2
    vad: RequestedModelV2
    punc: RequestedModelV2


class SenseVoiceModelsV2(BaseModel):
    """FunASR SenseVoice, with its voice-activity model."""

    engine: Literal["sense_voice"] = "sense_voice"
    asr: RequestedModelV2
    vad: RequestedModelV2


# No requested composition for in-process whisper.cpp. It is not a worker
# backend, so no request can select it and nothing ever built one; it appears
# on the LOADED side alone, as ``NativeWhisperModelIdentityV2``, which the
# in-process path reports for the ggml file it read.


class TencentModelsV2(BaseModel):
    """Tencent cloud ASR."""

    engine: Literal["tencent"] = "tencent"
    engine_model_type: RequestedModelV2


class AliyunModelsV2(BaseModel):
    """Aliyun cloud ASR."""

    engine: Literal["aliyun"] = "aliyun"
    service: RequestedModelV2


class RevModelsV2(BaseModel):
    """Rev.AI cloud ASR."""

    engine: Literal["rev"] = "rev"
    provider: RequestedModelV2


AsrRequestedModelsV2: TypeAlias = Annotated[
    WhisperModelsV2
    | QwenModelsV2
    | ParaformerModelsV2
    | SenseVoiceModelsV2
    | TencentModelsV2
    | AliyunModelsV2
    | RevModelsV2,
    Field(discriminator="engine"),
]
"""Every model of one engine's composition, as the plan requested them."""


class WhisperModelIdentityV2(BaseModel):
    """What a Whisper worker loaded."""

    engine: Literal["whisper"] = "whisper"
    asr: LoadedModelV2


class QwenModelIdentityV2(BaseModel):
    """What a Qwen3-ASR worker loaded, aligner included."""

    engine: Literal["qwen"] = "qwen"
    asr: LoadedModelV2
    aligner: LoadedModelV2


class ParaformerModelIdentityV2(BaseModel):
    """What a Paraformer worker loaded."""

    engine: Literal["paraformer"] = "paraformer"
    asr: LoadedModelV2
    vad: LoadedModelV2
    punc: LoadedModelV2


class SenseVoiceModelIdentityV2(BaseModel):
    """What a SenseVoice worker loaded."""

    engine: Literal["sense_voice"] = "sense_voice"
    asr: LoadedModelV2
    vad: LoadedModelV2


class NativeWhisperModelIdentityV2(BaseModel):
    """What the in-process whisper.cpp path loaded."""

    engine: Literal["native_whisper"] = "native_whisper"
    ggml: LoadedModelV2


class TencentModelIdentityV2(BaseModel):
    """The Tencent engine-model type the request named."""

    engine: Literal["tencent"] = "tencent"
    engine_model_type: LoadedModelV2


class AliyunModelIdentityV2(BaseModel):
    """The Aliyun service identity."""

    engine: Literal["aliyun"] = "aliyun"
    service: LoadedModelV2


class RevModelIdentityV2(BaseModel):
    """The Rev.AI provider constant."""

    engine: Literal["rev"] = "rev"
    provider: LoadedModelV2


AsrModelIdentityV2: TypeAlias = Annotated[
    WhisperModelIdentityV2
    | QwenModelIdentityV2
    | ParaformerModelIdentityV2
    | SenseVoiceModelIdentityV2
    | NativeWhisperModelIdentityV2
    | TencentModelIdentityV2
    | AliyunModelIdentityV2
    | RevModelIdentityV2,
    Field(discriminator="engine"),
]
"""Every model a worker loaded for one ASR response."""


# `AsrRequestV2`, and `ExecuteRequestV2` which embeds it, are defined ABOVE this
# mirror, so their annotation of `AsrRequestedModelsV2` was still an unresolved
# forward reference when those classes were built. Pydantic would rebuild them
# lazily on first validation, which happens to work, but until something
# triggers it `__pydantic_complete__` stays False: schema generation on an
# incomplete model then fails for a reason that has nothing to do with the
# caller who asked. Resolving them HERE, at the first point where the name
# exists, makes completeness a property of importing this module rather than of
# whatever the program happens to do first.
AsrRequestV2.model_rebuild()
ExecuteRequestV2.model_rebuild()


class WhisperChunkSpanV2(BaseModel):
    """One raw Whisper chunk span as the producer emitted it.

    Raw on purpose: chunks may overlap at a seam or arrive inverted, and the
    Rust consumer settles every producer's spans in one place
    (`batchalign::worker::chunk_spans::MonotoneChunkSpans`). The only
    invariant the wire carries is that a bound, when present, is a finite
    non-negative duration. A bound is ``None`` when the model predicted no
    timestamp for it; the words still travel, untimed.
    """

    text: str
    start_s: FiniteNonNegativeFloat | None = None
    end_s: FiniteNonNegativeFloat | None = None


class WhisperWordOnsetV2(BaseModel):
    """The entry into a word's first piece, on this decode window's clock."""

    model_config = {"extra": "forbid", "frozen": True}

    first_token: Annotated[int, Field(ge=0, le=2**32 - 1)]
    last_token: Annotated[int, Field(ge=0, le=2**32 - 1)]
    at_s: FiniteNonNegativeFloat

    @model_validator(mode="after")
    def admit_token_range(self) -> WhisperWordOnsetV2:
        if self.last_token < self.first_token:
            raise ValueError("Whisper word token range is inverted")
        return self


class WhisperWindowV2(BaseModel):
    """One independently decoded window with local timestamps and source samples."""

    model_config = {"extra": "forbid"}

    start_sample: Annotated[int, Field(ge=0, le=2**64 - 1)]
    sample_count: Annotated[int, Field(gt=0, le=2**64 - 1)]
    left_context: Annotated[int, Field(ge=0, le=2**64 - 1)]
    right_context: Annotated[int, Field(ge=0, le=2**64 - 1)]
    spans: list[WhisperChunkSpanV2]
    # None means the producer did not establish an exact ordered join. An
    # individual missing entry means the word was joined but had no in-crop onset.
    word_onsets: list[WhisperWordOnsetV2 | None] | None = None


class WhisperWindowsV2(BaseModel):
    """Contiguous sample ownership; never a parallel already-merged word list."""

    model_config = {"extra": "forbid"}

    sample_rate_hz: Annotated[int, Field(gt=0, le=2**32 - 1)]
    windows: list[WhisperWindowV2]

    @model_validator(mode="after")
    def admit_ownership(self) -> WhisperWindowsV2:
        if not self.windows:
            raise ValueError("at least one Whisper window is required")
        owned_end = 0
        for window in self.windows:
            if window.left_context + window.right_context >= window.sample_count:
                raise ValueError("Whisper window has no owned interior")
            if window.start_sample + window.left_context != owned_end:
                raise ValueError("Whisper owned interiors must be contiguous from zero")
            owned_end = window.start_sample + window.sample_count - window.right_context
            if owned_end > 2**64 - 1:
                raise ValueError("Whisper window end overflow")
            if window.word_onsets is not None:
                if len(window.word_onsets) != len(window.spans):
                    raise ValueError(
                        "Whisper onsets must address the entire word sequence"
                    )
                previous = None
                for onset in window.word_onsets:
                    if onset is None:
                        continue
                    if previous is not None and onset.first_token <= previous:
                        raise ValueError(
                            "Whisper onset token ranges must be disjoint and ordered"
                        )
                    if onset.at_s >= window.sample_count / self.sample_rate_hz:
                        raise ValueError(
                            "Whisper word onset is outside its decode window"
                        )
                    previous = onset.last_token
        if self.windows[0].left_context or self.windows[-1].right_context:
            raise ValueError("outer Whisper windows cannot claim exterior context")
        return self


class WhisperChunkResultPayloadV2(BaseModel):
    """Raw Whisper chunk output returned by Python (internally tagged)."""

    kind: Literal["whisper_chunk_result"] = "whisper_chunk_result"
    lang: LanguageCode
    text: str
    chunks: list[WhisperChunkSpanV2] | WhisperWindowsV2
    # Which models produced this text, as the runtime observed them. Required,
    # matching Rust: a result that cannot name its models cannot be stamped or
    # cached honestly, and an optional field would let a producer forget.
    model: AsrModelIdentityV2


class AsrElementKindV2(str, Enum):
    """Stable vocabulary for one monologue element returned by ASR."""

    TEXT = "text"
    PUNCTUATION = "punctuation"


# The largest admitted media offset, in milliseconds: Rust's
# `batchalign_types::interval::AdmittedInterval::MAX_MS`, the schema's
# `maximum` for an interval bound (held to it by
# `test_ipc_type_conformance.py`). A larger value is an absolute timestamp, not
# a media offset.
ADMITTED_INTERVAL_MAX_MS = 1_000_000_000_000

AdmittedMillisV2: TypeAlias = Annotated[int, Field(ge=0, le=ADMITTED_INTERVAL_MAX_MS)]
"""One bound of an admitted interval, in whole milliseconds of the media."""


class AsrElementTimedV2(BaseModel):
    """The provider timed the element, and the interval was admitted."""

    kind: Literal["timed"] = "timed"
    start_ms: AdmittedMillisV2
    end_ms: AdmittedMillisV2

    @model_validator(mode="after")
    def _validate_range(self) -> AsrElementTimedV2:
        if self.end_ms < self.start_ms:
            raise ValueError("ASR element end_ms must be >= start_ms")
        return self


UntimedCauseV2: TypeAlias = Literal[
    "provider_reported_no_timing",
    "provider_reported_no_start",
    "provider_reported_no_end",
    "segment_start_absent",
    "zero_length_span",
    "refused_by_admission",
]
"""Why an ASR element carries no interval (Rust ``UntimedCause``)."""


class AsrElementUntimedV2(BaseModel):
    """The element has no interval, for the named reason."""

    kind: Literal["untimed"] = "untimed"
    cause: UntimedCauseV2


AsrElementTimingV2: TypeAlias = Annotated[
    AsrElementTimedV2 | AsrElementUntimedV2, Field(discriminator="kind")
]
"""When one ASR element happened, admitted once where the provider's numbers
were read (Rust ``AsrElementTimingV2``)."""


class AsrElementV2(BaseModel):
    """One raw ASR element inside a speaker monologue."""

    value: str
    timing: AsrElementTimingV2
    kind: AsrElementKindV2
    confidence: FiniteFloat | None = None


class AttributedSpeakerV2(BaseModel):
    """The provider named a speaker; this is its own label for them."""

    kind: Literal["attributed"] = "attributed"
    label: Annotated[str, StringConstraints(min_length=1)]


class UndiarizedSpeakerV2(BaseModel):
    """The provider separates no speakers and named none."""

    kind: Literal["undiarized"] = "undiarized"


SpeakerAttributionV2: TypeAlias = Annotated[
    AttributedSpeakerV2 | UndiarizedSpeakerV2,
    Field(discriminator="kind"),
]
"""Who a provider attributed one monologue to.

Two states, because there are two facts, and the wire used to have a spelling
for only one. ``speaker`` was a bare string, so an engine that separates no
speakers at all had to write something, and what it wrote was ``"0"``:
indistinguishable from a provider's real first speaker, and downstream that
became a ``PAR0`` tier either way.
"""


class AsrMonologueV2(BaseModel):
    """One speaker-attributed monologue returned by a provider backend."""

    speaker: SpeakerAttributionV2
    elements: list[AsrElementV2]


class MonologueAsrResultPayloadV2(BaseModel):
    """Provider-shaped ASR output returned as speaker monologues (internally tagged)."""

    kind: Literal["monologue_asr_result"] = "monologue_asr_result"
    lang: LanguageCode
    monologues: list[AsrMonologueV2]
    # Required for the same reason as on the Whisper payload. For a cloud
    # provider this names the service and the parameter it was called with,
    # never an account credential.
    model: AsrModelIdentityV2


class WhisperTokenTimingV2(BaseModel):
    """One raw Whisper forced-alignment token onset."""

    text: str
    time_s: FiniteNonNegativeFloat


class WhisperTokenTimingResultPayloadV2(BaseModel):
    """Raw Whisper forced-alignment token output (internally tagged)."""

    kind: Literal["whisper_token_timing_result"] = "whisper_token_timing_result"
    tokens: list[WhisperTokenTimingV2]
    attention_capture: WhisperAttentionCaptureReceiptV2 | None = None


class IndexedWordTimingV2(BaseModel):
    """One word-level timing result."""

    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    confidence: FiniteFloat | None = None

    @model_validator(mode="after")
    def _validate_range(self) -> IndexedWordTimingV2:
        if self.end_ms < self.start_ms:
            raise ValueError("Indexed word timing end_ms must be >= start_ms")
        return self


class IndexedWordTimingResultPayloadV2(BaseModel):
    """Forced-alignment indexed timing output (internally tagged)."""

    kind: Literal["indexed_word_timing_result"] = "indexed_word_timing_result"
    indexed_timings: list[IndexedWordTimingV2 | None]


class MorphosyntaxPipelineV2(str, Enum):
    """Which morphosyntax pipeline variant analyzed an item.

    The same Stanza version and language can run three different procedures,
    and their output differs, so provenance names the variant.
    """

    STANDARD = "standard"
    """Stanza over the words Rust sent, as sent."""
    MANDARIN_RETOKENIZE = "mandarin_retokenize"
    """Stanza's neural tokenizer re-segmented a Mandarin utterance."""
    CANTONESE_PYCANTONESE_POS = "cantonese_pycantonese_pos"
    """Stanza's parse with PyCantonese part-of-speech tags for Cantonese."""


class MorphosyntaxModelIdentityV2(BaseModel):
    """The Stanza model that analyzed one morphosyntax item."""

    stanza_version: ReportedEngineName
    lang: LanguageCode
    pipeline: MorphosyntaxPipelineV2


class UdRelationRepairKindV2(str, Enum):
    """Why a relation a worker received from Stanza is not the one it applied.

    Closed on both sides of the boundary: a rewrite must be named here before
    a worker can report it, so no rewrite reaches a transcript under a name
    the reader does not know.
    """

    PAD_RELATION = "pad_relation"
    """A padding label (``<PAD>``, ``<UNK>``), which is no relation at all."""
    RELATION_CASE = "relation_case"
    """A UD relation in the wrong case (``NSUBJ``), lowercased."""
    RELATION_ALIAS = "relation_alias"
    """A known non-UD spelling of a UD relation (``iob`` for ``iobj``)."""
    UNKNOWN_RELATION = "unknown_relation"
    """No UD relation and no known equivalent, degraded to ``dep``."""
    CUE_ROOT_PROMOTION = "cue_root_promotion"
    """The appended root cue's sole lexical child is promoted to root."""


class UdRelationRepairV2(BaseModel):
    """One relation rewrite a worker made inside an analysis it returned."""

    field: Literal["relation"] = "relation"
    kind: UdRelationRepairKindV2
    word: str
    from_relation: str
    to_relation: str


class UdFeatureRepairKindV2(str, Enum):
    """Why a feature value a worker received from Stanza is not in its analysis.

    Closed on both sides of the boundary, like ``UdRelationRepairKindV2``.
    """

    PAD_FEATURE_VALUE = "pad_feature_value"
    """Padding (``<PAD>``, ``<UNK>``) as a feature value, which is no value."""


class UdFeatureRepairV2(BaseModel):
    """One feature value a worker removed from an analysis it returned."""

    field: Literal["feature_value"] = "feature_value"
    kind: UdFeatureRepairKindV2
    word: str
    feature: str
    removed_value: str


class UdFeatureNameRepairKindV2(str, Enum):
    """Why a feature name a worker received from Stanza is not in its analysis.

    Closed on both sides of the boundary, like ``UdRelationRepairKindV2``.
    """

    FEATURE_NAME_ALIAS = "feature_name_alias"
    """A known misspelling (``Verbform``), respelled to the UD name."""


class UdFeatureNameRepairV2(BaseModel):
    """One feature name a worker respelled inside an analysis it returned."""

    field: Literal["feature_name"] = "feature_name"
    kind: UdFeatureNameRepairKindV2
    word: str
    from_name: str
    to_name: str


class UdLemmaRepairKindV2(str, Enum):
    """Why a lemma a worker received from Stanza is not in its analysis.

    Closed on both sides of the boundary, like ``UdRelationRepairKindV2``.
    """

    PUNCTUATION_LEMMA = "punctuation_lemma"
    """Punctuation only, for a word with letters; the surface form applied."""


class UdLemmaRepairV2(BaseModel):
    """One lemma a worker replaced, by its word's surface form, inside an
    analysis it returned. The lemma applied is ``word`` itself."""

    field: Literal["lemma"] = "lemma"
    kind: UdLemmaRepairKindV2
    word: str
    from_lemma: str


UdRepairV2: TypeAlias = Annotated[
    UdRelationRepairV2 | UdFeatureRepairV2 | UdFeatureNameRepairV2 | UdLemmaRepairV2,
    Field(discriminator="field"),
]
"""One repair a worker made inside an analysis (internally tagged on ``field``).

The ONE list an analyzed item carries: every repair site produces one of
these, so the file's provenance count that reads the list cannot miss a kind.
"""


class MorphosyntaxAnalyzedItemV2(BaseModel):
    """An item Stanza analyzed, with the model that analyzed it.

    ``repairs`` is required, with no default, for the reason ``model`` is: a
    default would make "this worker repaired nothing" and "this worker does
    not report repairs" the same value, which is the shape that let a rewrite
    live only in a log line.
    """

    kind: Literal["analyzed"] = "analyzed"
    raw_sentences: list[WorkerJSONValue]
    model: MorphosyntaxModelIdentityV2
    repairs: list[UdRepairV2]


class MorphosyntaxNoWordsItemV2(BaseModel):
    """An utterance with no words: it has no morphology, and no model ran.

    Carries no identity on purpose. The producer used to attach one, naming a
    model that never saw the item.
    """

    kind: Literal["no_words"] = "no_words"


class MorphosyntaxFailedItemV2(BaseModel):
    """An item that could not be analyzed, with the reason."""

    kind: Literal["failed"] = "failed"
    error: str


MorphosyntaxItemResultV2: TypeAlias = Annotated[
    MorphosyntaxAnalyzedItemV2 | MorphosyntaxNoWordsItemV2 | MorphosyntaxFailedItemV2,
    Field(discriminator="kind"),
]
"""One morphosyntax item outcome (internally tagged on ``kind``).

A union rather than three optional fields: an analysis without its model, or
a result that is both an analysis and an error, is no longer a value this
type can hold, so neither the bridge nor the server checks for it.
"""


class MorphosyntaxResultPayloadV2(BaseModel):
    """Batched morphosyntax response payload (internally tagged)."""

    kind: Literal["morphosyntax_result"] = "morphosyntax_result"
    items: list[MorphosyntaxItemResultV2]


class UtsegBoundaryActionV2(str, Enum):
    """Closed semantic labels emitted by the utterance-boundary model."""

    ORDINARY = "ordinary"
    CAPITALIZED_ONSET = "capitalized_onset"
    PERIOD_BOUNDARY = "period_boundary"
    QUESTION_BOUNDARY = "question_boundary"
    EXCLAMATION_BOUNDARY = "exclamation_boundary"
    COMMA = "comma"


class UtsegNormalizationRevisionV2(str, Enum):
    """Closed normalization semantics for boundary-model evidence."""

    LOWER_STRIP_ASCII_PUNCTUATION_V1 = "lower-strip-ascii-punctuation-v1"


class UtsegAdjacencyPolicyRevisionV2(str, Enum):
    """Closed raw-to-applied boundary-action policy revisions."""

    SUPPRESS_EARLIER_ADJACENT_NONORDINARY_V1 = (
        "suppress-earlier-adjacent-nonordinary-v1"
    )
    SUPPRESS_EARLIER_ADJACENT_BOUNDARIES_V1 = "suppress-earlier-adjacent-boundaries-v1"


BoundaryProbabilityMicrosV2: TypeAlias = Annotated[int, Field(ge=0, le=1_000_000)]
"""Fixed-point boundary probability in the inclusive unit interval."""


class UtsegClassifiedBoundaryEvidenceV2(BaseModel):
    """Model evidence for one input word that reached classification."""

    kind: Literal["classified"] = "classified"
    raw_action: UtsegBoundaryActionV2
    applied_action: UtsegBoundaryActionV2
    boundary_probability_micros: BoundaryProbabilityMicrosV2


class UtsegNormalizationOmissionV2(BaseModel):
    """Evidence that normalization removed one word before classification."""

    kind: Literal["normalization_omission"] = "normalization_omission"


class UtsegModelShortCircuitV2(BaseModel):
    """Evidence that the normalized input was too short for inference."""

    kind: Literal["model_short_circuit"] = "model_short_circuit"


UtsegWordBoundaryEvidenceV2: TypeAlias = Annotated[
    UtsegClassifiedBoundaryEvidenceV2
    | UtsegNormalizationOmissionV2
    | UtsegModelShortCircuitV2,
    Field(discriminator="kind"),
]
"""One typed evidence state parallel to an input word."""


class UtsegBoundaryModelEvidenceV2(BaseModel):
    """Model provenance plus per-input-word boundary evidence."""

    model_id: Annotated[str, StringConstraints(min_length=1)]
    # Required, and commit-shaped. The boundary model is loaded from a pinned
    # snapshot whose commit is read off the directory on disk, so there is no
    # boundary result without an exact revision behind it.
    model_revision: HubCommitV2
    normalization_revision: UtsegNormalizationRevisionV2
    adjacency_policy_revision: UtsegAdjacencyPolicyRevisionV2
    word_evidence: list[UtsegWordBoundaryEvidenceV2]


class UtsegBoundaryModelItemV2(BaseModel):
    """An item the boundary model segmented, with its per-word evidence."""

    kind: Literal["boundary_model"] = "boundary_model"
    assignments: list[int]
    boundary_model_evidence: UtsegBoundaryModelEvidenceV2


class UtsegUnattributedItemV2(BaseModel):
    """An item assigned without a model: one word is one utterance."""

    kind: Literal["unattributed"] = "unattributed"
    assignments: list[int]


class UtsegConstituencyItemV2(BaseModel):
    """An item the Stanza constituency fallback parsed; Rust computes the
    assignments from the trees."""

    kind: Literal["constituency"] = "constituency"
    # At least one tree: a parse with none is the item's failure, which Rust
    # refuses too (`ConstituencyParse::read`).
    trees: list[str] = Field(min_length=1)


class UtsegFailedItemV2(BaseModel):
    """An item that could not be segmented, with the reason."""

    kind: Literal["failed"] = "failed"
    error: str


UtsegItemResultV2: TypeAlias = Annotated[
    UtsegBoundaryModelItemV2
    | UtsegUnattributedItemV2
    | UtsegConstituencyItemV2
    | UtsegFailedItemV2,
    Field(discriminator="kind"),
]
"""One utseg item outcome (internally tagged on ``kind``).

A union rather than four optional fields: assignments beside trees, evidence
without assignments, an error beside a success, or no outcome at all is no
longer a value this type can hold, so neither the bridge nor the server
checks for it.
"""


class UtsegResultPayloadV2(BaseModel):
    """Batched utterance-segmentation response payload (internally tagged)."""

    kind: Literal["utseg_result"] = "utseg_result"
    items: list[UtsegItemResultV2]


class TranslationTranslatedItemV2(BaseModel):
    """An item the engine translated, naming that engine."""

    kind: Literal["translated"] = "translated"
    raw_translation: str
    engine: ReportedEngineName


class TranslationBlankInputItemV2(BaseModel):
    """Whitespace-only input: never sent to an engine, so it names none."""

    kind: Literal["blank_input"] = "blank_input"


class TranslationProviderStatusItemV2(BaseModel):
    """The provider answered an HTTP status instead of a translation.

    The worker reports and never retries: the Rust control plane decides
    whether the status is waited out, where the wait is visible to the job's
    deadline and cancellation.
    """

    kind: Literal["provider_status"] = "provider_status"
    status: Annotated[int, Field(ge=100, le=599)]
    retry_after_s: FiniteNonNegativeFloat | None = None
    error: str


class TranslationNoResponseItemV2(BaseModel):
    """The request reached no provider answer: a transport failure."""

    kind: Literal["no_response"] = "no_response"
    error: str


class TranslationFailedItemV2(BaseModel):
    """The engine failed the item with no provider semantics; final."""

    kind: Literal["failed"] = "failed"
    error: str


TranslationItemResultV2: TypeAlias = Annotated[
    TranslationTranslatedItemV2
    | TranslationBlankInputItemV2
    | TranslationProviderStatusItemV2
    | TranslationNoResponseItemV2
    | TranslationFailedItemV2,
    Field(discriminator="kind"),
]
"""One translation item outcome (internally tagged on ``kind``)."""


class TranslationResultPayloadV2(BaseModel):
    """Batched translation response payload (internally tagged)."""

    kind: Literal["translation_result"] = "translation_result"
    items: list[TranslationItemResultV2]


class CorefChainRefV2(BaseModel):
    """One structured coreference chain reference returned by Python."""

    chain_id: int = Field(ge=0)
    is_start: bool
    is_end: bool


class CorefAnnotationV2(BaseModel):
    """One per-sentence coreference annotation returned by Python."""

    sentence_idx: int = Field(ge=0)
    words: list[list[CorefChainRefV2]]


class CorefResolvedItemV2(BaseModel):
    """A document the engine resolved, naming that engine.

    ``annotations`` may be empty: a resolved document with no chains.
    """

    kind: Literal["resolved"] = "resolved"
    annotations: list[CorefAnnotationV2]
    engine: ReportedEngineName


class CorefNoSentencesItemV2(BaseModel):
    """A document with no sentences: never sent to an engine, so it names none."""

    kind: Literal["no_sentences"] = "no_sentences"


class CorefFailedItemV2(BaseModel):
    """A document that could not be resolved, with the reason."""

    kind: Literal["failed"] = "failed"
    error: str


CorefItemResultV2: TypeAlias = Annotated[
    CorefResolvedItemV2 | CorefNoSentencesItemV2 | CorefFailedItemV2,
    Field(discriminator="kind"),
]
"""One coreference item outcome (internally tagged on ``kind``)."""


class CorefResultPayloadV2(BaseModel):
    """Batched coreference response payload (internally tagged)."""

    kind: Literal["coref_result"] = "coref_result"
    items: list[CorefItemResultV2]


class WordSegmentationResultPayloadV2(BaseModel):
    """Batched word-segmentation response payload (internally tagged)."""

    kind: Literal["word_segmentation_result"] = "word_segmentation_result"
    segmenter: ReportedEngineName
    items: list[list[str]]


class UdPieceV2(BaseModel):
    """One Universal Dependencies word as the dividing model reported it."""

    text: str
    upos: str
    xpos: str | None = None


class UdPiecesResultPayloadV2(BaseModel):
    """Batched UD-pieces response payload (internally tagged)."""

    kind: Literal["ud_pieces_result"] = "ud_pieces_result"
    tokenizer: ReportedEngineName
    items: list[list[UdPieceV2]]


class SpeakerSegmentV2(BaseModel):
    """One raw speaker diarization segment returned by Python."""

    start_ms: AdmittedMillisV2
    end_ms: AdmittedMillisV2
    speaker: SpeakerId

    @model_validator(mode="after")
    def _validate_range(self) -> SpeakerSegmentV2:
        if self.end_ms < self.start_ms:
            raise ValueError("Speaker segment end_ms must be >= start_ms")
        return self


class PyannoteAISpeakerEvidenceV2(BaseModel):
    """Completed paid pyannoteAI job before local normalization."""

    kind: Literal["pyannote_ai"] = "pyannote_ai"
    job_id: str = Field(min_length=1)
    output: dict[str, Any]
    warning: str | None = None


class LocalPyannoteSpeakerEvidenceV2(BaseModel):
    """Segments returned by the local pyannote runtime."""

    kind: Literal["pyannote"] = "pyannote"
    segments: list[SpeakerSegmentV2]
    loaded_graph: SpeakerLoadedModelGraph | None = None


SpeakerInferenceEvidenceV2: TypeAlias = Annotated[
    PyannoteAISpeakerEvidenceV2 | LocalPyannoteSpeakerEvidenceV2,
    Field(discriminator="kind"),
]


class SpeakerResultPayloadV2(BaseModel):
    """Backend-specific speaker evidence returned by the model host."""

    kind: Literal["speaker_result"] = "speaker_result"
    evidence: SpeakerInferenceEvidenceV2


class EmbeddedSpanV2(BaseModel):
    """A span the model measured."""

    kind: Literal["embedded"] = "embedded"
    vector: list[FiniteFloat]


class SpanTooShortForEmbeddingV2(BaseModel):
    """A span below the model's own minimum input length.

    Its own variant rather than an empty vector: the pinned model returns an
    all-NaN vector for such a span, which reads as a measurement and compares
    false against every threshold.
    """

    kind: Literal["too_short"] = "too_short"
    frame_count: int = Field(ge=0)


SpeakerEmbeddingOutcomeV2: TypeAlias = Annotated[
    EmbeddedSpanV2 | SpanTooShortForEmbeddingV2,
    Field(discriminator="kind"),
]


class SpeakerEmbeddingSpanResultV2(BaseModel):
    """One requested span's outcome, echoing the id it was requested under."""

    span_id: str
    outcome: SpeakerEmbeddingOutcomeV2


class SpeakerEmbeddingResultPayloadV2(BaseModel):
    """Embeddings for every requested span, plus the model's own bounds."""

    kind: Literal["speaker_embedding_result"] = "speaker_embedding_result"
    dimension: int = Field(gt=0)
    minimum_frames: int = Field(gt=0)
    spans: list[SpeakerEmbeddingSpanResultV2]


class OpenSmileResultPayloadV2(BaseModel):
    """Raw openSMILE tabular output returned by the model host (internally tagged)."""

    kind: Literal["opensmile_result"] = "opensmile_result"
    feature_set: str
    feature_level: str
    num_features: int = Field(ge=0)
    duration_segments: int = Field(ge=0)
    audio_file: str
    rows: list[dict[str, FiniteFloat]]
    success: bool
    error: str | None = None


class AvqiResultPayloadV2(BaseModel):
    """Raw AVQI metrics returned by the model host (internally tagged)."""

    kind: Literal["avqi_result"] = "avqi_result"
    avqi: FiniteFloat
    cpps: FiniteFloat
    hnr: FiniteFloat
    shimmer_local: FiniteFloat
    shimmer_local_db: FiniteFloat
    slope: FiniteFloat
    tilt: FiniteFloat
    cs_file: str
    sv_file: str
    success: bool
    error: str | None = None


# Backward-compatible aliases: with internally tagged unions, the payload
# structs carry the ``kind`` field directly, no wrapper needed.
WhisperChunkResultV2 = WhisperChunkResultPayloadV2
MonologueAsrResultV2 = MonologueAsrResultPayloadV2
WhisperTokenTimingResultV2 = WhisperTokenTimingResultPayloadV2
IndexedWordTimingResultV2 = IndexedWordTimingResultPayloadV2
MorphosyntaxResultV2 = MorphosyntaxResultPayloadV2
UtsegResultV2 = UtsegResultPayloadV2
TranslationResultV2 = TranslationResultPayloadV2
CorefResultV2 = CorefResultPayloadV2
WordSegmentationResultV2 = WordSegmentationResultPayloadV2
UdPiecesResultV2 = UdPiecesResultPayloadV2
SpeakerResultV2 = SpeakerResultPayloadV2
SpeakerEmbeddingResultV2 = SpeakerEmbeddingResultPayloadV2
OpenSmileResultV2 = OpenSmileResultPayloadV2
AvqiResultV2 = AvqiResultPayloadV2

TaskResultV2: TypeAlias = Annotated[
    FaPreparationResultPayloadV2
    | WhisperChunkResultPayloadV2
    | MonologueAsrResultPayloadV2
    | WhisperTokenTimingResultPayloadV2
    | IndexedWordTimingResultPayloadV2
    | MorphosyntaxResultPayloadV2
    | UtsegResultPayloadV2
    | TranslationResultPayloadV2
    | CorefResultPayloadV2
    | WordSegmentationResultPayloadV2
    | UdPiecesResultPayloadV2
    | SpeakerResultPayloadV2
    | SpeakerEmbeddingResultPayloadV2
    | OpenSmileResultPayloadV2
    | AvqiResultPayloadV2,
    Field(discriminator="kind"),
]
"""Typed execute result payload (internally tagged on ``kind``)."""


class ExecuteSuccessV2(BaseModel):
    """Successful execute outcome."""

    kind: Literal["success"] = "success"


class ExecuteErrorV2(BaseModel):
    """Protocol/runtime failure outcome."""

    kind: Literal["error"] = "error"
    code: ProtocolErrorCodeV2
    message: str


ExecuteOutcomeV2: TypeAlias = Annotated[
    ExecuteSuccessV2 | ExecuteErrorV2,
    Field(discriminator="kind"),
]
"""Top-level execute outcome."""


class ExecuteResponseV2(BaseModel):
    """Top-level V2 execute response.

    The outcome/result pairing is STRUCTURAL on both sides of the FFI since
    2026-08-21: the Rust type refuses a disagreeing pair at deserialization,
    and this validator refuses it where a Python handler would BUILD one, so
    the violation fails at its producer instead of surfacing as a refused
    wire line on the Rust side.
    """

    request_id: WorkerRequestIdV2
    outcome: ExecuteOutcomeV2
    result: TaskResultV2 | None = None
    elapsed_s: FiniteNonNegativeFloat

    @model_validator(mode="after")
    def _outcome_and_result_agree(self) -> ExecuteResponseV2:
        if isinstance(self.outcome, ExecuteSuccessV2) and self.result is None:
            raise ValueError(
                "execute response claimed success but carried no result payload"
            )
        if isinstance(self.outcome, ExecuteErrorV2) and self.result is not None:
            raise ValueError(
                "execute response reported an error but also carried a result payload"
            )
        return self


ProgressCountV2: TypeAlias = Annotated[int, Field(ge=0, le=2**32 - 1)]
"""A progress count: the Rust side reads it as a ``u32``."""


class DownloadGrowthV2(BaseModel):
    """A model download's measured growth so far, in KiB."""

    kind: Literal["download_growth"] = "download_growth"
    grown_kib: ProgressCountV2


class PhaseEdgeV2(str, Enum):
    """Which end of a phase a ``PhaseV2`` event marks."""

    BEGIN = "begin"
    COMPLETE = "complete"


class PhaseV2(BaseModel):
    """A named phase boundary."""

    kind: Literal["phase"] = "phase"
    edge: PhaseEdgeV2


LoadMeasureV2: TypeAlias = Annotated[
    DownloadGrowthV2 | PhaseV2,
    Field(discriminator="kind"),
]
"""What a model load's progress measures: a download's growth, or a phase
boundary. Never items: request work is ``RequestProgressV2``."""


class UnitProgressV2(BaseModel):
    """Request work counted in items: how many of a request's items are done.

    Admitted only with ``completed <= total``, as on the Rust side, so a
    producer that counts past its total fails where it builds the count
    instead of as a refused wire line.
    """

    completed: ProgressCountV2
    total: ProgressCountV2

    @model_validator(mode="after")
    def _completed_within_total(self) -> UnitProgressV2:
        if self.completed > self.total:
            raise ValueError(
                f"progress reports {self.completed} of {self.total} items done"
            )
        return self


class LoadProgressV2(BaseModel):
    """A model load's progress (worker startup, ``ensure_task``, or a download
    inside one): no request owns it. The supervisor's stall window reads it."""

    scope: Literal["load"] = "load"
    stage: str
    """Stable stage name; for a phase, without any edge suffix."""
    measure: LoadMeasureV2


class RequestProgressV2(BaseModel):
    """One request's work, counted in items, under that request's (non-empty)
    id. Never extends a model load's stall window."""

    scope: Literal["request"] = "request"
    request_id: WorkerRequestIdV2
    stage: str
    progress: UnitProgressV2


ProgressEventV2: TypeAlias = Annotated[
    LoadProgressV2 | RequestProgressV2,
    Field(discriminator="scope"),
]
"""One progress event, by scope. The scope decides what the number can be:
units in a load, growth in a request, and request progress with no request are
not values of this union."""


class ShutdownRequestV2(BaseModel):
    """Shutdown request sent to a V2 worker."""

    request_id: WorkerRequestIdV2
