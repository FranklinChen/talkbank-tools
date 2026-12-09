# affects: batchalign/worker/_execute_v2.py
# affects: batchalign/worker/_types_v2.py
"""Tests for the live worker-protocol V2 execution router."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from batchalign.inference._domain_types import TranslationBackend
from batchalign.inference.asr import (
    AsrElement,
    AsrMonologue,
    AttributedSpeaker,
    MonologueAsrResponse,
)
from batchalign.inference.avqi import AvqiResponse
from batchalign.inference.opensmile import OpenSmileResponse
from batchalign.inference.speaker import (
    LocalPyannoteSpeakerEvidence,
    SpeakerResponse,
    SpeakerSegment,
)
from batchalign.inference.utseg import UtsegInferenceRequest
from batchalign.inference.word_segmentation import segment_batch
from batchalign.tests._asr_model_pins import (
    loaded_identity,
    request_models,
)
from batchalign.tests._loaded_hosts import (
    TEST_LOCAL_SPEAKER_GRAPH,
    diarization,
    loads,
    local_asr,
    morphosyntax,
    prepare_fa_fixture,
    provider_asr,
    whisper_fa,
    word_fa,
)
from batchalign.worker._execute_v2 import execute_on_loads, execute_request_v2
from batchalign.worker._loads import (
    ASR_LOAD,
    AVQI_LOAD,
    COREF_LOAD,
    FA_LOAD,
    MORPHOSYNTAX_LOAD,
    OPENSMILE_LOAD,
    SPEAKER_LOCAL_PYANNOTE_LOAD,
    TRANSLATE_LOAD,
    UTSEG_LOAD,
    WORD_SEGMENTATION_LOAD,
    ControlPlaneAsr,
    LoadedAvqi,
    LoadedCoref,
    LoadedOpenSmile,
    LoadedTranslate,
    LoadedUtseg,
    LoadedWordSegmentation,
)
from batchalign.worker._types import (
    BatchInferRequest,
    BatchInferResponse,
    InferResponse,
    ItemProduced,
    TaskLoadRegistry,
    _state,
)
from batchalign.worker._types_v2 import (
    AsrBackendV2,
    AsrRequestV2,
    AttributedSpeakerV2,
    AvqiRequestV2,
    AvqiResultV2,
    CorefRequestV2,
    CorefResolvedItemV2,
    CorefResultV2,
    ExactlySpeakersV2,
    ExecuteErrorV2,
    ExecuteRequestV2,
    ExecuteResponseV2,
    ExecuteSuccessV2,
    FaBackendV2,
    FaCandidateV2,
    FaTextModeV2,
    ForcedAlignmentRequestV2,
    InferenceTaskV2,
    InlineJsonRefV2,
    IntegratedDiarizationV2,
    MonologueAsrResultV2,
    MorphosyntaxAnalyzedItemV2,
    MorphosyntaxRequestV2,
    MorphosyntaxResultV2,
    NotRequestedDiarizationV2,
    OpenSmileRequestV2,
    OpenSmileResultV2,
    PreparedAudioEncodingV2,
    PreparedAudioInputV2,
    PreparedAudioRefV2,
    PreparedTextEncodingV2,
    PreparedTextRefV2,
    ProtocolErrorCodeV2,
    ProviderMediaInputV2,
    SpeakerBackendV2,
    SpeakerPreparedAudioInputV2,
    SpeakerRequestV2,
    SpeakerResultV2,
    TranslateRequestV2,
    TranslationResultV2,
    UtsegRequestV2,
    UtsegResultV2,
    UtsegSegmenterV2,
    WhisperChunkResultPayloadV2,
    WhisperChunkResultV2,
    WhisperChunkSpanV2,
    WhisperTokenTimingResultV2,
    WordSegmentationRequestV2,
    WordSegmentationResultV2,
    WordSegmenterV2,
)


def _write_pcm_f32le(path: Path, samples: np.ndarray) -> None:
    """Write little-endian float32 PCM test data to disk."""

    path.write_bytes(samples.astype("<f4").tobytes())


def _write_fa_payload(path: Path) -> None:
    """Write a minimal prepared FA payload for live V2 router tests."""

    path.write_text(
        json.dumps(
            {
                "words": ["hello", "world"],
                "word_ids": ["u0:w0", "u0:w1"],
                "word_utterance_indices": [0, 0],
                "word_utterance_word_indices": [0, 1],
            }
        ),
        encoding="utf-8",
    )


def _write_json_payload(path: Path, value: object) -> None:
    """Write one prepared JSON payload for live V2 router tests."""

    path.write_text(json.dumps(value), encoding="utf-8")


def _morphosyntax_that_must_not_run() -> TaskLoadRegistry:
    """A loaded morphosyntax host whose runner fails the test if called.

    For requests the Rust control plane must refuse before the runner runs
    (a corrupt or malformed frozen batch): the load is present, so what is
    under test is the artifact check, not the load resolution.
    """

    def _must_not_run(_req: object) -> BatchInferResponse:
        raise AssertionError("the runner must not be called for this batch")

    return loads((MORPHOSYNTAX_LOAD, morphosyntax(_must_not_run)))


def _assert_runtime_failure_response(response, message_fragment: str) -> None:
    """Assert one typed runtime-failure response from the V2 router."""

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.RUNTIME_FAILURE
    assert message_fragment in response.outcome.message
    assert response.result is None


def test_test_echo_rejects_mismatched_task_payload_boundary() -> None:
    """Test-echo mode must still reject malformed top-level V2 task/payload pairs."""

    previous_test_echo = _state.test_echo
    previous_test_delay_ms = _state.test_delay_ms
    _state.test_echo = True
    _state.test_delay_ms = 0
    try:
        response = execute_request_v2(
            request=ExecuteRequestV2(
                request_id="req-execute-v2-mismatch-1",
                task=InferenceTaskV2.MORPHOSYNTAX,
                payload=AsrRequestV2(
                    lang="eng",
                    backend=AsrBackendV2.HK_TENCENT,
                    input=ProviderMediaInputV2(
                        media_path="/tmp/provider.wav",
                        diarization=IntegratedDiarizationV2(speakers=2),
                    ),
                    models=request_models(AsrBackendV2.HK_TENCENT),
                ),
                attachments=[],
            )
        )
    finally:
        _state.test_echo = previous_test_echo
        _state.test_delay_ms = previous_test_delay_ms

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.INVALID_PAYLOAD
    assert "does not match task morphosyntax" in response.outcome.message
    assert response.result is None


def test_test_echo_derives_speaker_evidence_from_backend_payload() -> None:
    """Echo placeholders preserve speaker backend provenance structurally."""

    previous_test_echo = _state.test_echo
    previous_test_delay_ms = _state.test_delay_ms
    _state.test_echo = True
    _state.test_delay_ms = 0
    try:
        for backend in SpeakerBackendV2:
            response = execute_request_v2(
                request=ExecuteRequestV2(
                    request_id=f"req-execute-v2-echo-{backend.value}",
                    task=InferenceTaskV2.SPEAKER,
                    payload=SpeakerRequestV2(
                        backend=backend,
                        input=SpeakerPreparedAudioInputV2(
                            audio_ref_id="unused-in-echo"
                        ),
                        speakers=ExactlySpeakersV2(count=2),
                    ),
                    attachments=[],
                )
            )
            assert isinstance(response.outcome, ExecuteSuccessV2)
            assert isinstance(response.result, SpeakerResultV2)
            assert response.result.evidence.kind == backend.value
    finally:
        _state.test_echo = previous_test_echo
        _state.test_delay_ms = previous_test_delay_ms


def _make_fa_request(
    tmp_path: Path,
) -> tuple[
    PreparedTextRefV2,
    PreparedAudioRefV2,
    ForcedAlignmentRequestV2,
]:
    """Build the attachments and payload wrapper for one FA V2 request."""

    payload_path = tmp_path / "payload.json"
    audio_path = tmp_path / "audio.pcm"
    _write_fa_payload(payload_path)
    _write_pcm_f32le(audio_path, np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32))

    return (
        PreparedTextRefV2(
            id="payload-ref-1",
            path=str(payload_path),
            encoding=PreparedTextEncodingV2.UTF8_JSON,
            byte_offset=0,
            byte_len=payload_path.stat().st_size,
        ),
        PreparedAudioRefV2(
            id="audio-ref-1",
            path=str(audio_path),
            encoding=PreparedAudioEncodingV2.PCM_F32LE,
            channels=1,
            sample_rate_hz=16000,
            frame_count=4,
            byte_offset=0,
            byte_len=16,
        ),
        ForcedAlignmentRequestV2(
            phase=FaCandidateV2(),
            backend=FaBackendV2.WHISPER,
            payload_ref_id="payload-ref-1",
            audio_ref_id="audio-ref-1",
            # `--pauses` is expressed as the text mode now, not as a second
            # boolean the host applies after this one.
            text_mode=FaTextModeV2.CHAR_SPACED,
        ),
    )


def test_routes_forced_alignment_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand FA requests to the staged FA executor."""

    payload_attachment, audio_attachment, payload = _make_fa_request(tmp_path)

    response = execute_on_loads(
        prepare_fa_fixture(
            ExecuteRequestV2(
                request_id="req-execute-v2-fa-1",
                task=InferenceTaskV2.FORCED_ALIGNMENT,
                payload=payload,
                attachments=[payload_attachment, audio_attachment],
            )
        ),
        loads(
            (
                FA_LOAD,
                whisper_fa(
                    lambda audio, text: [
                        ("hello", 0.1 if audio.shape == (4,) else 0.0),
                        ("world", 0.3 if text == "h e l l o   w o r l d" else 0.0),
                    ]
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, WhisperTokenTimingResultV2)
    assert response.result.tokens[0].text == "hello"
    assert response.result.tokens[1].time_s == 0.3


def test_routes_asr_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand ASR requests to the ASR executor."""

    _payload_attachment, audio_attachment, _payload = _make_fa_request(tmp_path)

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-asr-1",
            task=InferenceTaskV2.ASR,
            payload=AsrRequestV2(
                lang="eng",
                backend=AsrBackendV2.LOCAL_WHISPER,
                input=PreparedAudioInputV2(audio_ref_id="audio-ref-1"),
                models=request_models(AsrBackendV2.LOCAL_WHISPER),
            ),
            attachments=[audio_attachment],
        ),
        loads(
            (
                ASR_LOAD,
                local_asr(
                    lambda audio, lang: WhisperChunkResultPayloadV2(
                        lang=lang,
                        text="hello",
                        chunks=[
                            WhisperChunkSpanV2(
                                text="hello",
                                start_s=0.0 if audio.shape == (4,) else 1.0,
                                end_s=0.5,
                            )
                        ],
                        model=loaded_identity(AsrBackendV2.LOCAL_WHISPER),
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, WhisperChunkResultV2)
    assert response.result.text == "hello"


def test_routes_provider_media_asr_execute_v2_request() -> None:
    """The live V2 router should hand provider-media ASR requests to ASR hosts."""

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-asr-provider-1",
            task=InferenceTaskV2.ASR,
            payload=AsrRequestV2(
                lang="yue",
                backend=AsrBackendV2.HK_TENCENT,
                input=ProviderMediaInputV2(
                    media_path="/tmp/provider.wav",
                    diarization=IntegratedDiarizationV2(speakers=2),
                ),
                models=request_models(AsrBackendV2.HK_TENCENT),
            ),
            attachments=[],
        ),
        loads(
            (
                ASR_LOAD,
                provider_asr(
                    AsrBackendV2.HK_TENCENT,
                    lambda item: MonologueAsrResponse(
                        lang=item.lang,
                        monologues=[
                            AsrMonologue(
                                speaker=AttributedSpeaker(label="1"),
                                elements=[
                                    AsrElement(value=item.audio_path, type="text")
                                ],
                            )
                        ],
                    ),
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, MonologueAsrResultV2)
    assert response.result.monologues[0].speaker == AttributedSpeakerV2(label="1")
    assert response.result.monologues[0].elements[0].value == "/tmp/provider.wav"


def test_routes_speaker_execute_v2_request(tmp_path: Path) -> None:
    """Guards: The live router drives the selected local speaker host and preserves the returned model graph.
    Kind: wire
    Not a type: Dispatch or the native bridge can project the typed host result incorrectly.
    State: Private PCM, a typed load registry and the actual native extension exercise the router.
    Concurrency: Private PCM and a per-test load registry.
    """

    audio_path = tmp_path / "speaker-audio.pcm"
    _write_pcm_f32le(audio_path, np.asarray([0.2, 0.1, 0.0, -0.1], dtype=np.float32))
    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-speaker-1",
            task=InferenceTaskV2.SPEAKER,
            payload=SpeakerRequestV2(
                backend=SpeakerBackendV2.PYANNOTE,
                input=SpeakerPreparedAudioInputV2(audio_ref_id="audio-ref-speaker-1"),
                speakers=ExactlySpeakersV2(count=3),
            ),
            attachments=[
                PreparedAudioRefV2(
                    id="audio-ref-speaker-1",
                    path=str(audio_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                )
            ],
        ),
        loads(
            (
                SPEAKER_LOCAL_PYANNOTE_LOAD,
                diarization(
                    lambda audio, sample_rate_hz, speakers: SpeakerResponse(
                        evidence=LocalPyannoteSpeakerEvidence(
                            loaded_graph=TEST_LOCAL_SPEAKER_GRAPH,
                            segments=[
                                SpeakerSegment(
                                    start_ms=0,
                                    end_ms=1200,
                                    speaker=f"SPEAKER_{speakers.count}_{sample_rate_hz}_{audio.shape[0]}",
                                )
                            ],
                        )
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, SpeakerResultV2)
    assert response.result.evidence.kind == "pyannote"
    assert response.result.evidence.loaded_graph == TEST_LOCAL_SPEAKER_GRAPH
    assert response.result.evidence.segments[0].speaker == "SPEAKER_3_16000_4"
    assert response.result.evidence.segments[0].end_ms == 1200


def test_routes_opensmile_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand openSMILE requests to the staged executor."""

    audio_path = tmp_path / "opensmile-audio.pcm"
    _write_pcm_f32le(audio_path, np.asarray([0.0, 0.5, -0.5, 0.25], dtype=np.float32))

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-opensmile-1",
            task=InferenceTaskV2.OPENSMILE,
            payload=OpenSmileRequestV2(
                audio_ref_id="audio-ref-opensmile-1",
                feature_set="eGeMAPSv02",
                feature_level="functionals",
            ),
            attachments=[
                PreparedAudioRefV2(
                    id="audio-ref-opensmile-1",
                    path=str(audio_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                )
            ],
        ),
        loads(
            (
                OPENSMILE_LOAD,
                LoadedOpenSmile(
                    runner=lambda audio, sample_rate_hz, feature_set, feature_level, audio_label: (
                        OpenSmileResponse(
                            feature_set=feature_set,
                            feature_level=feature_level,
                            num_features=2 if sample_rate_hz == 16000 else 0,
                            duration_segments=1 if audio.shape == (4,) else 0,
                            audio_file=audio_label,
                            rows=[{"f0_mean": 100.0, "jitter_local": 0.1}],
                            success=True,
                        )
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, OpenSmileResultV2)
    assert response.result.rows[0]["f0_mean"] == 100.0
    assert response.result.feature_set == "eGeMAPSv02"


def test_invalid_opensmile_host_output_becomes_runtime_failure(tmp_path: Path) -> None:
    """Malformed openSMILE host output should be classified as runtime failure."""

    audio_path = tmp_path / "opensmile-invalid-audio.pcm"
    _write_pcm_f32le(audio_path, np.asarray([0.0, 0.5, -0.5, 0.25], dtype=np.float32))

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-opensmile-invalid-1",
            task=InferenceTaskV2.OPENSMILE,
            payload=OpenSmileRequestV2(
                audio_ref_id="audio-ref-opensmile-invalid-1",
                feature_set="eGeMAPSv02",
                feature_level="functionals",
            ),
            attachments=[
                PreparedAudioRefV2(
                    id="audio-ref-opensmile-invalid-1",
                    path=str(audio_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                )
            ],
        ),
        loads(
            (
                OPENSMILE_LOAD,
                LoadedOpenSmile(
                    runner=lambda *_args: OpenSmileResponse(
                        feature_set="eGeMAPSv02",
                        feature_level="functionals",
                        num_features=1,
                        duration_segments=1,
                        audio_file="invalid.wav",
                        rows=[{"f0_mean": float("nan")}],
                        success=True,
                    )
                ),
            ),
        ),
    )

    _assert_runtime_failure_response(response, "invalid openSMILE host output")


def test_routes_avqi_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand AVQI requests to the staged executor."""

    cs_path = tmp_path / "sample.cs.pcm"
    sv_path = tmp_path / "sample.sv.pcm"
    _write_pcm_f32le(cs_path, np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
    _write_pcm_f32le(sv_path, np.asarray([0.5, 0.6, 0.7, 0.8], dtype=np.float32))

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-avqi-1",
            task=InferenceTaskV2.AVQI,
            payload=AvqiRequestV2(
                cs_audio_ref_id="audio-ref-avqi-cs-1",
                sv_audio_ref_id="audio-ref-avqi-sv-1",
            ),
            attachments=[
                PreparedAudioRefV2(
                    id="audio-ref-avqi-cs-1",
                    path=str(cs_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                ),
                PreparedAudioRefV2(
                    id="audio-ref-avqi-sv-1",
                    path=str(sv_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                ),
            ],
        ),
        loads(
            (
                AVQI_LOAD,
                LoadedAvqi(
                    runner=lambda cs_audio, cs_rate, sv_audio, sv_rate, cs_label, sv_label: (
                        AvqiResponse(
                            avqi=3.14
                            if cs_audio.shape == (4,) and sv_audio.shape == (4,)
                            else 0.0,
                            cpps=5.0,
                            hnr=10.0,
                            shimmer_local=0.2,
                            shimmer_local_db=0.3,
                            slope=0.4,
                            tilt=0.5,
                            cs_file=cs_label if cs_rate == 16000 else "bad",
                            sv_file=sv_label if sv_rate == 16000 else "bad",
                            success=True,
                        )
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, AvqiResultV2)
    assert response.result.avqi == 3.14
    assert response.result.cs_file.endswith("sample.cs.pcm")


def test_invalid_avqi_host_output_becomes_runtime_failure(tmp_path: Path) -> None:
    """Malformed AVQI host output should be classified as runtime failure."""

    cs_path = tmp_path / "invalid.cs.pcm"
    sv_path = tmp_path / "invalid.sv.pcm"
    _write_pcm_f32le(cs_path, np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
    _write_pcm_f32le(sv_path, np.asarray([0.5, 0.6, 0.7, 0.8], dtype=np.float32))

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-avqi-invalid-1",
            task=InferenceTaskV2.AVQI,
            payload=AvqiRequestV2(
                cs_audio_ref_id="audio-ref-avqi-invalid-cs-1",
                sv_audio_ref_id="audio-ref-avqi-invalid-sv-1",
            ),
            attachments=[
                PreparedAudioRefV2(
                    id="audio-ref-avqi-invalid-cs-1",
                    path=str(cs_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                ),
                PreparedAudioRefV2(
                    id="audio-ref-avqi-invalid-sv-1",
                    path=str(sv_path),
                    encoding=PreparedAudioEncodingV2.PCM_F32LE,
                    channels=1,
                    sample_rate_hz=16000,
                    frame_count=4,
                    byte_offset=0,
                    byte_len=16,
                ),
            ],
        ),
        loads(
            (
                AVQI_LOAD,
                LoadedAvqi(
                    runner=lambda *_args: AvqiResponse(
                        avqi=float("inf"),
                        cpps=5.0,
                        hnr=10.0,
                        shimmer_local=0.2,
                        shimmer_local_db=0.3,
                        slope=0.4,
                        tilt=0.5,
                        cs_file="invalid.cs.pcm",
                        sv_file="invalid.sv.pcm",
                        success=True,
                    )
                ),
            ),
        ),
    )

    _assert_runtime_failure_response(response, "invalid AVQI host output")


def test_routes_morphosyntax_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand morphosyntax requests to the text host."""

    payload_path = tmp_path / "morphosyntax-batch.json"
    _write_json_payload(
        payload_path,
        {
            "items": [
                {
                    "words": ["I", "saw", "it"],
                    "terminator": ".",
                    "special_forms": [[None, None], [None, None], [None, None]],
                    "runs": [3],
                    "lang": "eng",
                }
            ],
            "mwt": {},
        },
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-1",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                MORPHOSYNTAX_LOAD,
                morphosyntax(
                    lambda req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={
                                        "kind": "analyzed",
                                        "raw_sentences": [
                                            [
                                                {
                                                    "id": 1,
                                                    "text": "I",
                                                    "lemma": "I",
                                                    "upos": "PRON",
                                                    "head": 2,
                                                    "deprel": "nsubj",
                                                },
                                                {
                                                    "id": 2,
                                                    "text": "saw",
                                                    "lemma": "see",
                                                    "upos": "VERB",
                                                    "head": 0,
                                                    "deprel": "root",
                                                },
                                                {
                                                    "id": 3,
                                                    "text": "it",
                                                    "lemma": "it",
                                                    "upos": "PRON",
                                                    "head": 2,
                                                    "deprel": "obj",
                                                },
                                            ]
                                        ],
                                        "model": {
                                            "stanza_version": "1.99.0",
                                            "lang": "eng",
                                            "pipeline": "standard",
                                        },
                                        "repairs": [],
                                    }
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, MorphosyntaxResultV2)
    assert isinstance(response.result.items[0], MorphosyntaxAnalyzedItemV2)
    assert response.result.items[0].raw_sentences[0][1]["lemma"] == "see"


def test_routes_morphosyntax_unicode_special_forms_request(tmp_path: Path) -> None:
    """Unicode morphosyntax payloads should preserve special forms through the V2 router."""

    payload_path = tmp_path / "morphosyntax-unicode-batch.json"
    _write_json_payload(
        payload_path,
        {
            "items": [
                {
                    "words": ["我", "食", "緊", "飯"],
                    # CHAT terminators are the ASCII set `talkbank_model::Terminator`
                    # defines; a CJK full stop is not one, and this
                    # fixture asserted a shape Rust cannot send.
                    "terminator": ".",
                    "special_forms": [
                        [None, None],
                        ["食緊", "eat.PROG"],
                        [None, None],
                        [None, None],
                    ],
                    "runs": [4],
                    "lang": "yue",
                }
            ],
            "mwt": {"食緊": ["食", "緊"]},
        },
    )

    captured: dict[str, object] = {}

    def runner(req: BatchInferRequest) -> BatchInferResponse:
        captured["items"] = req.items
        captured["mwt"] = req.mwt
        return BatchInferResponse(
            results=[
                InferResponse.timed(
                    lambda: ItemProduced(
                        result={
                            "kind": "analyzed",
                            "raw_sentences": [
                                [
                                    {
                                        "id": 1,
                                        "text": "我",
                                        "lemma": "我",
                                        "upos": "PRON",
                                        "head": 2,
                                        "deprel": "nsubj",
                                    },
                                    {
                                        "id": 2,
                                        "text": "食緊",
                                        "lemma": "食緊",
                                        "upos": "VERB",
                                        "head": 0,
                                        "deprel": "root",
                                    },
                                    {
                                        "id": 3,
                                        "text": "飯",
                                        "lemma": "飯",
                                        "upos": "NOUN",
                                        "head": 2,
                                        "deprel": "obj",
                                    },
                                ]
                            ],
                            "model": {
                                "stanza_version": "1.99.0",
                                "lang": "yue",
                                "pipeline": "cantonese_pycantonese_pos",
                            },
                            "repairs": [],
                        }
                    )
                )
            ]
        )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-unicode-1",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="yue",
                payload_ref_id="text-ref-morphosyntax-unicode-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-unicode-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (MORPHOSYNTAX_LOAD, morphosyntax(runner)),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, MorphosyntaxResultV2)
    assert response.result.items[0].raw_sentences[0][1]["text"] == "食緊"
    assert isinstance(captured["items"], list)
    assert captured["items"][0]["special_forms"][1] == ["食緊", "eat.PROG"]
    assert captured["mwt"] == {"食緊": ["食", "緊"]}


def test_invalid_morphosyntax_host_item_fails_only_that_item(
    tmp_path: Path,
) -> None:
    """A morphosyntax host item that does not parse fails that item alone."""

    payload_path = tmp_path / "morphosyntax-invalid-batch.json"
    _write_json_payload(
        payload_path,
        {
            "items": [
                {
                    "words": ["hello"],
                    "terminator": ".",
                    "special_forms": [[None, None]],
                    "runs": [1],
                    "lang": "eng",
                }
            ],
            "mwt": {},
        },
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-invalid-1",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-invalid-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-invalid-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                MORPHOSYNTAX_LOAD,
                morphosyntax(
                    lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(result={"raw_sentences": "bad"})
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    _assert_item_failure(response, "invalid morphosyntax host item")


def test_morphosyntax_item_count_mismatch_is_invalid_payload(tmp_path: Path) -> None:
    """A batch whose length disagrees with the request metadata is refused
    before any model runs.

    Pins the Rust control plane's count check (`CountedBatch::load`), which
    replaced `_text_v2.py`'s `_validate_item_count` in the 2026-08-21 port:
    the runner must never be reached with a miscounted batch.
    """

    payload_path = tmp_path / "morphosyntax-batch-miscounted.json"
    item = {
        "words": ["hi"],
        "terminator": ".",
        "special_forms": [[None, None]],
        "runs": [1],
        "lang": "eng",
    }
    _write_json_payload(payload_path, {"items": [item, item], "mwt": {}})

    def _must_not_run(_req: object) -> BatchInferResponse:
        raise AssertionError("the runner must not be called for a miscounted batch")

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-miscount",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-miscount",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-miscount",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (MORPHOSYNTAX_LOAD, morphosyntax(_must_not_run)),
        ),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.INVALID_PAYLOAD
    assert "payload had 2 items, expected 1" in response.outcome.message
    assert response.result is None


def test_malformed_batch_with_no_runner_reports_model_unavailable(
    tmp_path: Path,
) -> None:
    """PRECEDENCE, stated as intended (2026-08-21 port): whether the task
    loaded is decided before the batch's per-item shape.

    The request's load is resolved first, at the Python boundary, and an
    absent load is refused there, before the Rust control plane reads the
    batch; per-item validation lives in the runner adapter, which a worker
    without the load has none of. So a shape-malformed batch on a worker
    whose morphosyntax task never loaded reports model_unavailable. Both facts
    are true of such a request; the ruling here is that a worker that cannot
    run the task says so first.
    """

    payload_path = tmp_path / "morphosyntax-batch-malformed.json"
    _write_json_payload(
        payload_path,
        {"items": [{"words": 7}], "mwt": {}},
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-malformed-no-runner",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-malformed",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-malformed",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert "the morphosyntax load has not completed" in response.outcome.message


def test_corrupt_prepared_batch_artifact_is_attachment_unreadable(
    tmp_path: Path,
) -> None:
    """A frozen batch artifact that is not valid JSON is corrupt STORAGE.

    Adjudicated 2026-08-21: the category is attachment_unreadable, because
    the artifact is a file Rust froze, not part of the request envelope; the
    old Python path's invalid_payload here was an accident of its exception
    ladder, not a decision.
    """

    payload_path = tmp_path / "morphosyntax-batch-corrupt.json"
    payload_path.write_text("{not json", encoding="utf-8")

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-corrupt",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-corrupt",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-corrupt",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        _morphosyntax_that_must_not_run(),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.ATTACHMENT_UNREADABLE
    assert "held invalid JSON" in response.outcome.message


def test_batch_without_items_list_is_invalid_payload(tmp_path: Path) -> None:
    """Valid JSON with no items list is a malformed PAYLOAD, not bad storage."""

    payload_path = tmp_path / "morphosyntax-batch-itemless.json"
    _write_json_payload(payload_path, {"mwt": {}})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-morphosyntax-itemless",
            task=InferenceTaskV2.MORPHOSYNTAX,
            payload=MorphosyntaxRequestV2(
                lang="eng",
                payload_ref_id="text-ref-morphosyntax-itemless",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-morphosyntax-itemless",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        _morphosyntax_that_must_not_run(),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.INVALID_PAYLOAD
    assert "must carry an items list" in response.outcome.message


def test_routes_utseg_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand utseg requests to the text host."""

    seen: list[UtsegInferenceRequest] = []

    def _recording_runner(req: UtsegInferenceRequest) -> BatchInferResponse:
        seen.append(req)
        return BatchInferResponse(
            results=[
                InferResponse.timed(
                    lambda: ItemProduced(
                        result={
                            "kind": "constituency",
                            "trees": ["(ROOT (S hello world))"],
                        }
                    )
                )
            ]
        )

    payload_path = tmp_path / "utseg-batch.json"
    _write_json_payload(
        payload_path,
        {"items": [{"words": ["hello", "world"], "text": "hello world"}]},
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-utseg-1",
            task=InferenceTaskV2.UTSEG,
            payload=UtsegRequestV2(
                lang="eng",
                payload_ref_id="text-ref-utseg-1",
                item_count=1,
                segmenter=UtsegSegmenterV2.STANZA_CONSTITUENCY,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-utseg-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (UTSEG_LOAD, LoadedUtseg(runner=_recording_runner)),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, UtsegResultV2)
    item = response.result.items[0]
    assert item.kind == "constituency"
    assert item.trees == ["(ROOT (S hello world))"]
    # The request's segmenter reaches the runner unchanged, across the Rust
    # control plane: the worker runs the one Rust named.
    assert [(req.lang, req.segmenter) for req in seen] == [
        ("eng", UtsegSegmenterV2.STANZA_CONSTITUENCY)
    ]


def test_routes_utseg_execute_v2_request_with_assignments(tmp_path: Path) -> None:
    """The live V2 router should preserve direct utseg assignments."""

    payload_path = tmp_path / "utseg-batch-assignments.json"
    _write_json_payload(
        payload_path,
        {"items": [{"words": ["hello", "world"], "text": "hello world"}]},
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-utseg-assignments-1",
            task=InferenceTaskV2.UTSEG,
            payload=UtsegRequestV2(
                lang="eng",
                payload_ref_id="text-ref-utseg-assignments-1",
                item_count=1,
                segmenter=UtsegSegmenterV2.STANZA_CONSTITUENCY,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-utseg-assignments-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                UTSEG_LOAD,
                LoadedUtseg(
                    runner=lambda req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={
                                        "kind": "unattributed",
                                        "assignments": [0, 1],
                                    }
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, UtsegResultV2)
    item = response.result.items[0]
    assert item.kind == "unattributed"
    assert item.assignments == [0, 1]


def test_routes_utseg_execute_v2_request_with_boundary_evidence(tmp_path: Path) -> None:
    """The real PyO3 boundary must preserve typed per-word model evidence."""

    payload_path = tmp_path / "utseg-batch-boundary-evidence.json"
    _write_json_payload(
        payload_path,
        {
            "items": [
                {
                    "words": ["hello", "!!!", "world"],
                    "text": "hello !!! world",
                }
            ]
        },
    )
    evidence = {
        "model_id": "talkbank/CHATUtterance-en",
        "model_revision": "0123456789abcdef0123456789abcdef01234567",
        "normalization_revision": "lower-strip-ascii-punctuation-v1",
        "adjacency_policy_revision": "suppress-earlier-adjacent-nonordinary-v1",
        "word_evidence": [
            {
                "kind": "classified",
                "raw_action": "period_boundary",
                "applied_action": "period_boundary",
                "boundary_probability_micros": 812_345,
            },
            {"kind": "normalization_omission"},
            {
                "kind": "classified",
                "raw_action": "ordinary",
                "applied_action": "ordinary",
                "boundary_probability_micros": 123_456,
            },
        ],
    }

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-utseg-boundary-evidence-1",
            task=InferenceTaskV2.UTSEG,
            payload=UtsegRequestV2(
                lang="eng",
                payload_ref_id="text-ref-utseg-boundary-evidence-1",
                item_count=1,
                segmenter=UtsegSegmenterV2.BOUNDARY_MODEL,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-utseg-boundary-evidence-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                UTSEG_LOAD,
                LoadedUtseg(
                    runner=lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={
                                        "kind": "boundary_model",
                                        "assignments": [0, 1, 1],
                                        "boundary_model_evidence": evidence,
                                    }
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, UtsegResultV2)
    item = response.result.items[0]
    assert item.kind == "boundary_model"
    assert item.boundary_model_evidence.model_dump(mode="json") == evidence


def test_invalid_utseg_host_output_fails_its_item(tmp_path: Path) -> None:
    """Malformed utseg host output is that item's failure, not the batch's."""

    payload_path = tmp_path / "utseg-invalid-batch.json"
    _write_json_payload(
        payload_path, {"items": [{"words": ["hello"], "text": "hello"}]}
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-utseg-invalid-1",
            task=InferenceTaskV2.UTSEG,
            payload=UtsegRequestV2(
                lang="eng",
                payload_ref_id="text-ref-utseg-invalid-1",
                item_count=1,
                segmenter=UtsegSegmenterV2.STANZA_CONSTITUENCY,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-utseg-invalid-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                UTSEG_LOAD,
                LoadedUtseg(
                    runner=lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={"kind": "constituency", "trees": [1, 2]}
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    _assert_item_failure(response, "invalid utseg host item")


def test_invalid_utseg_assignment_host_output_fails_its_item(
    tmp_path: Path,
) -> None:
    """Malformed utseg assignments are that item's failure, not the batch's."""

    payload_path = tmp_path / "utseg-invalid-assignments-batch.json"
    _write_json_payload(
        payload_path, {"items": [{"words": ["hello"], "text": "hello"}]}
    )

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-utseg-invalid-assignments-1",
            task=InferenceTaskV2.UTSEG,
            payload=UtsegRequestV2(
                lang="eng",
                payload_ref_id="text-ref-utseg-invalid-assignments-1",
                item_count=1,
                segmenter=UtsegSegmenterV2.STANZA_CONSTITUENCY,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-utseg-invalid-assignments-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                UTSEG_LOAD,
                LoadedUtseg(
                    runner=lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={
                                        "kind": "unattributed",
                                        "assignments": ["bad"],
                                    }
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    _assert_item_failure(response, "invalid utseg host item")


def test_routes_translate_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand translate requests to the text host."""

    seen = []

    def translate_runner(req):
        seen.append(req)
        return BatchInferResponse(
            results=[
                InferResponse.timed(
                    lambda: ItemProduced(
                        result={
                            "kind": "translated",
                            "raw_translation": "hola",
                            "engine": "googletrans-v1",
                        }
                    )
                )
            ]
        )

    payload_path = tmp_path / "translate-batch.json"
    _write_json_payload(payload_path, {"items": [{"text": "hello there"}]})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-translate-1",
            task=InferenceTaskV2.TRANSLATE,
            payload=TranslateRequestV2(
                source_lang="eng",
                target_lang="spa",
                engine=TranslationBackend.GOOGLE,
                payload_ref_id="text-ref-translate-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-translate-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (TRANSLATE_LOAD, LoadedTranslate(runner=translate_runner)),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, TranslationResultV2)
    assert response.result.items[0].raw_translation == "hola"
    assert len(seen) == 1
    assert seen[0].source_lang == "eng"
    assert seen[0].target_lang == "spa"
    assert seen[0].items == ({"text": "hello there"},)


def test_invalid_translate_host_item_fails_only_that_item(tmp_path: Path) -> None:
    """A translate host item that does not parse fails that item alone."""

    payload_path = tmp_path / "translate-invalid-batch.json"
    _write_json_payload(payload_path, {"items": [{"text": "hello there"}]})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-translate-invalid-1",
            task=InferenceTaskV2.TRANSLATE,
            payload=TranslateRequestV2(
                source_lang="eng",
                target_lang="spa",
                engine=TranslationBackend.GOOGLE,
                payload_ref_id="text-ref-translate-invalid-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-translate-invalid-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                TRANSLATE_LOAD,
                LoadedTranslate(
                    runner=lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={"raw_translation": ["hola"]}
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    _assert_item_failure(response, "invalid translate host item")


def test_routes_coref_execute_v2_request(tmp_path: Path) -> None:
    """The live V2 router should hand coref requests to the text host."""

    payload_path = tmp_path / "coref-batch.json"
    _write_json_payload(payload_path, {"items": [{"sentences": [["she"]]}]})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-coref-1",
            task=InferenceTaskV2.COREF,
            payload=CorefRequestV2(
                lang="eng",
                payload_ref_id="text-ref-coref-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-coref-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                COREF_LOAD,
                LoadedCoref(
                    runner=lambda req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(
                                    result={
                                        "kind": "resolved",
                                        "engine": "stanza-1.99.0",
                                        "annotations": [
                                            {
                                                "sentence_idx": 0,
                                                "words": [
                                                    [
                                                        {
                                                            "chain_id": 0,
                                                            "is_start": True,
                                                            "is_end": True,
                                                        }
                                                    ]
                                                ],
                                            }
                                        ],
                                    }
                                )
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, CorefResultV2)
    assert isinstance(response.result.items[0], CorefResolvedItemV2)
    assert response.result.items[0].annotations[0].words[0][0].chain_id == 0


def test_invalid_coref_host_item_fails_only_that_item(tmp_path: Path) -> None:
    """A coref host item that does not parse fails that item alone."""

    payload_path = tmp_path / "coref-invalid-batch.json"
    _write_json_payload(payload_path, {"items": [{"sentences": [["she"]]}]})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-coref-invalid-1",
            task=InferenceTaskV2.COREF,
            payload=CorefRequestV2(
                lang="eng",
                payload_ref_id="text-ref-coref-invalid-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-coref-invalid-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(
            (
                COREF_LOAD,
                LoadedCoref(
                    runner=lambda _req: BatchInferResponse(
                        results=[
                            InferResponse.timed(
                                lambda: ItemProduced(result={"annotations": "bad"})
                            )
                        ]
                    )
                ),
            ),
        ),
    )

    _assert_item_failure(response, "invalid coref host item")


def test_returns_typed_error_for_missing_text_v2_host(tmp_path: Path) -> None:
    """A text task whose load has not completed is refused by name."""

    payload_path = tmp_path / "unsupported-text-batch.json"
    _write_json_payload(payload_path, {"items": [{"text": "hello"}]})

    response = execute_on_loads(
        ExecuteRequestV2(
            request_id="req-execute-v2-unsupported-1",
            task=InferenceTaskV2.TRANSLATE,
            payload=TranslateRequestV2(
                source_lang="eng",
                target_lang="spa",
                engine=TranslationBackend.GOOGLE,
                payload_ref_id="text-ref-unsupported-1",
                item_count=1,
            ),
            attachments=[
                PreparedTextRefV2(
                    id="text-ref-unsupported-1",
                    path=str(payload_path),
                    encoding=PreparedTextEncodingV2.UTF8_JSON,
                    byte_offset=0,
                    byte_len=payload_path.stat().st_size,
                )
            ],
        ),
        loads(),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert response.result is None
    assert "the translate load has not completed" in response.outcome.message


def _word_segmentation_request(runs: list[str], item_count: int) -> ExecuteRequestV2:
    """A word-segmentation request with its runs inline, as Rust builds it."""

    return ExecuteRequestV2(
        request_id="req-execute-v2-word-segmentation-1",
        task=InferenceTaskV2.WORD_SEGMENTATION,
        payload=WordSegmentationRequestV2(
            segmenter=WordSegmenterV2.TAIBUN_TAIWANESE,
            payload_ref_id="inline-ref-word-segmentation-1",
            item_count=item_count,
        ),
        attachments=[
            InlineJsonRefV2(
                id="inline-ref-word-segmentation-1",
                value={"items": runs},
            )
        ],
    )


def _word_segmentation_loads() -> TaskLoadRegistry:
    """The model-free word-segmentation load, as its load records it."""

    return loads((WORD_SEGMENTATION_LOAD, LoadedWordSegmentation(runner=segment_batch)))


def test_routes_word_segmentation_execute_v2_request() -> None:
    """The live V2 router segments with the named segmenter; no model is loaded."""

    response = execute_on_loads(
        _word_segmentation_request(["你食飽未", "臺灣"], item_count=2),
        _word_segmentation_loads(),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, WordSegmentationResultV2)
    assert response.result.segmenter.startswith("taibun@")
    assert response.result.items == [["你", "食飽", "未"], ["臺灣"]]


def test_word_segmentation_item_count_mismatch_is_invalid_payload() -> None:
    """A batch whose run count disagrees with the request is refused before segmenting."""

    response = execute_on_loads(
        _word_segmentation_request(["你食飽未"], item_count=2),
        _word_segmentation_loads(),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code == ProtocolErrorCodeV2.INVALID_PAYLOAD
    assert response.result is None


def _assert_item_failure(response: ExecuteResponseV2, message_fragment: str) -> None:
    """Assert the batch succeeded and its one item carries a parse failure.

    The bridge parses each host item into its tagged V2 type and turns one
    that does not parse into THAT item's ``failed`` outcome, the same
    per-item attribution the server applies, instead of failing the batch.
    """
    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert response.result is not None
    item = response.result.items[0]
    assert item.kind == "failed"
    assert message_fragment in item.error


def _provider_asr_request(backend: AsrBackendV2) -> ExecuteRequestV2:
    """A provider-media ASR request for ``backend``, with its own pin.

    Asks for no speaker separation, which every provider backend accepts, so
    the request is admissible and only the load decides its fate.
    """

    return ExecuteRequestV2(
        request_id=f"req-execute-v2-asr-{backend.value}",
        task=InferenceTaskV2.ASR,
        payload=AsrRequestV2(
            lang="yue",
            backend=backend,
            input=ProviderMediaInputV2(
                media_path="/tmp/provider.wav",
                diarization=NotRequestedDiarizationV2(),
            ),
            models=request_models(backend),
        ),
        attachments=[],
    )


def _asr_runner_must_not_run(_item: object) -> MonologueAsrResponse:
    raise AssertionError("no ASR runner may be called for a refused request")


def test_a_control_plane_asr_load_refuses_an_asr_request_by_name() -> None:
    """A worker whose plan's ASR runs in Rust loaded nothing for ASR, and an
    ASR request reaching it is refused naming that, never run on a guess."""

    response = execute_on_loads(
        _provider_asr_request(AsrBackendV2.HK_TENCENT),
        loads((ASR_LOAD, ControlPlaneAsr())),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert "hosts no ASR engine" in response.outcome.message
    assert "hk_tencent" in response.outcome.message
    assert response.result is None


def test_an_asr_request_for_another_backend_than_the_loaded_one_is_refused() -> None:
    """The Rust executor checks the request's backend against the host's, and
    refuses a mismatch by name before any provider call is spent."""

    response = execute_on_loads(
        _provider_asr_request(AsrBackendV2.HK_ALIYUN),
        loads(
            (
                ASR_LOAD,
                provider_asr(AsrBackendV2.HK_TENCENT, _asr_runner_must_not_run),
            )
        ),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert "this worker loaded the hk_tencent ASR backend" in response.outcome.message
    assert "request asks for hk_aliyun" in response.outcome.message


def test_a_rev_ai_request_is_refused_by_name_even_with_an_asr_host_loaded() -> None:
    """Rev.AI runs in the control plane, so a Rev.AI request reaching a worker
    is refused naming where it runs, whatever ASR host the worker loaded."""

    response = execute_on_loads(
        _provider_asr_request(AsrBackendV2.REVAI),
        loads(
            (
                ASR_LOAD,
                provider_asr(AsrBackendV2.HK_TENCENT, _asr_runner_must_not_run),
            )
        ),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert "Rev.AI is handled directly by the Rust control plane" in (
        response.outcome.message
    )


def test_an_fa_request_for_another_backend_than_the_loaded_one_is_refused(
    tmp_path: Path,
) -> None:
    """A Whisper FA request reaching a worker whose FA load built Wave2Vec is
    refused by name, never aligned by the model it did not ask for."""

    payload_attachment, audio_attachment, payload = _make_fa_request(tmp_path)

    def _must_not_align(_audio: object, _words: object) -> object:
        raise AssertionError("the loaded aligner must not run for another backend")

    response = execute_on_loads(
        prepare_fa_fixture(
            ExecuteRequestV2(
                request_id="req-execute-v2-fa-mismatch",
                task=InferenceTaskV2.FORCED_ALIGNMENT,
                payload=payload,
                attachments=[payload_attachment, audio_attachment],
            )
        ),
        loads((FA_LOAD, word_fa(_must_not_align))),
    )

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is ProtocolErrorCodeV2.MODEL_UNAVAILABLE
    assert "this worker loaded the wave2vec forced-alignment backend" in (
        response.outcome.message
    )
    assert "request asks for whisper" in response.outcome.message
