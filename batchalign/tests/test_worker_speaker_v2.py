"""Focused tests for the live worker-protocol V2 speaker executor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from batchalign.inference.speaker import (
    LocalPyannoteSpeakerEvidence,
    PyannoteAISpeakerEvidence,
    SpeakerResponse,
    SpeakerSegment,
)
from batchalign.tests._loaded_hosts import TEST_LOCAL_SPEAKER_GRAPH, diarization
from batchalign.worker._speaker_v2 import execute_speaker_request_v2
from batchalign.worker._types_v2 import (
    AtLeastSpeakersV2,
    EstimateSpeakersV2,
    ExactlySpeakersV2,
    ExecuteErrorV2,
    ExecuteRequestV2,
    ExecuteSuccessV2,
    InferenceTaskV2,
    LocalPyannoteSpeakerEvidenceV2,
    PreparedAudioEncodingV2,
    PreparedAudioRefV2,
    ProtocolErrorCodeV2,
    SpeakerBackendV2,
    SpeakerCountV2,
    SpeakerPreparedAudioInputV2,
    SpeakerRequestV2,
    SpeakerResultV2,
    SpeakerRuntimeV2,
)


def _write_pcm_f32le(path: Path, samples: np.ndarray) -> None:
    """Write little-endian float32 PCM speaker fixture data to disk."""

    path.write_bytes(samples.astype("<f4").tobytes())


def _pyannote_response(segments: list[SpeakerSegment] | None = None) -> SpeakerResponse:
    """Build evidence which can only satisfy a local pyannote request."""

    return SpeakerResponse(
        evidence=LocalPyannoteSpeakerEvidence(
            loaded_graph=TEST_LOCAL_SPEAKER_GRAPH, segments=segments or []
        )
    )


def _pyannote_ai_response() -> SpeakerResponse:
    """Build evidence which can only satisfy a pyannoteAI request."""

    return SpeakerResponse(
        evidence=PyannoteAISpeakerEvidence(
            job_id="job-paid-0",
            output={"exclusiveDiarization": []},
        )
    )


# Test state speaker-attachment: one prepared-audio attachment written by
# `_make_request` under the test's temporary directory, because the native
# executor decodes a speaker request's audio from a file reference.
# Test concurrency private-tmp: each test writes only under its own pytest
# `tmp_path`, so parallel tests share no file.

# The count a request carries when a test is not about the count.
_TWO_SPEAKERS = ExactlySpeakersV2(count=2)


def _make_request(
    tmp_path: Path,
    *,
    backend: SpeakerBackendV2 = SpeakerBackendV2.PYANNOTE,
    speakers: SpeakerCountV2 = _TWO_SPEAKERS,
    channels: int = 1,
    byte_len: int | None = None,
) -> ExecuteRequestV2:
    """Create one live V2 speaker request with prepared audio."""

    frame_count = 4
    sample_count = frame_count * channels
    audio_path = tmp_path / "speaker-audio.pcm"
    _write_pcm_f32le(
        audio_path,
        np.asarray(
            [float(i) / 10.0 for i in range(1, sample_count + 1)], dtype=np.float32
        ),
    )
    if byte_len is None:
        byte_len = sample_count * 4

    return ExecuteRequestV2(
        request_id="req-speaker-v2-1",
        task=InferenceTaskV2.SPEAKER,
        payload=SpeakerRequestV2(
            backend=backend,
            input=SpeakerPreparedAudioInputV2(audio_ref_id="audio-ref-speaker-1"),
            speakers=speakers,
        ),
        attachments=[
            PreparedAudioRefV2(
                id="audio-ref-speaker-1",
                path=str(audio_path),
                encoding=PreparedAudioEncodingV2.PCM_F32LE,
                channels=channels,
                sample_rate_hz=16000,
                frame_count=frame_count,
                byte_offset=0,
                byte_len=byte_len,
            )
        ],
    )


def _assert_error_response(
    response,
    code: ProtocolErrorCodeV2,
    message_fragment: str | None = None,
) -> None:
    """Assert one typed speaker error response."""

    assert isinstance(response.outcome, ExecuteErrorV2)
    assert response.outcome.code is code
    if message_fragment is not None:
        assert message_fragment in response.outcome.message
    assert response.result is None


def test_execute_speaker_request_v2_returns_typed_segments(tmp_path: Path) -> None:
    """Guards: Local speaker segments and their loaded model graph survive the real Python and Rust execute boundary.
    Kind: wire
    Not a type: The native extension can silently discard additive evidence from a typed Python host.
    State: Real PCM and the native extension use a typed synthetic model host.
    Concurrency: Private PCM file and in-process fake host.
    """

    response = execute_speaker_request_v2(
        _make_request(tmp_path),
        diarization(
            lambda audio, sample_rate_hz, speakers, _backend: _pyannote_response(
                [
                    SpeakerSegment(
                        start_ms=10,
                        end_ms=25,
                        speaker=f"SPEAKER_{speakers.count}_{sample_rate_hz}_{audio.shape[0]}",
                    )
                ]
            )
        ),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert isinstance(response.result, SpeakerResultV2)
    assert isinstance(response.result.evidence, LocalPyannoteSpeakerEvidenceV2)
    assert response.result.evidence.loaded_graph == TEST_LOCAL_SPEAKER_GRAPH
    assert response.result.evidence.segments[0].speaker == "SPEAKER_2_16000_4"
    assert response.result.evidence.segments[0].start_ms == 10


@pytest.mark.parametrize(
    "speakers",
    [
        EstimateSpeakersV2(),
        ExactlySpeakersV2(count=2),
        AtLeastSpeakersV2(count=3),
    ],
)
def test_execute_speaker_request_v2_delivers_each_count_kind_as_itself(
    tmp_path: Path, speakers: SpeakerCountV2
) -> None:
    """Guards: An estimate, an exact count and a lower bound each reach the runner as that same kind and number after crossing the native executor.
    Kind: wire
    Not a type: The count crosses Rust serialization and a Python adapter; the types on each side cannot see that the other side's tags and numbers survive the crossing.
    State: Real PCM and the native extension call an in-process runner that records its argument.
    Concurrency: Private PCM file per parameter.
    """
    # History: this was ``..._preserves_an_unspecified_speaker_count``. An
    # absent count once collapsed to two at this boundary (``.unwrap_or(2)``),
    # so "estimate" was unreachable; the count is now a required tagged
    # value, and the hazard left is a kind or number changing in transit.

    captured: list[SpeakerCountV2] = []

    def runner(audio, sample_rate_hz, received, backend):
        captured.append(received)
        return _pyannote_response()

    response = execute_speaker_request_v2(
        _make_request(tmp_path, speakers=speakers),
        diarization(runner),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert captured == [speakers]


def test_execute_speaker_request_v2_routes_pyannote_ai_backend(tmp_path: Path) -> None:
    """A pyannoteAI request runs on the hosted diarization host its load built.

    Guards: A pyannoteAI speaker request runs on the hosted runner with the decoded audio, its sample rate, the count and the backend naming its model, and its evidence keeps the provider's job id.
    Kind: contract
    Not a type: The backend selects a host at run time from the loads the worker built; that routing and the decoded attachment are only seen by executing a request.
    State: [speaker-attachment] The hosted runner is a double that records its arguments.
    Concurrency: [private-tmp]
    """

    called: list[str] = []

    def cloud_runner(audio, sample_rate_hz, speakers, backend):
        called.append(
            f"cloud:{audio.shape[0]}:{sample_rate_hz}:{speakers.count}:{backend.value}"
        )
        return SpeakerResponse(
            evidence=PyannoteAISpeakerEvidence(
                job_id="job-paid-1",
                output={
                    "exclusiveDiarization": [
                        {"start": 0.0, "end": 0.01, "speaker": "SPEAKER_00"}
                    ]
                },
            )
        )

    response = execute_speaker_request_v2(
        _make_request(tmp_path, backend=SpeakerBackendV2.PYANNOTE_AI_PRECISION_2),
        diarization(cloud_runner, SpeakerRuntimeV2.PYANNOTE_AI),
    )

    assert isinstance(response.outcome, ExecuteSuccessV2)
    assert called == ["cloud:4:16000:2:pyannote_ai_precision_2"]
    assert response.result is not None
    assert response.result.evidence.kind == "pyannote_ai"
    assert response.result.evidence.job_id == "job-paid-1"


def test_execute_speaker_request_v2_rejects_backend_evidence_mismatch(
    tmp_path: Path,
) -> None:
    """A local pyannote request cannot be satisfied by pyannoteAI provenance.

    Guards: A host that answers a local pyannote request with pyannoteAI evidence is refused as a runtime failure naming the runtime mismatch, so hosted output is never admitted as local.
    Kind: boundary
    Not a type: The host is a Python callable whose return value is only typed after the native executor parses it; which evidence kind came back is seen only at that parse.
    State: [speaker-attachment] The host is a double that returns hosted evidence.
    Concurrency: [private-tmp]
    """

    response = execute_speaker_request_v2(
        _make_request(tmp_path, backend=SpeakerBackendV2.PYANNOTE),
        diarization(lambda *_args: _pyannote_ai_response()),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.RUNTIME_FAILURE,
        "evidence does not match requested runtime",
    )


def test_execute_speaker_request_v2_rejects_wrong_task() -> None:
    """A task/payload mismatch fails with a typed protocol error.

    Policy change (2026-08-21): the agreement check moved from each executor
    into the shared Rust control plane, so the diagnostic is now the control
    plane's single wording ("declared task ... does not match payload task
    ...") rather than the speaker executor's old "expected speaker task"
    message. The wire code is unchanged (INVALID_PAYLOAD).

    Guards: A request whose declared task disagrees with its payload's task is refused as INVALID_PAYLOAD by the shared control-plane check before any executor runs.
    Kind: contract
    Not a type: `ExecuteRequestV2` carries the task twice, as `task` and as the payload's kind; deriving one from the other is an owed wire change, and until then the agreement is this check.
    State: none
    Concurrency: none
    """

    response = execute_speaker_request_v2(
        ExecuteRequestV2(
            request_id="req-speaker-v2-wrong-task",
            task=InferenceTaskV2.ASR,
            payload=SpeakerRequestV2(
                backend=SpeakerBackendV2.PYANNOTE,
                input=SpeakerPreparedAudioInputV2(audio_ref_id="audio-ref-speaker-2"),
                speakers=ExactlySpeakersV2(count=2),
            ),
            attachments=[],
        ),
        diarization(lambda *_args: _pyannote_response()),
    )

    _assert_error_response(
        response, ProtocolErrorCodeV2.INVALID_PAYLOAD, "does not match payload task"
    )


def test_speaker_provider_media_requests_fail_schema_validation() -> None:
    """Legacy speaker provider-media requests should be rejected at the schema boundary."""

    with pytest.raises(ValidationError):
        ExecuteRequestV2.model_validate(
            {
                "request_id": "req-speaker-v2-legacy",
                "task": "speaker",
                "payload": {
                    "kind": "speaker",
                    "backend": "pyannote",
                    "input": {
                        "kind": "provider_media",
                        "media_path": "/tmp/meeting.wav",
                    },
                },
                "attachments": [],
            }
        )


def test_missing_speaker_attachment_returns_typed_error(tmp_path: Path) -> None:
    """Missing prepared audio should become a typed protocol error."""

    request = _make_request(tmp_path)
    request.attachments = []

    response = execute_speaker_request_v2(
        request,
        diarization(lambda *_args: _pyannote_response()),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.MISSING_ATTACHMENT,
        "missing worker protocol V2 attachment",
    )


def test_multichannel_speaker_audio_is_rejected(tmp_path: Path) -> None:
    """The live speaker path should reject multi-channel prepared audio explicitly."""

    response = execute_speaker_request_v2(
        _make_request(tmp_path, channels=2, byte_len=32),
        diarization(lambda *_args: _pyannote_response()),
    )

    _assert_error_response(
        response, ProtocolErrorCodeV2.INVALID_PAYLOAD, "mono prepared audio"
    )


def test_malformed_speaker_audio_returns_attachment_unreadable(tmp_path: Path) -> None:
    """Truncated prepared audio should map to ATTACHMENT_UNREADABLE."""

    response = execute_speaker_request_v2(
        _make_request(tmp_path, byte_len=15),
        diarization(lambda *_args: _pyannote_response()),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.ATTACHMENT_UNREADABLE,
        "has 15 bytes, expected 16",
    )


def test_a_request_for_another_backend_than_the_loaded_one_is_refused(
    tmp_path: Path,
) -> None:
    """The executor reads the backend from the host it is handed: a pyannoteAI
    request handed the local pyannote host is refused by name, and the local
    runner never runs (a paid call is not silently replaced by a local one).

    Guards: A Precision-3 request given the local pyannote host is refused as MODEL_UNAVAILABLE, naming both runtimes, before the host's runner is called.
    Kind: boundary
    Not a type: Which host a worker loaded is Python state read by the native executor at call time; the mismatch exists only between a live request and a loaded object.
    State: [speaker-attachment] The runner is a double that fails the test if called.
    Concurrency: [private-tmp]
    """

    def must_not_run(*_args):
        raise AssertionError("the loaded runner serves a different backend")

    response = execute_speaker_request_v2(
        _make_request(tmp_path, backend=SpeakerBackendV2.PYANNOTE_AI_PRECISION_3),
        diarization(must_not_run, SpeakerRuntimeV2.PYANNOTE),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.MODEL_UNAVAILABLE,
        "this worker loaded the pyannote speaker backend, and the request asks for "
        "pyannote_ai",
    )


def test_speaker_runtime_failures_are_typed(tmp_path: Path) -> None:
    """Unexpected speaker host failures should surface as runtime failures."""

    def boom(*_args):
        raise RuntimeError("speaker host exploded")

    response = execute_speaker_request_v2(
        _make_request(tmp_path),
        diarization(boom),
    )

    _assert_error_response(
        response, ProtocolErrorCodeV2.RUNTIME_FAILURE, "speaker host exploded"
    )


def test_invalid_numeric_attachment_becomes_invalid_payload_even_if_validation_is_bypassed(
    tmp_path: Path,
) -> None:
    """Rust should still reject bad prepared-audio numerics if a caller bypasses Pydantic."""

    request = _make_request(tmp_path)
    raw_attachment = request.attachments[0].model_dump()
    raw_attachment["sample_rate_hz"] = 0
    bad_attachment = PreparedAudioRefV2.model_construct(**raw_attachment)
    bad_request = ExecuteRequestV2.model_construct(
        request_id=request.request_id,
        task=request.task,
        payload=request.payload,
        attachments=[bad_attachment],
    )

    response = execute_speaker_request_v2(
        bad_request,
        diarization(lambda *_args: _pyannote_response()),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.INVALID_PAYLOAD,
        "positive sample_rate_hz",
    )


def test_invalid_speaker_host_output_becomes_runtime_failure(tmp_path: Path) -> None:
    """Malformed speaker host output should be classified as runtime failure."""

    response = execute_speaker_request_v2(
        _make_request(tmp_path),
        diarization(
            lambda *_args: _pyannote_response(
                [
                    SpeakerSegment(
                        start_ms=1200,
                        end_ms=200,
                        speaker="SPEAKER_BAD",
                    )
                ]
            )
        ),
    )

    _assert_error_response(
        response,
        ProtocolErrorCodeV2.RUNTIME_FAILURE,
        "invalid speaker host output",
    )
