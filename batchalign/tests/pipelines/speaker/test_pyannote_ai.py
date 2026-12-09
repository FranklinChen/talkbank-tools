"""Contract tests for the typed pyannoteAI diarization lifecycle."""

from __future__ import annotations

import email.message
import json
import urllib.error
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from batchalign.inference.pyannote_ai import (
    CompletedDiarizationJob,
    PreparedWav,
    PyannoteAIClient,
    SubmittedDiarizationJob,
    UploadedMedia,
    render_prepared_wav,
    resolve_pyannote_ai_api_key,
)
from batchalign.worker._types_v2 import (
    AtLeastSpeakersV2,
    EstimateSpeakersV2,
    ExactlySpeakersV2,
    SpeakerBackendV2,
    SpeakerCountV2,
)


@dataclass
class _Response:
    payload: bytes

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


class _RecordedOpener:
    def __init__(self, responses: list[dict[str, Any] | bytes]) -> None:
        self.responses = list(responses)
        self.requests: list[Any] = []

    def __call__(self, request, *, timeout: float):
        self.requests.append((request, timeout))
        response = self.responses.pop(0)
        payload = (
            response if isinstance(response, bytes) else json.dumps(response).encode()
        )
        return _Response(payload)


def test_render_prepared_wav_returns_a_typed_valid_mono_wav() -> None:
    prepared = render_prepared_wav(
        np.asarray([-1.0, 0.0, 1.0], dtype=np.float32), 16000
    )

    assert isinstance(prepared, PreparedWav)
    with wave.open(prepared.open(), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.getnframes() == 3


def test_client_transitions_through_upload_submit_and_completion_typestates() -> None:
    """Guards: A diarization uploads the WAV, submits Precision-3 with exclusive output, turn-level confidence and the count, polls at the configured interval until success, reports each phase as progress, and returns the provider's output unchanged.
    Kind: wire
    Not a type: The request order, the JSON the provider reads and its job statuses are pyannoteAI's HTTP API; only a recorded exchange shows the client follows it.
    State: A recorded opener replays five provider replies in memory and records the requests; sleeps and progress go to lists. No network.
    Concurrency: None.
    """

    opener = _RecordedOpener(
        [
            {"url": "https://upload.example/audio"},
            b"",
            {"jobId": "job-1", "status": "created"},
            {"jobId": "job-1", "status": "running"},
            {
                "jobId": "job-1",
                "status": "succeeded",
                "output": {
                    "diarization": [{"speaker": "OVERLAP", "start": 0.0, "end": 2.0}],
                    "exclusiveDiarization": [
                        {"speaker": "SPEAKER_01", "start": 1.0, "end": 2.0},
                        {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0},
                    ],
                },
            },
        ]
    )
    sleeps: list[float] = []
    progress: list[str] = []
    client = PyannoteAIClient(
        "secret",
        backend=SpeakerBackendV2.PYANNOTE_AI_PRECISION_3,
        base_url="https://api.example",
        poll_interval_s=0.25,
        urlopen=opener,
        sleep=sleeps.append,
        progress=progress.append,
    )
    prepared = render_prepared_wav(np.asarray([0.0], dtype=np.float32), 16000)

    uploaded = client.upload_wav(prepared)
    assert isinstance(uploaded, UploadedMedia)
    submitted = client.submit_diarization(uploaded, ExactlySpeakersV2(count=2))
    assert isinstance(submitted, SubmittedDiarizationJob)
    completed = client.wait_for_completion(submitted)
    assert isinstance(completed, CompletedDiarizationJob)

    assert completed.output["exclusiveDiarization"] == [
        {"speaker": "SPEAKER_01", "start": 1.0, "end": 2.0},
        {"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0},
    ]
    assert sleeps == [0.25]
    assert progress == [
        "uploading_pyannote_ai_audio",
        "submitting_pyannote_ai_diarization",
        "waiting_for_pyannote_ai_diarization",
        "pyannote_ai_diarization_complete",
    ]

    submit_request = opener.requests[2][0]
    assert json.loads(submit_request.data) == {
        "url": uploaded.media_url,
        "model": "precision-3",
        "turnLevelConfidence": True,
        "exclusive": True,
        "numSpeakers": 2,
    }


def _submitted_payload(
    speakers: SpeakerCountV2,
    backend: SpeakerBackendV2 = SpeakerBackendV2.PYANNOTE_AI_PRECISION_3,
) -> dict[str, Any]:
    """The JSON body pyannoteAI's diarize endpoint receives for one request."""
    opener = _RecordedOpener([{"jobId": "job-1", "status": "created"}])
    client = PyannoteAIClient(
        "secret", backend=backend, base_url="https://api.example", urlopen=opener
    )
    client.submit_diarization(UploadedMedia("media://audio"), speakers)
    return json.loads(opener.requests[0][0].data)


def test_each_speaker_count_kind_reaches_pyannote_ai_as_its_own_parameter() -> None:
    """Guards: An estimate sends no count, an exact count sends numSpeakers alone, and a lower bound sends minSpeakers alone.
    Kind: wire
    Not a type: The provider's JSON parameter names and its refusal of numSpeakers beside a bound are external API facts; the typed count cannot say which key the provider reads.
    State: A recorded opener captures one submit request in memory; no network.
    Concurrency: None.
    """

    def count_keys(speakers: SpeakerCountV2) -> dict[str, Any]:
        payload = _submitted_payload(speakers)
        return {
            key: value
            for key, value in payload.items()
            if key in {"numSpeakers", "minSpeakers", "maxSpeakers"}
        }

    assert count_keys(EstimateSpeakersV2()) == {}
    assert count_keys(ExactlySpeakersV2(count=2)) == {"numSpeakers": 2}
    assert count_keys(AtLeastSpeakersV2(count=3)) == {"minSpeakers": 3}


def test_each_pyannote_ai_model_sends_its_own_request_and_precision_2_sends_what_it_always_has() -> (
    None
):
    """Guards: Precision-3 is requested as "precision-3" with turnLevelConfidence, and Precision-2 as exactly the body sent before Precision-3 was selectable (url, model, exclusive, count), so its cached paid evidence keys still answer.
    Kind: wire
    Not a type: The model spellings and the confidence flag are pyannoteAI's API; that the Precision-2 body is unchanged is a fact about bytes already keyed in the evidence cache.
    State: none
    Concurrency: none
    """

    two = ExactlySpeakersV2(count=2)
    assert _submitted_payload(two, SpeakerBackendV2.PYANNOTE_AI_PRECISION_3) == {
        "url": "media://audio",
        "model": "precision-3",
        "turnLevelConfidence": True,
        "exclusive": True,
        "numSpeakers": 2,
    }
    assert _submitted_payload(two, SpeakerBackendV2.PYANNOTE_AI_PRECISION_2) == {
        "url": "media://audio",
        "model": "precision-2",
        "exclusive": True,
        "numSpeakers": 2,
    }


def test_api_key_resolution_prefers_environment_then_compatible_config(
    tmp_path: Path,
) -> None:
    config = tmp_path / "batchalign.ini"
    config.write_text("[diarize]\nengine.pyannote.key = from-config\n")

    assert (
        resolve_pyannote_ai_api_key(
            {"PYANNOTE_API_KEY": " from-environment "}, config_path=config
        )
        == "from-environment"
    )
    assert resolve_pyannote_ai_api_key({}, config_path=config) == "from-config"


class _ThrottlingOpener:
    """Answers the first calls with the given HTTP errors, then succeeds."""

    def __init__(self, errors: list[tuple[int, str | None]], then: bytes) -> None:
        self.errors = list(errors)
        self.then = then

    def __call__(self, request, *, timeout: float):
        if self.errors:
            status, retry_after = self.errors.pop(0)
            headers = email.message.Message()
            if retry_after is not None:
                headers["Retry-After"] = retry_after
            raise urllib.error.HTTPError(
                "https://api.example/x", status, "throttled", headers, None
            )
        return _Response(self.then)


def _client_with(opener: _ThrottlingOpener, sleeps: list[float]) -> PyannoteAIClient:
    return PyannoteAIClient(
        "secret",
        backend=SpeakerBackendV2.PYANNOTE_AI_PRECISION_3,
        base_url="https://api.example",
        urlopen=opener,
        sleep=sleeps.append,
        progress=lambda _stage: None,
    )


def test_a_rate_limit_is_retried_by_the_shared_policy_with_a_one_second_floor() -> None:
    sleeps: list[float] = []
    opener = _ThrottlingOpener(
        [(429, "2"), (429, "0.2")], json.dumps({"ok": True}).encode()
    )
    client = _client_with(opener, sleeps)
    assert client._request_json("GET", "/probe") == {"ok": True}
    assert sleeps == [2.0, 1.0]


def test_a_non_retryable_error_fails_at_once_with_its_detail() -> None:
    sleeps: list[float] = []
    opener = _ThrottlingOpener([(500, None)], b"{}")
    client = _client_with(opener, sleeps)
    try:
        client._request_json("GET", "/probe")
    except RuntimeError as error:
        assert "HTTP 500" in str(error)
    else:
        raise AssertionError("a 500 must fail the request")
    assert sleeps == []


def test_the_fourth_rate_limit_gives_up_naming_the_exhaustion() -> None:
    sleeps: list[float] = []
    opener = _ThrottlingOpener([(429, None)] * 4, b"{}")
    client = _client_with(opener, sleeps)
    try:
        client._request_json("GET", "/probe")
    except RuntimeError as error:
        assert "after 3 retries" in str(error)
    else:
        raise AssertionError("the fourth 429 must give up")
    assert sleeps == [1.0, 1.0, 1.0]
