"""pyannoteAI hosted diarization (Precision-3 by default, Precision-2 selectable).

The Rust control plane supplies normalized mono PCM and names the model through
the request's ``SpeakerBackendV2``. This module renders that PCM as WAV,
uploads it through pyannoteAI's temporary-media endpoint, submits one
diarization job, and returns the completed job's raw output. The request asks
for exclusive diarization because pyannoteAI documents that output as the form
intended for reconciliation with an existing ASR transcript.

A Precision-3 request also asks for ``turnLevelConfidence``: each overlapping
``diarization`` turn then carries a 0-100 confidence per speaker (measured
2026-12-09 on pyannoteAI's public sample: present on ``diarization``, absent
from ``exclusiveDiarization``). The raw output, confidence included, is kept
as speaker evidence. A Precision-2 request is left exactly as it was before
Precision-3 was selectable, so evidence already paid for under it still
replays from the cache.
"""

from __future__ import annotations

import configparser
import io
import json
import logging
import os
import time
import typing
import urllib.error
import urllib.request
import uuid
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from batchalign.inference.provider_retry import (
    Final,
    GiveUp,
    ProviderResponse,
    Retry,
    RetryPolicy,
    parse_retry_after,
)
from batchalign.worker._types_v2 import (
    AtLeastSpeakersV2,
    EstimateSpeakersV2,
    ExactlySpeakersV2,
    SpeakerBackendV2,
    SpeakerCountV2,
)

_RETRY_POLICY = RetryPolicy.pyannote_ai()

L = logging.getLogger("batchalign.worker")

_BASE_URL = "https://api.pyannote.ai"
_TERMINAL_STATUSES = {"succeeded", "failed", "canceled"}


def _emit_progress(stage: str) -> None:
    # The speaker runner callback does not receive the enclosing V2 request id,
    # so it cannot emit a well-formed progress_v2 frame: request progress must
    # name its request (an empty id is refused at the wire), and these markers
    # are not a model load's progress either. Keep them in the worker log until
    # that id is part of the typed callback boundary.
    L.info("pyannoteAI stage: %s", stage)


@dataclass(frozen=True, slots=True)
class PreparedWav:
    """WAV bytes ready for upload, before any remote resource exists."""

    data: bytes

    def open(self) -> io.BytesIO:
        return io.BytesIO(self.data)


@dataclass(frozen=True, slots=True)
class UploadedMedia:
    """A pyannoteAI temporary-media reference created by an upload."""

    media_url: str


@dataclass(frozen=True, slots=True)
class SubmittedDiarizationJob:
    """A remote diarization job that may still be running."""

    job_id: str


@dataclass(frozen=True, slots=True)
class CompletedDiarizationJob:
    """A successfully completed remote job with immutable output."""

    job_id: str
    output: dict[str, Any]
    warning: str | None = None


def resolve_pyannote_ai_api_key(
    env: Mapping[str, str] | None = None,
    *,
    config_path: Path | None = None,
) -> str | None:
    """Resolve a pyannoteAI key without ever logging or returning its source."""

    values = os.environ if env is None else env
    for name in (
        "BATCHALIGN_PYANNOTE_API_KEY",
        "BATCHALIGN_PYANNOTE_KEY",
        "PYANNOTE_API_KEY",
    ):
        value = values.get(name, "").strip()
        if value:
            return value

    from batchalign.config import batchalign_home

    path = config_path or batchalign_home() / ".batchalign.ini"
    parser = configparser.ConfigParser()
    try:
        loaded = parser.read(path)
    except configparser.Error, OSError:
        return None
    if not loaded or not parser.has_section("diarize"):
        return None
    value = parser.get("diarize", "engine.pyannote.key", fallback="").strip()
    return value or None


def render_prepared_wav(audio: np.ndarray, sample_rate_hz: int) -> PreparedWav:
    """Encode normalized mono float PCM as a 16-bit mono WAV."""

    mono = np.asarray(audio, dtype=np.float32)
    clipped = np.clip(mono, -1.0, 1.0)
    pcm16 = (clipped * np.iinfo(np.int16).max).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate_hz)
        handle.writeframes(pcm16.tobytes())
    return PreparedWav(output.getvalue())


def _model_submission(backend: SpeakerBackendV2) -> dict[str, Any]:
    """The diarize-request keys that name the backend's model.

    The one place a backend becomes provider spelling. Precision-3 adds
    ``turnLevelConfidence`` (the API reference allows it on every model; only
    the frame-level scores are Precision-3 only). Precision-2 sends exactly
    what it always has, so its cached evidence keys stay valid.
    """

    match backend:
        case SpeakerBackendV2.PYANNOTE_AI_PRECISION_3:
            return {"model": "precision-3", "turnLevelConfidence": True}
        case SpeakerBackendV2.PYANNOTE_AI_PRECISION_2:
            return {"model": "precision-2"}
        case SpeakerBackendV2.PYANNOTE:
            raise ValueError("local pyannote is not a pyannoteAI model")
        case _:
            typing.assert_never(backend)


class PyannoteAIClient:
    """Small synchronous client for one pyannoteAI diarization job."""

    def __init__(
        self,
        api_key: str,
        *,
        backend: SpeakerBackendV2,
        base_url: str = _BASE_URL,
        poll_interval_s: float = 5.0,
        timeout_s: float = 3600.0,
        http_timeout_s: float = 60.0,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        sleep: Callable[[float], None] = time.sleep,
        progress: Callable[[str], None] = _emit_progress,
    ) -> None:
        if not api_key.strip():
            raise ValueError("pyannoteAI API key must not be empty")
        if poll_interval_s <= 0 or timeout_s <= 0 or http_timeout_s <= 0:
            raise ValueError("pyannoteAI polling and HTTP timeouts must be positive")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._submission = _model_submission(backend)
        self._poll_interval_s = poll_interval_s
        self._timeout_s = timeout_s
        self._http_timeout_s = http_timeout_s
        self._urlopen = urlopen
        self._sleep = sleep
        self._progress = progress

    def upload_wav(self, prepared: PreparedWav) -> UploadedMedia:
        """Transition prepared local audio to uploaded temporary media."""

        self._progress("uploading_pyannote_ai_audio")
        media_url = f"media://batchalign3/{uuid.uuid4().hex}.wav"
        upload = self._request_json(
            "POST", "/v1/media/input", payload={"url": media_url}
        )
        upload_url = upload.get("url")
        if not isinstance(upload_url, str) or not upload_url.startswith("https://"):
            raise RuntimeError("pyannoteAI media endpoint returned no HTTPS upload URL")
        request = urllib.request.Request(
            upload_url,
            data=prepared.data,
            headers={"Content-Type": "application/octet-stream"},
            method="PUT",
        )
        self._open(request, operation="upload media")
        return UploadedMedia(media_url)

    def submit_diarization(
        self,
        uploaded: UploadedMedia,
        speakers: SpeakerCountV2,
    ) -> SubmittedDiarizationJob:
        """Transition uploaded media to a submitted diarization job."""

        self._progress("submitting_pyannote_ai_diarization")
        payload: dict[str, Any] = {
            "url": uploaded.media_url,
            "exclusive": True,
            **self._submission,
        }
        # pyannoteAI's API takes ``numSpeakers`` (exact) or ``minSpeakers`` /
        # ``maxSpeakers`` (bounds), and refuses ``numSpeakers`` beside either
        # bound, so exactly one key is sent, or none for an estimate. The
        # count's 1..255 range was checked when the request was parsed.
        match speakers:
            case EstimateSpeakersV2():
                pass
            case ExactlySpeakersV2(count=count):
                payload["numSpeakers"] = count
            case AtLeastSpeakersV2(count=count):
                payload["minSpeakers"] = count
            case _:
                typing.assert_never(speakers)
        submitted = self._request_json("POST", "/v1/diarize", payload=payload)
        job_id = submitted.get("jobId")
        if not isinstance(job_id, str) or not job_id:
            raise RuntimeError("pyannoteAI diarize endpoint returned no jobId")
        return SubmittedDiarizationJob(job_id)

    def wait_for_completion(
        self, submitted: SubmittedDiarizationJob
    ) -> CompletedDiarizationJob:
        """Transition one submitted job to successful immutable output."""

        self._progress("waiting_for_pyannote_ai_diarization")
        deadline = time.monotonic() + self._timeout_s
        while True:
            job = self._request_json("GET", f"/v1/jobs/{submitted.job_id}")
            status = str(job.get("status", "")).lower()
            if status in _TERMINAL_STATUSES:
                if status != "succeeded":
                    detail = job.get("message") or job.get("error") or status
                    raise RuntimeError(
                        f"pyannoteAI job {submitted.job_id} {status}: {detail}"
                    )
                output = job.get("output")
                if not isinstance(output, dict):
                    raise RuntimeError("pyannoteAI succeeded job has no output")
                warning = job.get("warning") or output.get("warning")
                completed = CompletedDiarizationJob(
                    job_id=submitted.job_id,
                    output=output,
                    warning=str(warning) if warning else None,
                )
                self._progress("pyannote_ai_diarization_complete")
                return completed
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"pyannoteAI job {submitted.job_id} timed out")
            self._sleep(min(self._poll_interval_s, remaining))

    def diarize_wav(
        self,
        prepared: PreparedWav,
        speakers: SpeakerCountV2,
    ) -> CompletedDiarizationJob:
        """Compose the three explicit lifecycle transitions."""

        uploaded = self.upload_wav(prepared)
        submitted = self.submit_diarization(uploaded, speakers)
        return self.wait_for_completion(submitted)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self._base_url}{path}",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "batchalign3/pyannote-ai",
            },
            method=method,
        )
        raw = self._open(request, operation=f"{method} {path}")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"pyannoteAI {method} {path} returned invalid JSON"
            ) from error
        if not isinstance(parsed, dict):
            raise RuntimeError(f"pyannoteAI {method} {path} returned invalid data")
        return parsed

    def _open(self, request: urllib.request.Request, *, operation: str) -> bytes:
        """One request, retried on 429 by the shared provider policy."""
        state = _RETRY_POLICY.start()
        while True:
            try:
                with self._urlopen(request, timeout=self._http_timeout_s) as response:
                    return bytes(response.read())
            except urllib.error.HTTPError as error:
                headers = error.headers or {}
                observed = ProviderResponse(
                    status=int(error.code),
                    retry_after_s=parse_retry_after(headers.get("Retry-After")),
                )
                decision = _RETRY_POLICY.decide(observed, state)
                match decision:
                    case Retry(delay_s=delay_s, next_state=next_state):
                        self._sleep(delay_s)
                        state = next_state
                    case GiveUp(why=Final()):
                        detail = _http_error_detail(error)
                        raise RuntimeError(
                            f"pyannoteAI {operation} failed (HTTP {error.code}): {detail}"
                        ) from error
                    case GiveUp() as give_up:
                        raise RuntimeError(
                            f"pyannoteAI {operation} failed: {give_up}"
                        ) from error
                    case _:
                        typing.assert_never(decision)
            except (urllib.error.URLError, TimeoutError) as error:
                raise RuntimeError(f"pyannoteAI {operation} failed: {error}") from error


def infer_pyannote_ai(
    audio: np.ndarray,
    sample_rate_hz: int,
    speakers: SpeakerCountV2,
    backend: SpeakerBackendV2,
) -> CompletedDiarizationJob:
    """Return completed provider evidence without discarding its raw output."""

    api_key = resolve_pyannote_ai_api_key()
    if api_key is None:
        raise RuntimeError(
            "pyannoteAI has no API key configured; set PYANNOTE_API_KEY or "
            "BATCHALIGN_PYANNOTE_API_KEY, or add engine.pyannote.key to the "
            "[diarize] section of ~/.batchalign.ini"
        )
    return PyannoteAIClient(api_key, backend=backend).diarize_wav(
        render_prepared_wav(audio, sample_rate_hz), speakers
    )


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read().decode("utf-8", errors="replace")
    except OSError:
        return str(error.reason)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body[:500] or str(error.reason)
    if isinstance(payload, dict):
        message = payload.get("message") or payload.get("error")
        if message:
            return str(message)
    return body[:500] or str(error.reason)
