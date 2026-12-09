"""Speaker diarization inference: prepared audio -> raw speaker segments.

This module is the thinnest Python seam for diarization runtimes. The ownership
split is:

- Rust chooses when speaker diarization should run and which backend to use.
- Rust prepares audio and sends it via worker protocol V2.
- Python opens the model runtime and returns raw timestamped speaker segments.
- Rust owns any higher-level document semantics or workflow policy above this
  boundary.

Production entry points, one per backend: ``infer_pyannote_ai_prepared_audio``
(hosted, loads nothing) and ``infer_local_pyannote_prepared_audio``, which
takes the pipeline the worker's speaker task load built.
"""

from __future__ import annotations

import logging
import typing
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias

import numpy as np
from pydantic import BaseModel, Field

from batchalign.inference._domain_types import (
    SpeakerId,
    TimestampMs,
)
from batchalign.inference._speaker_model_evidence import SpeakerLoadedModelGraph
from batchalign.worker._types_v2 import (
    AtLeastSpeakersV2,
    EstimateSpeakersV2,
    ExactlySpeakersV2,
    SpeakerBackendV2,
    SpeakerCountV2,
)

if TYPE_CHECKING:
    from batchalign.inference.pyannote_local import LoadedPyannotePipeline

L = logging.getLogger("batchalign.worker")


def infer_pyannote_ai_prepared_audio(
    audio: np.ndarray,
    sample_rate_hz: int,
    speakers: SpeakerCountV2,
    backend: SpeakerBackendV2,
) -> SpeakerResponse:
    """Diarize one prepared-audio item on pyannoteAI, a hosted API.

    An estimate sends no count, which the CLI defines as auto-detect (ruled
    by the operator, 2026-08-21); an exact count forces that count; a lower
    bound is sent as pyannoteAI's ``minSpeakers``. ``backend`` names the
    model.
    """

    from batchalign.inference.pyannote_ai import infer_pyannote_ai

    completed = infer_pyannote_ai(audio, sample_rate_hz, speakers, backend)
    if completed.warning:
        L.warning("pyannoteAI warning: %s", completed.warning)
    return SpeakerResponse(
        evidence=PyannoteAISpeakerEvidence(
            job_id=completed.job_id,
            output=completed.output,
            warning=completed.warning,
        )
    )


def infer_local_pyannote_prepared_audio(
    audio: np.ndarray,
    sample_rate_hz: int,
    speakers: SpeakerCountV2,
    backend: SpeakerBackendV2,
    *,
    pipeline: LoadedPyannotePipeline,
) -> SpeakerResponse:
    """Diarize one prepared-audio item on the pipeline the speaker task loaded.

    The executor admitted the request by runtime, so ``backend`` is the local
    one; a hosted backend here is a routing defect and is refused, never run
    locally in place of a paid model.
    """

    match backend:
        case SpeakerBackendV2.PYANNOTE:
            pass
        case (
            SpeakerBackendV2.PYANNOTE_AI_PRECISION_3
            | SpeakerBackendV2.PYANNOTE_AI_PRECISION_2
        ):
            raise ValueError(f"the local pyannote host was asked for {backend.value}")
        case _:
            typing.assert_never(backend)
    return SpeakerResponse(
        evidence=LocalPyannoteSpeakerEvidence(
            segments=infer_pyannote_speaker_prepared_audio(
                audio, sample_rate_hz, speakers, pipeline=pipeline
            ),
            loaded_graph=pipeline.loaded_graph,
        )
    )


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class SpeakerSegment(BaseModel):
    """A single speaker segment."""

    start_ms: TimestampMs
    end_ms: TimestampMs
    speaker: SpeakerId


class PyannoteAISpeakerEvidence(BaseModel):
    """Completed paid cloud job retained before local normalization."""

    kind: Literal["pyannote_ai"] = "pyannote_ai"
    job_id: str = Field(min_length=1)
    output: dict[str, Any]
    warning: str | None = None


class LocalPyannoteSpeakerEvidence(BaseModel):
    """Segments emitted by the local pyannote runtime."""

    kind: Literal["pyannote"] = "pyannote"
    segments: list[SpeakerSegment]
    loaded_graph: SpeakerLoadedModelGraph


SpeakerEvidence: TypeAlias = Annotated[
    PyannoteAISpeakerEvidence | LocalPyannoteSpeakerEvidence,
    Field(discriminator="kind"),
]


class SpeakerResponse(BaseModel):
    """Backend-specific speaker inference evidence."""

    evidence: SpeakerEvidence


def _pyannote_count_arguments(speakers: SpeakerCountV2) -> dict[str, int]:
    """The keyword pyannote's ``SpeakerDiarization.apply`` takes for a count:
    none for an estimate, ``num_speakers`` for an exact count,
    ``min_speakers`` for a lower bound."""

    match speakers:
        case EstimateSpeakersV2():
            return {}
        case ExactlySpeakersV2(count=count):
            return {"num_speakers": count}
        case AtLeastSpeakersV2(count=count):
            return {"min_speakers": count}
        case _:
            typing.assert_never(speakers)


def infer_pyannote_speaker_prepared_audio(
    audio: np.ndarray,
    sample_rate_hz: int,
    speakers: SpeakerCountV2,
    *,
    pipeline: LoadedPyannotePipeline,
) -> list[SpeakerSegment]:
    """Run Pyannote diarization on Rust-prepared mono PCM audio."""
    import torch

    waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
    pipe: Any = pipeline.pipeline
    result = pipe(
        {"waveform": waveform, "sample_rate": sample_rate_hz},
        **_pyannote_count_arguments(speakers),
    )

    segments: list[SpeakerSegment] = []
    for turn, speaker in _iter_pyannote_turns_and_speakers(result):
        segments.append(
            SpeakerSegment(
                start_ms=int(turn.start * 1000),
                end_ms=int(turn.end * 1000),
                speaker=f"SPEAKER_{speaker.split('_')[-1] if '_' in speaker else speaker}",
            )
        )
    return segments


def _iter_pyannote_turns_and_speakers(result: object):
    """Yield `(turn, speaker)` pairs across supported pyannote output shapes."""

    if hasattr(result, "itertracks"):
        for turn, _, speaker in result.itertracks(yield_label=True):
            yield turn, speaker
        return

    diarization = getattr(result, "speaker_diarization", None)
    if diarization is None:
        raise AttributeError(
            "pyannote diarization result exposes neither itertracks() nor speaker_diarization"
        )

    if hasattr(diarization, "itertracks"):
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            yield turn, speaker
        return

    for turn, speaker in diarization:
        yield turn, speaker
