"""Tests for the thin Python speaker inference boundary."""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from batchalign.inference.pyannote_ai import CompletedDiarizationJob
from batchalign.inference.pyannote_local import LoadedPyannotePipeline
from batchalign.inference.speaker import (
    LocalPyannoteSpeakerEvidence,
    PyannoteAISpeakerEvidence,
    SpeakerSegment,
    infer_local_pyannote_prepared_audio,
    infer_pyannote_ai_prepared_audio,
    infer_pyannote_speaker_prepared_audio,
)
from batchalign.tests._loaded_hosts import TEST_LOCAL_SPEAKER_GRAPH
from batchalign.worker._types_v2 import (
    AtLeastSpeakersV2,
    EstimateSpeakersV2,
    ExactlySpeakersV2,
    SpeakerCountV2,
)


def _loaded(pipe: object) -> LoadedPyannotePipeline:
    """A loaded-pipeline handle around a fake pipeline, as the speaker task
    load would hold it (its private model files are an empty directory)."""
    return LoadedPyannotePipeline(
        pipe,
        tempfile.TemporaryDirectory(),
        TEST_LOCAL_SPEAKER_GRAPH,
    )


def test_local_pyannote_runs_on_the_loaded_pipeline() -> None:
    """Guards: Local PCM inference returns segments with the exact loaded graph object from its owning pipeline.
    Kind: contract
    Not a type: The runtime call can lose the loaded handle or substitute a different graph when projecting results.
    State: A synthetic graph and fake native pipeline consume an in-memory NumPy waveform.
    Concurrency: Each call owns its fake pipeline and temporary files.
    """
    """The local entry point takes the loaded handle and runs it, loading
    nothing; its segments become local evidence."""

    seen: list[dict[str, int]] = []

    class _Pipe:
        def __call__(self, payload, **count: int):
            seen.append(count)
            return SimpleNamespace(
                itertracks=lambda *, yield_label: iter(
                    [(SimpleNamespace(start=0.0, end=0.1), None, "speaker_0")]
                )
            )

    handle = _loaded(_Pipe())
    response = infer_local_pyannote_prepared_audio(
        np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
        22050,
        ExactlySpeakersV2(count=3),
        pipeline=handle,
    )

    assert isinstance(response.evidence, LocalPyannoteSpeakerEvidence)
    assert response.evidence.segments[0].speaker == "SPEAKER_0"
    assert response.evidence.loaded_graph is handle.loaded_graph
    assert seen == [{"num_speakers": 3}]


def test_pyannote_ai_routes_cloud_diarization(monkeypatch) -> None:
    """Guards: The pyannoteAI entry point hands the audio, sample rate, speaker count and provider keys to the hosted client unchanged and returns the job's output as pyannoteAI evidence.
    Kind: contract
    Not a type: Python checks no argument at the call; a count dropped or swapped on its way to the client is seen only by calling the entry point.
    State: The hosted call is replaced, through monkeypatch, by a function that records its arguments and returns a completed job.
    Concurrency: monkeypatch restores the module attribute when the test ends.
    """

    captured: dict[str, object] = {}

    def fake_pyannote_ai(audio, sample_rate_hz, speakers, provider_keys):
        captured["audio"] = audio.copy()
        captured["sample_rate_hz"] = sample_rate_hz
        captured["speakers"] = speakers
        captured["provider_keys"] = provider_keys
        return CompletedDiarizationJob(
            job_id="job-route-test",
            output={
                "exclusiveDiarization": [
                    {"start": 0.0, "end": 0.1, "speaker": "SPEAKER_00"}
                ]
            },
        )

    monkeypatch.setattr(
        "batchalign.inference.pyannote_ai.infer_pyannote_ai", fake_pyannote_ai
    )

    response = infer_pyannote_ai_prepared_audio(
        np.asarray([0.1, 0.2], dtype=np.float32),
        16000,
        AtLeastSpeakersV2(count=2),
        {"model": "precision-3", "speechProbability": True},
    )

    assert isinstance(response.evidence, PyannoteAISpeakerEvidence)
    assert response.evidence.job_id == "job-route-test"
    assert (
        response.evidence.output["exclusiveDiarization"][0]["speaker"] == "SPEAKER_00"
    )
    assert captured["sample_rate_hz"] == 16000
    assert captured["speakers"] == AtLeastSpeakersV2(count=2)
    assert captured["provider_keys"] == {
        "model": "precision-3",
        "speechProbability": True,
    }


class _ItertracksResult:
    """pyannote.audio 3's result: an annotation read through `itertracks`."""

    @staticmethod
    def itertracks(*, yield_label: bool):
        assert yield_label is True
        return iter(
            [
                (SimpleNamespace(start=0.1, end=0.4), None, "speaker_2"),
                (SimpleNamespace(start=0.5, end=0.8), None, "A"),
            ]
        )


class _DiarizeOutputResult:
    """pyannote.audio 4's result: a `DiarizeOutput` whose diarization iterates pairs."""

    speaker_diarization = [
        (SimpleNamespace(start=0.1, end=0.4), "speaker_2"),
        (SimpleNamespace(start=0.5, end=0.8), "A"),
    ]


@pytest.mark.parametrize("result", [_ItertracksResult(), _DiarizeOutputResult()])
def test_local_pyannote_gets_a_mono_waveform_and_its_labels_are_normalized(
    result: object,
) -> None:
    """Guards: The pipeline receives prepared audio as a one-channel waveform at its sample rate, and either result shape pyannote.audio returns becomes millisecond segments with SPEAKER_ labels.
    Kind: boundary
    Not a type: The waveform layout pyannote.audio expects and the two result shapes its versions return are the library's external API; nothing here can type them.
    State: A fake pipeline returns a fixed result for one in-memory waveform.
    Concurrency: None.
    """

    seen: dict[str, object] = {}

    class _Pipe:
        def __call__(self, payload, **_count: int):
            seen["waveform_shape"] = tuple(payload["waveform"].shape)
            seen["sample_rate"] = payload["sample_rate"]
            return result

    segments = infer_pyannote_speaker_prepared_audio(
        np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        16000,
        ExactlySpeakersV2(count=3),
        pipeline=_loaded(_Pipe()),
    )

    assert seen == {"waveform_shape": (1, 3), "sample_rate": 16000}
    assert segments == [
        SpeakerSegment(start_ms=100, end_ms=400, speaker="SPEAKER_2"),
        SpeakerSegment(start_ms=500, end_ms=800, speaker="SPEAKER_A"),
    ]


def test_each_speaker_count_kind_reaches_local_pyannote_as_its_own_keyword() -> None:
    """Guards: An estimate passes no count, an exact count passes num_speakers, and a lower bound passes min_speakers to the pipeline call.
    Kind: wire
    Not a type: pyannote.audio's keyword names are an external API; the typed count cannot say which keyword the pipeline reads.
    State: A fake pipeline records the keywords of one call on an in-memory waveform.
    Concurrency: None.
    """

    def keywords(speakers: SpeakerCountV2) -> dict[str, int]:
        seen: dict[str, int] = {}

        class _Pipe:
            def __call__(self, payload, **count: int):
                seen.update(count)
                return SimpleNamespace(itertracks=lambda *, yield_label: iter([]))

        infer_pyannote_speaker_prepared_audio(
            np.asarray([0.1], dtype=np.float32),
            16000,
            speakers,
            pipeline=_loaded(_Pipe()),
        )
        return seen

    assert keywords(EstimateSpeakersV2()) == {}
    assert keywords(ExactlySpeakersV2(count=2)) == {"num_speakers": 2}
    assert keywords(AtLeastSpeakersV2(count=3)) == {"min_speakers": 3}
