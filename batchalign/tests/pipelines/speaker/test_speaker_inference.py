"""Tests for the thin Python speaker inference boundary."""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

import numpy as np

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
    """The high-level entrypoint should route cloud diarization explicitly."""

    captured: dict[str, object] = {}

    def fake_pyannote_ai(audio, sample_rate_hz, speakers):
        captured["audio"] = audio.copy()
        captured["sample_rate_hz"] = sample_rate_hz
        captured["speakers"] = speakers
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
        np.asarray([0.1, 0.2], dtype=np.float32), 16000, AtLeastSpeakersV2(count=2)
    )

    assert isinstance(response.evidence, PyannoteAISpeakerEvidence)
    assert response.evidence.job_id == "job-route-test"
    assert (
        response.evidence.output["exclusiveDiarization"][0]["speaker"] == "SPEAKER_00"
    )
    assert captured["sample_rate_hz"] == 16000
    assert captured["speakers"] == AtLeastSpeakersV2(count=2)


def test_infer_pyannote_speaker_prepared_audio_shapes_waveform_and_labels() -> None:
    """Prepared-audio Pyannote inference should build mono waveforms and normalize labels."""

    captured: dict[str, object] = {}

    class _FakeResult:
        @staticmethod
        def itertracks(*, yield_label: bool):
            assert yield_label is True
            return iter(
                [
                    (SimpleNamespace(start=0.1, end=0.4), None, "speaker_2"),
                    (SimpleNamespace(start=0.5, end=0.8), None, "A"),
                ]
            )

    class _FakePipe:
        def __call__(self, payload, **count: int):
            captured["waveform_shape"] = tuple(payload["waveform"].shape)
            captured["sample_rate"] = payload["sample_rate"]
            captured.update(count)
            return _FakeResult()

    segments = infer_pyannote_speaker_prepared_audio(
        np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        16000,
        ExactlySpeakersV2(count=3),
        pipeline=_loaded(_FakePipe()),
    )

    assert captured == {
        "waveform_shape": (1, 3),
        "sample_rate": 16000,
        "num_speakers": 3,
    }
    assert segments == [
        SpeakerSegment(start_ms=100, end_ms=400, speaker="SPEAKER_2"),
        SpeakerSegment(start_ms=500, end_ms=800, speaker="SPEAKER_A"),
    ]


def test_infer_pyannote_speaker_prepared_audio_supports_diarize_output_api() -> None:
    """Prepared-audio Pyannote inference should handle the newer DiarizeOutput shape."""

    captured: dict[str, object] = {}

    class _FakeDiarizeOutput:
        speaker_diarization = [
            (SimpleNamespace(start=0.1, end=0.4), "speaker_2"),
            (SimpleNamespace(start=0.5, end=0.8), "A"),
        ]

    class _FakePipe:
        def __call__(self, payload, **count: int):
            captured["waveform_shape"] = tuple(payload["waveform"].shape)
            captured["sample_rate"] = payload["sample_rate"]
            captured.update(count)
            return _FakeDiarizeOutput()

    segments = infer_pyannote_speaker_prepared_audio(
        np.asarray([0.1, 0.2, 0.3], dtype=np.float64),
        16000,
        ExactlySpeakersV2(count=3),
        pipeline=_loaded(_FakePipe()),
    )

    assert captured == {
        "waveform_shape": (1, 3),
        "sample_rate": 16000,
        "num_speakers": 3,
    }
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
