"""The real postprocess adapter preserves independent window ownership."""

from types import SimpleNamespace

import numpy as np
import pytest
from torch import tensor
from transformers import AutomaticSpeechRecognitionPipeline, WhisperTokenizer

from batchalign.inference.asr import infer_whisper_prepared_audio
from batchalign.inference.whisper_windows import WindowOwnedWhisperPipeline
from batchalign.tests._asr_model_pins import loaded_identity
from batchalign.worker._types_v2 import AsrBackendV2, WhisperWindowsV2


def test_window_postprocess_never_passes_neighbors_to_text_merger(monkeypatch):
    """Guards: Neighboring inputs reach independent upstream decode calls.
    Kind: contract
    Not a type: The upstream method consumes a mutable collection of dictionaries.
    State: Records upstream calls and exercises prepared-waveform ownership without a model.
    Concurrency: Test-local pipeline and scoped monkeypatch.
    """
    calls = []

    def decode(_self, outputs, **kwargs):
        assert len(outputs) == 1
        assert "stride" not in outputs[0]
        calls.append(outputs[0]["tokens"])
        return {
            "text": " again",
            "chunks": [{"text": " again", "timestamp": (1.0, 1.5)}],
        }

    monkeypatch.setattr(AutomaticSpeechRecognitionPipeline, "postprocess", decode)
    pipe = object.__new__(WindowOwnedWhisperPipeline)
    pipe.feature_extractor = SimpleNamespace(sampling_rate=16000)
    outputs = [
        {"tokens": "first", "stride": (400000, 0, 48000)},
        {"tokens": "second", "stride": (200000, 48000, 0)},
    ]
    raw = pipe.postprocess(outputs, return_timestamps="word")
    assert calls == ["first", "second"]
    assert outputs[0]["stride"] == (400000, 0, 48000)
    owned = raw["window_observations"]
    assert [w.start_sample for w in owned.windows] == [0, 304000]
    assert [w.spans[0].start_s for w in owned.windows] == [1.0, 1.0]

    class Handle:
        sample_rate = 16000
        model_identity = loaded_identity(AsrBackendV2.LOCAL_WHISPER)

        def gen_kwargs(self):
            return {}

        def __call__(self, *_args, **_kwargs):
            return raw

    result = infer_whisper_prepared_audio(Handle(), np.zeros(504000), "eng")
    assert isinstance(result.chunks, WhisperWindowsV2)
    assert result.chunks == owned
    with pytest.raises(ValueError, match="prepared audio"):
        infer_whisper_prepared_audio(Handle(), np.zeros(1000), "eng")
    with pytest.raises(ValueError, match="stride"):
        pipe.postprocess([{"tokens": "unknown origin"}])


def test_real_word_collation_binds_entry_frames_before_pause_and_repeat():
    """Guards: Whisper entries survive real BPE collation with exact piece addresses.
    Kind: journey
    Not a type: Transformers decides punctuation attachment and reports separate legacy spans.
    State: In-memory BPE vocabulary and authored acoustic entry frames, without inference.
    Concurrency: Each call owns its tensors and uses a test-local pipeline.
    """
    vocabulary = [
        "ĠI",
        "'ll",
        "Ġwait",
        ".",
        "Ġgo",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|startofprev|>",
        "<|notimestamps|>",
        "<|0.00|>",
        "<|1.00|>",
    ]
    pipe = object.__new__(WindowOwnedWhisperPipeline)
    pipe.type = "seq2seq_whisper"
    pipe.tokenizer = WhisperTokenizer(
        vocab={word: index for index, word in enumerate(vocabulary)},
        merges=[],
        additional_special_tokens=vocabulary[6:9],
        clean_up_tokenization_spaces=False,
    )
    pipe.feature_extractor = SimpleNamespace(sampling_rate=16000, chunk_length=30)
    pipe.model = SimpleNamespace(config=SimpleNamespace(max_source_positions=1500))
    for first, last in [(0.48, 1.50), (0.0, 2.0)]:
        (window,) = pipe.postprocess(
            [
                {
                    "tokens": tensor([[9, 0, 1, 2, 3, 4, 4, 10]]),
                    "token_timestamps": tensor(
                        [[0, first, 0.60, 0.82, 0.92, 1.20, last, 2.0]]
                    ),
                    "stride": (32000, 0, 0),
                }
            ],
            return_timestamps="word",
        )["window_observations"].windows
        assert [span.text for span in window.spans] == [" I'll", " wait.", " go", " go"]
        assert window.spans[0].start_s == 0.0
        assert window.word_onsets is not None
        initial, pause, repeated_first, repeated_last = window.word_onsets
        assert initial is not None and pause is not None and repeated_first is not None
        assert (initial.first_token, initial.last_token) == (1, 2)
        assert initial.at_s == pytest.approx(first)
        assert pause.at_s == pytest.approx(0.82)
        assert repeated_first.first_token == 5
        if last < 2.0:
            assert repeated_last is not None
            assert repeated_last.first_token == 6
            assert repeated_last.at_s == pytest.approx(last)
        else:
            assert repeated_last is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("start_sample", 1),
        ("sample_count", 0),
        ("right_context", 1),
    ],
)
def test_invalid_window_ownership_is_refused(field, value):
    window = dict(
        start_sample=0, sample_count=16000, left_context=0, right_context=0, spans=[]
    )
    window[field] = value
    with pytest.raises(ValueError):
        WhisperWindowsV2(sample_rate_hz=16000, windows=[window])
