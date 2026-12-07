"""Decode each generated window before upstream cross-window text matching.

Imported only by the model loader: importing the worker does not load torch.
Generation, batching and timestamp extraction are unchanged. Rust owns the
reconciliation of these independently decoded observations.
"""

from collections.abc import Sequence
from math import isfinite
from typing import Any, Literal

from transformers import AutomaticSpeechRecognitionPipeline

from batchalign.worker._types_v2 import (
    WhisperChunkSpanV2,
    WhisperWindowsV2,
    WhisperWindowV2,
    WhisperWordOnsetV2,
)


def bind_word_onsets(
    tokenizer: Any,
    ids: list[int],
    entry_seconds: list[float],
    words: Sequence[str],
    window_seconds: float,
) -> list[WhisperWordOnsetV2 | None] | None:
    """Join the tokenizer's words to disjoint, consecutive source pieces.

    The cursor can only advance from the previous exact match. Searching for
    the next spelling would let a repeated word borrow a later occurrence's
    entry frame. If the tokenizer's word projection cannot be covered in
    order, the whole join is unavailable.
    """
    if len(ids) != len(entry_seconds):
        return None
    generated = tokenizer._strip_prompt(
        ids,
        tokenizer.convert_tokens_to_ids("<|startofprev|>"),
        tokenizer.convert_tokens_to_ids("<|startoftranscript|>"),
    )
    start = len(ids) - len(generated)
    special = set(tokenizer.all_special_ids)
    timestamp_begin = tokenizer.convert_tokens_to_ids("<|notimestamps|>") + 1
    pieces = iter(
        (ordinal, token)
        for ordinal, token in enumerate(generated, start)
        if token not in special and token < timestamp_begin
    )
    bound = []
    for word in words:
        first = None
        group: list[int] = []
        for ordinal, token in pieces:
            if first is None:
                first = ordinal
            if ordinal != first + len(group):
                return None
            group.append(token)
            surface = tokenizer.decode(group, decode_with_timestamps=True)
            if surface == word:
                at_s = entry_seconds[first]
                bound.append(
                    WhisperWordOnsetV2(first_token=first, last_token=ordinal, at_s=at_s)
                    if isfinite(at_s) and 0 <= at_s < window_seconds
                    else None
                )
                break
            # An unfinished UTF-8 character may take several more pieces.
            if not word.startswith(surface.rstrip("\ufffd")):
                return None
        else:
            return None
    return bound if next(pieces, None) is None else None


class WindowOwnedWhisperPipeline(AutomaticSpeechRecognitionPipeline):
    """Preserve the sample ownership supplied by the pipeline preprocessor."""

    def _sanitize_parameters(
        self,
        *args: Any,
        observation_mode: Literal["windows", "legacy"] = "windows",
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        # Transformers exposes this model-host hook without annotations.
        preprocess, forward, postprocess = super()._sanitize_parameters(*args, **kwargs)  # type: ignore[no-untyped-call]
        if observation_mode not in ("windows", "legacy"):
            raise ValueError("unknown Whisper observation mode")
        postprocess["observation_mode"] = observation_mode
        return preprocess, forward, postprocess

    def postprocess(
        self,
        model_outputs: Any,
        decoder_kwargs: dict[str, Any] | None = None,
        return_timestamps: Any = None,
        return_language: Any = None,
        observation_mode: Any = "windows",
        **postprocess_parameters: Any,
    ) -> dict[str, Any]:
        if observation_mode == "legacy":
            return dict(
                super().postprocess(
                    model_outputs,
                    decoder_kwargs=decoder_kwargs,
                    return_timestamps=return_timestamps,
                    return_language=return_language,
                    **postprocess_parameters,
                )
            )
        windows = []
        owned_end = 0
        if self.feature_extractor is None:
            raise ValueError("windowed Whisper has no audio feature extractor")
        rate = self.feature_extractor.sampling_rate
        for output in model_outputs:
            if "stride" not in output:
                raise ValueError(
                    "windowed Whisper output lost its source sample stride"
                )
            count, left, right = output["stride"]
            start = owned_end - left
            # A shallow copy protects the original tensors and sample metadata.
            # Removing stride prevents _decode_asr from clipping this independent
            # observation as though it had already been joined to its neighbors.
            independent = {
                key: value for key, value in output.items() if key != "stride"
            }
            decoded = super().postprocess(
                [independent],
                decoder_kwargs=decoder_kwargs,
                return_timestamps=return_timestamps,
                return_language=return_language,
                **postprocess_parameters,
            )
            chunks = decoded.get("chunks", [])
            if not chunks and decoded.get("text"):
                chunks = [{"text": decoded["text"], "timestamp": (None, None)}]
            spans = []
            for chunk in chunks:
                begin, end = chunk.get("timestamp") or (None, None)
                spans.append(
                    WhisperChunkSpanV2(text=chunk["text"], start_s=begin, end_s=end)
                )
            onsets = None
            if return_timestamps == "word" and "token_timestamps" in output:
                onsets = bind_word_onsets(
                    self.tokenizer,
                    output["tokens"][0].tolist(),
                    output["token_timestamps"][0].tolist(),
                    [span.text for span in spans],
                    count / rate,
                )
            windows.append(
                WhisperWindowV2(
                    start_sample=start,
                    sample_count=count,
                    left_context=left,
                    right_context=right,
                    spans=spans,
                    word_onsets=onsets,
                )
            )
            owned_end = start + count - right
        return {
            "window_observations": WhisperWindowsV2(
                sample_rate_hz=rate,
                windows=windows,
            )
        }
