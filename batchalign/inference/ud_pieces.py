"""Universal Dependencies pieces of transcriber words, for the model Rust names.

Rust decides which languages are divided (``UdPiecesModelV2::for_language``)
and sends, per utterance, the ordered words a transcriber wrote. This module
runs Stanza's tokenizer and tagger over them and returns each utterance's UD
words (text and UPOS), in order. It never sees CHAT: Rust regroups the pieces
under the words, refuses any item whose pieces do not re-spell its words,
decides where to cut, and cuts the words' typed content itself.

The words are joined without spaces (how Japanese is written) and items are
separated by a blank line, which ``tokenize_no_ssplit`` keeps as one sentence
each. Stanza's tokenizer is then FORCED to cut at every transcriber word
boundary by a ``tokenize_postprocessor``, so a piece can only ever lie inside
one word: the division can split a word but never merge two.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import TYPE_CHECKING, assert_never

from pydantic import BaseModel

from batchalign.worker._types import reported_engine_name
from batchalign.worker._types_v2 import (
    UdPiecesModelV2,
    UdPiecesResultPayloadV2,
    UdPieceV2,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from batchalign.inference._domain_types import LanguageCode


class UdPiecesItemV2(BaseModel):
    """One utterance's transcriber words, in order."""

    words: list[str]


class UdPiecesPreparedBatchV2(BaseModel):
    """Prepared UD-pieces batch frozen by Rust: one word list per item.

    Mirrors `crates/batchalign/src/worker/text_request_v2.rs::PreparedUdPiecesBatchV2`.
    """

    items: list[UdPiecesItemV2]


# Items per Stanza call. Each call is one progress report, so a long file
# reports as it goes rather than once at the end.
_CHUNK_ITEMS = 64


def _boundaries(words: Sequence[str]) -> set[int]:
    """Character offsets of every boundary in ``words`` joined, ends included."""
    cuts, offset = {0}, 0
    for word in words:
        offset += len(word)
        cuts.add(offset)
    return cuts


class ForcedWordCuts:
    """The tokenizer postprocessor that cuts at every transcriber boundary.

    One instance is built into the pipeline when it loads; the words of the
    call in progress are set on it just before the call, inside the pipeline's
    own guard, so the words it reads are the call's own. ``threading.local``
    keeps that true without relying on the guard.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def set_words(self, items: Sequence[Sequence[str]]) -> None:
        """The items of the next call, in the order their sentences come."""
        self._local.items = [list(words) for words in items]

    def __call__(
        self, sentences: list[list[str | tuple[str, object]]]
    ) -> list[list[str]]:
        items: list[list[str]] = getattr(self._local, "items", [])
        if len(sentences) != len(items):
            raise ValueError(
                f"tokenizer returned {len(sentences)} sentences for {len(items)} items"
            )
        out: list[list[str]] = []
        for sentence, words in zip(sentences, items, strict=True):
            # Each token is a string, or a (text, multi-word) tuple.
            texts = [t if isinstance(t, str) else t[0] for t in sentence]
            joined = "".join(texts)
            if joined != "".join(words):
                raise ValueError(
                    f"tokenizer re-spelled {''.join(words)!r} as {joined!r}"
                )
            ordered = sorted(_boundaries(texts) | _boundaries(words))
            out.append([joined[a:b] for a, b in itertools.pairwise(ordered)])
        return out


_FORCED_CUTS = ForcedWordCuts()


def _model_language(model: UdPiecesModelV2) -> tuple[LanguageCode, str]:
    """The language and Stanza package a model is."""
    from batchalign.worker._stanza_loading import JA_PACKAGE

    match model:
        case UdPiecesModelV2.STANZA_JAPANESE_COMBINED:
            return "jpn", JA_PACKAGE
        case unreachable:
            assert_never(unreachable)


def divide_batch(
    model: str,
    batch_json: str,
    on_progress: Callable[[int, int], None],
) -> UdPiecesResultPayloadV2:
    """Divide every item of a prepared batch into UD pieces.

    Returns the tokenizer's identity and one flat piece list per item, in
    batch order, which the Rust executor parses into ``UdPiecesResultV2``. An
    unknown model or a malformed batch raises ``ValueError``, which the
    executor reports as an invalid payload.
    """
    import stanza

    from batchalign.worker._stanza_loading import load_ud_pieces_pipeline

    batch = UdPiecesPreparedBatchV2.model_validate_json(batch_json)
    lang, package = _model_language(UdPiecesModelV2(model))
    entry = load_ud_pieces_pipeline(lang, package, _FORCED_CUTS)
    total = len(batch.items)
    items: list[list[UdPieceV2]] = []
    for start in range(0, total, _CHUNK_ITEMS):
        chunk = [item.words for item in batch.items[start : start + _CHUNK_ITEMS]]
        text = "\n\n".join("".join(words) for words in chunk)
        # The postprocessor refuses a call whose sentences do not match the
        # items one for one, so the sentences below are the items in order.
        with entry.calling() as nlp:
            _FORCED_CUTS.set_words(chunk)
            doc = nlp(text)
        items.extend(
            [
                UdPieceV2(text=word.text, upos=word.upos, xpos=word.xpos)
                for word in sentence.words
            ]
            for sentence in doc.sentences
        )
        on_progress(len(items), total)
    identity = reported_engine_name(f"stanza@{stanza.__version__}:{package}")
    return UdPiecesResultPayloadV2(tokenizer=identity, items=items)


def throttled_progress(
    report: Callable[[int, int], None], interval_s: float = 1.0
) -> Callable[[int, int], None]:
    """``report``, called at most once per ``interval_s`` and always at the end."""
    last = [0.0]

    def on_progress(completed: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] < interval_s and completed < total:
            return
        last[0] = now
        report(completed, total)

    return on_progress
