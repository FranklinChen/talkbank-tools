"""What real Stanza returns as UD pieces for Japanese transcriber words.

Particle division (``--retokenize`` on Japanese) cuts a transcriber's word on
both sides of an admitted independent particle while keeping attached affixes
together. That rule lives in
Rust (``crates/batchalign-transform/src/retokenize/particles.rs``) and is
tested there against authored pieces. Whether the resulting words are the
Wakachi2002 words a Japanese transcriber would write depends on what the
model actually tags, which only a run of the model can show; this file pins
those tags, through the production ``divide_batch`` and its forced cuts.
"""

from __future__ import annotations

import pytest

from batchalign.inference.ud_pieces import UdPiecesPreparedBatchV2, divide_batch
from batchalign.worker._types_v2 import UdPiecesModelV2

# (transcriber words, the UD pieces Stanza returns as text/UPOS). The rows
# are the design's measured table, plus a word whose spoken text carries a
# shortening (はしごを, written は(し)ごを: Rust cuts it around the shortening)
# and ころけど (written ころ(けど)). The design expected けど as PART, which
# would make Rust refuse ころ(けど) for leaving a wholly unspoken word; the
# model tags it SCONJ, so the word is not cut at all and stays as written.
# A row whose particle tag moved would move that word's division, which is
# what this pins.
ROWS = [
    (["ボールを", "とって"], "ボール/NOUN を/ADP とっ/VERB て/SCONJ"),
    (["また", "バナナ", "くれるの"], "また/ADV バナナ/NOUN くれる/VERB の/PART"),
    (["使おうと", "思った"], "使おう/VERB と/ADP 思っ/VERB た/AUX"),
    (["お母さんが", "来た"], "お/NOUN 母/NOUN さん/NOUN が/ADP 来/VERB た/AUX"),
    (["これ", "食べたい"], "これ/PRON 食べ/VERB たい/AUX"),
    (["見て", "見て"], "見/VERB て/SCONJ 見/VERB て/SCONJ"),
    (["はしごを", "持って"], "はしご/NOUN を/ADP 持っ/VERB て/SCONJ"),
    (["ころけど"], "ころ/NOUN けど/SCONJ"),
    (["経済的", "だ"], "経済/NOUN 的/PART だ/AUX"),
    (["これは", "何ですか"], "これ/PRON は/ADP 何/PRON です/AUX か/PART"),
]


@pytest.mark.golden
def test_stanza_tags_the_measured_particles() -> None:
    """Guards: the Japanese combined Stanza models, under forced word cuts,
    divide and tag each row's words as measured. The same UPOS PART can carry
    an attached suffix, a final particle, or no subtype evidence.
    Kind: measurement
    Not a type: what a statistical tagger returns for given words is an
    external model's behaviour; no type can hold it, and a model update
    that moves a particle tag must show here.
    State: loads the real Stanza ``ja`` combined tokenize and pos models
    (downloaded once into the Stanza resources cache) into the process-wide
    pipeline cache under its ``jpn:udpieces`` key.
    Concurrency: one pipeline call at a time under the entry's own guard;
    the forced-cut words are thread-local.
    """
    batch = UdPiecesPreparedBatchV2.model_validate(
        {"items": [{"words": words} for words, _ in ROWS]}
    )
    result = divide_batch(
        UdPiecesModelV2.STANZA_JAPANESE_COMBINED.value,
        batch.model_dump_json(),
        lambda _completed, _total: None,
    )
    assert len(result.items) == len(ROWS)
    for (words, measured), item in zip(ROWS, result.items, strict=True):
        got = " ".join(f"{piece.text}/{piece.upos}" for piece in item)
        assert got == measured, words
    part_evidence = {
        piece.text: piece.xpos
        for item in result.items
        for piece in item
        if piece.upos == "PART"
    }
    assert part_evidence == {"の": None, "的": "接尾辞-形状詞的", "か": "助詞-終助詞"}
