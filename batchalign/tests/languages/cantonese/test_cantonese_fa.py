# affects: batchalign/inference/languages/cantonese/_cantonese_fa.py
"""Unit tests for _cantonese_fa.py: jyutping conversion and its dependency."""

from __future__ import annotations

import builtins

import pytest

from batchalign.inference.languages.cantonese._cantonese_fa import (
    _hanzi_to_jyutping,
    load_pycantonese,
)

# ---------------------------------------------------------------------------
# _hanzi_to_jyutping
# ---------------------------------------------------------------------------


class TestHanziToJyutping:
    """Tests use real PyCantonese, no faked jyutping dictionary."""

    def test_single_char(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "好") == "hou"

    def test_multi_char(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "你好") == "nei'hou"

    def test_multisyllable_single_word_separates_every_syllable(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        """The case that had no test, and the one that was silently wrong.

        `你好` above passes under BOTH pycantonese 4.x and 5.x, because its
        segmenter splits it into two words and the apostrophe then falls out of
        the word join either way. So the existing coverage could not see the
        difference between separating syllables and separating whatever the
        segmenter happened to split.

        These words are kept as ONE word by the segmenter, so under 4.x their
        syllables ran together (`gwongdungwaa`) despite the function promising
        syllable separation. Pinned here because the guarantee is what the
        aligner is handed, and it must not depend on segmenter behaviour.
        """
        assert _hanzi_to_jyutping(pc_real, "廣東話") == "gwong'dung'waa"
        assert _hanzi_to_jyutping(pc_real, "香港") == "hoeng'gong"
        assert _hanzi_to_jyutping(pc_real, "唔該") == "m'goi"

    def test_separation_does_not_depend_on_segmentation(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        """Two-syllable input separates the same whether or not it is one word.

        `我哋` is one segmented word and `一個` is two, and the aligner should
        not be able to tell. This is the invariant the 4.x behaviour broke.
        """
        assert _hanzi_to_jyutping(pc_real, "我哋") == "ngo'dei"
        assert _hanzi_to_jyutping(pc_real, "一個") == "jat'go"

    def test_unknown_char_passthrough(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "xyz") == "xyz"

    def test_mixed_known_unknown(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        # The old expectation was "hou", pinning the loss of the unknown
        # source span. A known pronunciation must not erase its neighbour.
        assert _hanzi_to_jyutping(pc_real, "好x") == "hou'x"

    def test_missing_romanizer_source_span_is_a_named_failure(self) -> None:
        from batchalign.inference.languages.cantonese._cantonese_fa import (
            RomanizationCoverageError,
        )

        class IncompleteRomanizer:
            @staticmethod
            def characters_to_jyutping(_text: str):
                return [("好", "hou2")]

        with pytest.raises(RomanizationCoverageError, match="source"):
            _hanzi_to_jyutping(IncompleteRomanizer(), "好x")

    def test_empty_string(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "") == ""

    def test_corpus_word_gam(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "咁") == "gam"

    def test_corpus_word_gaau(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "搞") == "gaau"

    def test_tone_stripping(self, pc_real) -> None:  # type: ignore[no-untyped-def]
        assert _hanzi_to_jyutping(pc_real, "我") == "ngo"
        assert _hanzi_to_jyutping(pc_real, "係") == "hai"

    def test_malformed_romanizer_result_is_a_named_failure(self) -> None:
        from batchalign.inference.languages.cantonese._cantonese_fa import (
            RomanizationCoverageError,
        )

        class _BrokenPc:
            @staticmethod
            def characters_to_jyutping(_text: str):
                return None

        with pytest.raises(RomanizationCoverageError):
            _hanzi_to_jyutping(_BrokenPc(), "你好")


def test_a_missing_pycantonese_says_how_to_get_it(monkeypatch) -> None:
    """Guards: a worker without pycantonese fails to load the jyutping route
    with an ImportError that names the package.
    Kind: boundary
    Not a type: whether an optional dependency is installed is a property
    of the environment, observed at import.
    State: builtins.__import__ is monkeypatched to refuse pycantonese.
    Concurrency: none.
    """
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pycantonese":
            raise ImportError("missing")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(ImportError, match="pycantonese"):
        load_pycantonese()
