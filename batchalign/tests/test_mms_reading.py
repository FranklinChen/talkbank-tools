"""What the MMS aligner hears per word, by script and worker language."""

from __future__ import annotations

import pytest
from torchaudio.pipelines import MMS_FA

from batchalign.inference.fa_ctc_resources import (
    Heard,
    MmsAlphabet,
    Unheard,
    UnreadableReason,
)
from batchalign.inference.mms_reading import MmsReader

_ALPHABET = MmsAlphabet.admit(MMS_FA.get_dict(star="*"))
_LETTER = {label: symbol for symbol, label in _ALPHABET.labels.items()}


def _heard_as(lang: str, word: str) -> str | UnreadableReason:
    """The letters the model is given for ``word``, or why it is given none."""
    match MmsReader.load(lang, _ALPHABET).read(word):
        case Heard(source=source, labels=labels):
            assert source == word
            return "".join(_LETTER[label] for label in labels)
        case Unheard(source=source, reason=reason):
            assert source == word
            return reason


@pytest.mark.parametrize(
    ("lang", "word", "expected"),
    [
        # Latin script reaches the aligner as written, as before: an unknown
        # character (ñ) stays the wildcard.
        ("eng", "Don't", "don't"),
        ("spa", "niño", "ni*o"),
        # A word with no letter at all is never timed.
        ("eng", "123", UnreadableReason.NO_DICTIONARY_LETTER),
        # Han: readings come from the worker's language.
        ("zho", "想要", "xiangyao"),
        ("cmn", "餅乾", "binggan"),
        ("yue", "餅乾", "beng'gon"),
        ("jpn", "食べる", UnreadableReason.KANJI_READING_UNAVAILABLE),
        ("eng", "想要", UnreadableReason.HAN_READING_UNKNOWN),
        # Other scripts are romanized whatever the language.
        ("jpn", "クッキー", "kukkii"),
        ("kor", "싶어요", "sipeoyo"),
        ("ell", "καλημέρα", "kalemera"),
        ("kat", "გამარჯობა", "gamarjoba"),
        ("bul", "здравей", "zdravei"),
        ("eng", "здравей", "zdravei"),
    ],
)
def test_each_script_reaches_the_aligner_as_letters_or_a_named_refusal(
    lang: str, word: str, expected: str | UnreadableReason
) -> None:
    """Guards: every word the MMS aligner is given is either the Latin text
    it was always given, a romanization in its dictionary's letters, or a
    named refusal; no non-Latin word reaches it as raw wildcards, and
    Japanese kanji are refused rather than read with Chinese readings.

    Kind: policy
    Not a type: the reading is a function of the word's characters, the
    worker's language and external romanizers' output (uroman 1.3.1.1,
    pycantonese 5) against the installed MMS dictionary; the types fix the
    outcomes, and this pins which one each script gets against the real
    libraries.
    State: none; uroman's, pycantonese's and torchaudio's packaged tables,
    read only.
    Concurrency: none.
    """
    assert _heard_as(lang, word) == expected
