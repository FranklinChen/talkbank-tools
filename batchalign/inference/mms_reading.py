"""What the MMS aligner hears for each word: a reading, or a named refusal.

MMS_FA's dictionary is the 26 Latin letters, the apostrophe and the
wildcard. Its alignment models were trained on romanized text: Pratap et al.,
"Scaling Speech Technology to 1,000+ Languages" (arXiv 2305.13516, section
3.1.4) lowercase uroman output and "retain only a to z characters as well as
the apostrophe", and TorchAudio's multilingual forced-alignment tutorial
romanizes with uroman before aligning. Handing the aligner raw Han, kana,
Hangul, Greek, Cyrillic or Georgian text turns every character into the
wildcard, and the word is then placed by duration alone (measured on
synthetic speech: no better than splitting the utterance by character count).

So each word is READ before it becomes a target, by its script:

- A word with no letter outside the Latin script reaches the aligner as
  written, exactly as before: Latin-script output does not change.
- A word with a Han character needs to know which language's readings to
  use, which is fixed per worker at load (:data:`HanReading`). Cantonese
  (``yue``) uses jyutping; Mandarin (``zho``, ``cmn``) uses uroman's pinyin.
  Japanese kanji are NOT read: uroman's own README says kanji "are
  interpreted as Chinese characters and romanized as such" (食べる becomes
  "shiberu"), so such a word is refused rather than aligned against a wrong
  reading. Han in a file of any other language is refused too: the worker
  does not know whose readings apply.
- Any other script (kana, Hangul, Greek, Cyrillic, Georgian, ...) is
  romanized by uroman (isi-nlp/uroman), given the worker's language code.

Whether the result is heard is decided by the model's alphabet
(:class:`~batchalign.inference.fa_ctc_resources.MmsAlphabet`), the only mint
of a reading: a word with no real letter is unheard and never timed.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, assert_never

import regex

from batchalign.inference._admission import _FactoryAdmission
from batchalign.inference.fa_ctc_resources import (
    MmsAlphabet,
    MmsReading,
    UnreadableReason,
)

if TYPE_CHECKING:
    from batchalign.inference._domain_types import LanguageCode
    from batchalign.inference.languages.cantonese._cantonese_fa import _PyCantonese

# A letter of any script but Latin. Digits and symbols are not letters, so a
# word of them reads as written, as before.
_NON_LATIN_LETTER = regex.compile(r"[\p{L}--\p{Latin}]", flags=regex.V1)
_HAN = regex.compile(r"\p{Han}")


class _Romanizer(Protocol):
    def romanize_string(self, s: str, lcode: str | None = None) -> str: ...


@dataclass(slots=True)
class _Uroman:
    """uroman, built on the first word that needs it.

    Building it takes about 1.4 s and 50 MB, and a worker whose words are all
    Latin never calls it, so it is not built at load. The lock keeps two
    threads (preparation and execution run on a worker's thread pool) from
    building it twice.
    """

    _built: _Romanizer | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def romanize(self, text: str, lcode: LanguageCode) -> str:
        with self._lock:
            if self._built is None:
                import uroman

                self._built = uroman.Uroman()
            romanizer = self._built
        return romanizer.romanize_string(text, lcode=lcode)


@dataclass(frozen=True, slots=True)
class Jyutping:
    """Han read as Cantonese: tone-stripped jyutping through PyCantonese."""

    pycantonese: _PyCantonese


@dataclass(frozen=True, slots=True)
class Pinyin:
    """Han read as Mandarin: toneless pinyin through uroman."""


@dataclass(frozen=True, slots=True)
class NoHanReading:
    """Han is not read in this worker; such a word is unheard, for ``reason``."""

    reason: UnreadableReason


type HanReading = Jyutping | Pinyin | NoHanReading


def han_reading_for(lang: LanguageCode) -> HanReading:
    """The one decision of whose readings a worker's Han characters get."""
    match lang:
        case "yue":
            from batchalign.inference.languages.cantonese._cantonese_fa import (
                load_pycantonese,
            )

            return Jyutping(load_pycantonese())
        case "zho" | "cmn":
            return Pinyin()
        case "jpn":
            return NoHanReading(UnreadableReason.KANJI_READING_UNAVAILABLE)
        case _:
            # Language codes are an open set: every other one has no Han
            # reading, which is a named refusal, not a guess.
            return NoHanReading(UnreadableReason.HAN_READING_UNKNOWN)


@dataclass(frozen=True, slots=True, init=False)
class MmsReader(_FactoryAdmission):
    """The reading rule for one worker, fixed at load with its language."""

    lang: LanguageCode
    alphabet: MmsAlphabet
    han: HanReading
    _uroman: _Uroman

    @classmethod
    def load(cls, lang: LanguageCode, alphabet: MmsAlphabet) -> MmsReader:
        value = object.__new__(cls)
        object.__setattr__(value, "lang", lang)
        object.__setattr__(value, "alphabet", alphabet)
        object.__setattr__(value, "han", han_reading_for(lang))
        object.__setattr__(value, "_uroman", _Uroman())
        return value

    @property
    def identity(self) -> str:
        """What the reading depends on beyond the code, for the engine id: a
        different romanizer version can hear a word differently."""
        from importlib.metadata import version

        return f"uroman{version('uroman')}"

    def read_all(self, words: Sequence[str]) -> list[MmsReading]:
        """The single reading verb preparation and execution both consume."""
        return [self.read(word) for word in words]

    def read(self, word: str) -> MmsReading:
        if not _NON_LATIN_LETTER.search(word):
            # Latin script, digits or symbols only: unchanged, as before.
            return self.alphabet.hear_written(word, word)
        if _HAN.search(word):
            return self._read_han(word)
        return self._romanized(word)

    def _read_han(self, word: str) -> MmsReading:
        match self.han:
            case Jyutping(pycantonese=pc):
                from batchalign.inference.languages.cantonese._cantonese_fa import (
                    _hanzi_to_jyutping,
                )

                # As written: a character pycantonese cannot map stays in the
                # text and is the wildcard, as the Cantonese engine always did.
                return self.alphabet.hear_written(word, _hanzi_to_jyutping(pc, word))
            case Pinyin():
                return self._romanized(word)
            case NoHanReading(reason=reason):
                return self.alphabet.unheard(word, reason)
            case _:
                assert_never(self.han)

    def _romanized(self, word: str) -> MmsReading:
        return self.alphabet.hear_romanized(
            word, self._uroman.romanize(word, self.lang)
        )
