"""MMS labels and native CPU CTC allocation shapes, without inference.

The allocation layout is read from TorchAudio's CPU implementation at
455331b1b3bb4aabfe3228f6f911fc3f11ae93b1:
https://github.com/pytorch/audio/blob/455331b1b3bb4aabfe3228f6f911fc3f11ae93b1/src/libtorchaudio/forced_align/cpu/compute.cpp
It is not an audio-duration cutoff. Runtime qualification must bind this
layout to the installed native backend before it can authorize a lease.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from types import MappingProxyType
from typing import assert_never

import torch

from batchalign.inference._admission import _FactoryAdmission
from batchalign.worker._model_errors import ModelOutputInvalidError


class CtcFrameCapacityError(ValueError):
    """The actual CTC label path cannot fit the encoder's frame population."""

    def __init__(self, available_frames: int, required_frames: int) -> None:
        self.available_frames = available_frames
        self.required_frames = required_frames
        super().__init__(
            f"CTC needs {required_frames} frames for its labels and repeats; "
            f"the encoder supplies {available_frames}"
        )


class UnreadableReason(StrEnum):
    """Why a word reaches the aligner with nothing it can match."""

    #: Japanese kanji: no reading library is wired, and uroman's readings
    #: are Chinese ones.
    KANJI_READING_UNAVAILABLE = "kanji_reading_unavailable"
    #: Han characters in a file whose language names no Han reading.
    HAN_READING_UNKNOWN = "han_reading_unknown"
    #: The reading has no character in the aligner's dictionary (digits,
    #: symbols, a romanizer that returned nothing alignable).
    NO_DICTIONARY_LETTER = "no_dictionary_letter"


@dataclass(frozen=True, slots=True, init=False)
class Heard(_FactoryAdmission):
    """A word the aligner can hear: its labels hold at least one real letter.

    Minted only by :class:`MmsAlphabet`, which is the only code that knows
    which labels are letters, so an all-wildcard word cannot be heard.
    ``source`` is the requested (CHAT) word, never its romanization.
    """

    source: str
    labels: tuple[int, ...]


@dataclass(frozen=True, slots=True, init=False)
class Unheard(_FactoryAdmission):
    """A word the aligner cannot hear: one wildcard slot, never a timing.

    The slot gives its audio somewhere to go, so its neighbours are not
    stretched over it; where CTC puts the wildcard is not a measurement of
    the word, so it is never reported as one.
    """

    source: str
    reason: UnreadableReason
    labels: tuple[int, ...]


type MmsReading = Heard | Unheard


@dataclass(frozen=True, slots=True, init=False)
class MmsAlphabet(_FactoryAdmission):
    """One admitted immutable model alphabet, shared by planning and execution.

    It is also the only mint of :data:`MmsReading`: whether a word is heard
    is a property of its labels in this alphabet.
    """

    labels: Mapping[str, int]
    wildcard: int

    @classmethod
    def admit(cls, dictionary: Mapping[str, int]) -> MmsAlphabet:
        labels = dict(dictionary)
        if any(type(label) is not int or label < 0 for label in labels.values()):
            raise ValueError("MMS vocabulary has an invalid label id")
        if "*" not in labels or labels["*"] <= 0:
            raise ValueError("MMS vocabulary must name a nonblank wildcard label")
        value = object.__new__(cls)
        object.__setattr__(value, "labels", MappingProxyType(labels))
        object.__setattr__(value, "wildcard", labels["*"])
        return value

    def hear_written(self, source: str, text: str) -> MmsReading:
        """``text`` as written: a character outside the dictionary is the
        wildcard (the aligner hears "some sound here"), as it always was for
        Latin-script words such as ``niño``."""
        return self._hear(
            source, (self.labels.get(c, self.wildcard) for c in text.lower())
        )

    def hear_romanized(self, source: str, text: str) -> MmsReading:
        """A romanizer's output: a character outside the dictionary is
        dropped, as the MMS training text was filtered (arXiv 2305.13516,
        3.1.4: lowercase, "retain only a to z characters as well as the
        apostrophe")."""
        return self._hear(
            source, (self.labels[c] for c in text.lower() if c in self.labels)
        )

    def unheard(self, source: str, reason: UnreadableReason) -> Unheard:
        value = object.__new__(Unheard)
        object.__setattr__(value, "source", source)
        object.__setattr__(value, "reason", reason)
        object.__setattr__(value, "labels", (self.wildcard,))
        return value

    def _hear(self, source: str, labels: Iterable[int]) -> MmsReading:
        # CTC's blank (0) is never a target label.
        kept = tuple(label for label in labels if label != 0)
        if all(label == self.wildcard for label in kept):
            return self.unheard(source, UnreadableReason.NO_DICTIONARY_LETTER)
        value = object.__new__(Heard)
        object.__setattr__(value, "source", source)
        object.__setattr__(value, "labels", kept)
        return value


@dataclass(frozen=True, slots=True, init=False)
class MmsTargetSequence(_FactoryAdmission):
    """One ordered label sequence owning its partition into requested words."""

    words: tuple[MmsReading, ...]

    @classmethod
    def from_words(cls, words: Sequence[MmsReading]) -> MmsTargetSequence:
        if not words:
            raise ValueError("MMS targets require requested words")
        value = object.__new__(cls)
        object.__setattr__(value, "words", tuple(words))
        return value

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(label for word in self.words for label in word.labels)

    @property
    def word_lengths(self) -> tuple[int, ...]:
        return tuple(len(word.labels) for word in self.words)

    def bind_spans[Span](self, spans: Sequence[Span]) -> MmsAlignedWords[Span]:
        """Admit the native result once, before constructing word intervals."""
        return MmsAlignedWords._admit(self, spans)

    @property
    def minimum_frames(self) -> int:
        ids = self.ids
        repeats = sum(left == right for left, right in pairwise(ids))
        return len(ids) + repeats


@dataclass(frozen=True, slots=True, init=False)
class HeardSpans[Span](_FactoryAdmission):
    """A heard word paired with all and only its native label spans."""

    word: Heard
    spans: tuple[Span, ...]


@dataclass(frozen=True, slots=True, init=False)
class MmsAlignedWords[Span](_FactoryAdmission):
    """The complete native population, partitioned by the prepared targets.

    An unheard word's spans are consumed (they are part of the population)
    and discarded: they place a wildcard, not the word.
    """

    words: tuple[HeardSpans[Span] | Unheard, ...]

    @classmethod
    def _admit(
        cls, targets: MmsTargetSequence, spans: Sequence[Span]
    ) -> MmsAlignedWords[Span]:
        if len(spans) != len(targets.ids):
            raise ModelOutputInvalidError(
                "CTC label population mismatch: "
                f"requested {len(targets.ids)}, received {len(spans)}"
            )
        words: list[HeardSpans[Span] | Unheard] = []
        start = 0
        for word in targets.words:
            end = start + len(word.labels)
            match word:
                case Heard():
                    aligned = object.__new__(HeardSpans)
                    object.__setattr__(aligned, "word", word)
                    object.__setattr__(aligned, "spans", tuple(spans[start:end]))
                    words.append(aligned)
                case Unheard():
                    words.append(word)
                case _:
                    assert_never(word)
            start = end
        value = object.__new__(cls)
        object.__setattr__(value, "words", tuple(words))
        return value


@dataclass(frozen=True, slots=True, init=False)
class AdmittedCtcShape(_FactoryAdmission):
    """Labels paired with an encoder population that can contain their path.

    This establishes CTC shape feasibility, not acoustic accuracy or a host
    memory grant. The native-workspace quantity excludes already-produced
    emissions, input/target tensors and Python output shaping.
    """

    targets: MmsTargetSequence
    frames: int
    scalar_bytes: int

    @classmethod
    def admit(
        cls, targets: MmsTargetSequence, *, frames: int, classes: int, scalar_bytes: int
    ) -> AdmittedCtcShape:
        if frames <= 0 or classes <= 0:
            raise ValueError("CTC encoder dimensions must be positive")
        if scalar_bytes not in {
            torch.float16.itemsize,
            torch.float32.itemsize,
            torch.float64.itemsize,
        }:
            raise ValueError("CPU CTC requires a supported floating-point scalar width")
        if any(label >= classes for label in targets.ids):
            raise ValueError("target label lies outside the encoder vocabulary")
        if frames < targets.minimum_frames:
            raise CtcFrameCapacityError(frames, targets.minimum_frames)
        value = object.__new__(cls)
        object.__setattr__(value, "targets", targets)
        object.__setattr__(value, "frames", frames)
        object.__setattr__(value, "scalar_bytes", scalar_bytes)
        return value

    @property
    def native_workspace_bytes(self) -> int:
        states = 2 * len(self.targets.ids) + 1
        alpha_rows = 2 * states * self.scalar_bytes
        backpointers = self.frames * states * torch.int8.itemsize
        paths = self.frames * torch.int64.itemsize
        return alpha_rows + backpointers + paths
