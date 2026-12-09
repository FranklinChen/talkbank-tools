"""Cantonese readings for MMS forced alignment: hanzi to jyutping.

A ``yue`` worker's MMS reader (``batchalign.inference.mms_reading``) reads
each Han word through :func:`_hanzi_to_jyutping`: tone-stripped jyutping,
syllables joined with apostrophes. Both the default ``wav2vec`` engine and
the ``cantonese`` engine use that one reader; until 2026-12-09 the
``cantonese`` engine had its own host here, which romanized only Han and only
for ``yue``, and sent every other non-Latin word raw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, assert_never

from batchalign.inference._admission import _FactoryAdmission
from batchalign.worker._model_errors import ModelOutputInvalidError


class _PyCantonese(Protocol):
    def characters_to_jyutping(self, text: str) -> list[tuple[str, str | None]]: ...


def load_pycantonese() -> _PyCantonese:
    """PyCantonese, or an error that says how to get it."""
    try:
        import pycantonese
    except ImportError as exc:
        raise ImportError(
            "Cantonese FA dependency 'pycantonese' is missing from this "
            "environment. Reinstall batchalign3 or install pycantonese."
        ) from exc
    return pycantonese


# ---------------------------------------------------------------------------
# Jyutping conversion
# ---------------------------------------------------------------------------


class RomanizationCoverageError(ModelOutputInvalidError):
    """The romanizer's result cannot account for the requested source word."""


@dataclass(frozen=True, slots=True)
class _PronouncedSpan:
    source: str
    syllables: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _UnmappedSpan:
    source: str


type _RomanizationSpan = _PronouncedSpan | _UnmappedSpan


@dataclass(frozen=True, slots=True, init=False)
class _CoveredRomanization(_FactoryAdmission):
    """An ordered partition whose source concatenates to the complete word."""

    spans: tuple[_RomanizationSpan, ...]

    @classmethod
    def admit(cls, text: str, observations: object) -> _CoveredRomanization:
        if not isinstance(observations, list):
            raise RomanizationCoverageError("romanizer source spans are not a list")
        spans: list[_RomanizationSpan] = []
        for observation in observations:
            if not isinstance(observation, tuple) or len(observation) != 2:
                raise RomanizationCoverageError(
                    "romanizer returned a malformed source span"
                )
            source, pronunciation = observation
            if not isinstance(source, str) or not source:
                raise RomanizationCoverageError(
                    "romanizer returned an empty or malformed source"
                )
            match pronunciation:
                case None:
                    spans.append(_UnmappedSpan(source))
                case str():
                    # Only a pronunciation has tone digits. Unmapped source
                    # text is retained verbatim, never normalized as Jyutping.
                    syllables = tuple(
                        re.sub(r"[0-9]", "", part) for part in pronunciation.split()
                    )
                    if not syllables or any(not part for part in syllables):
                        raise RomanizationCoverageError(
                            "romanizer returned an empty pronunciation"
                        )
                    spans.append(_PronouncedSpan(source, syllables))
                case _:
                    raise RomanizationCoverageError(
                        "romanizer returned a malformed pronunciation"
                    )
        if "".join(span.source for span in spans) != text:
            raise RomanizationCoverageError(
                "romanizer source spans do not cover the requested word"
            )
        value = object.__new__(cls)
        object.__setattr__(value, "spans", tuple(spans))
        return value

    def render(self) -> str:
        labels: list[str] = []
        for span in self.spans:
            match span:
                case _PronouncedSpan(syllables=syllables):
                    labels.extend(syllables)
                case _UnmappedSpan(source=source):
                    labels.append(source)
                case _:
                    assert_never(span)
        return "'".join(labels)


def _hanzi_to_jyutping(pc: _PyCantonese, text: str) -> str:
    """Convert Cantonese hanzi token to MMS-alignment jyutping form.

    - Uses ``pycantonese.characters_to_jyutping()`` to obtain romanization.
    - Strips tone digits (0-9).
    - Separates every SYLLABLE with an apostrophe (``"gwong'dung'waa"``).
    - Unknown characters (where pycantonese returns ``None``) pass through
      unchanged.

    Every returned source span must reconstruct the complete requested word.
    An explicitly unmapped span passes through; malformed or missing source
    data is a model-output refusal rather than a guessed successful conversion.

    THE SYLLABLE GUARANTEE REQUIRES pycantonese >= 5, which is why the floor in
    ``pyproject.toml`` is not decorative. Under 4.x this function claimed the
    same guarantee and could not deliver it: ``characters_to_jyutping`` ran the
    syllables of a single word together (``'gwong2dung1waa2'``) and separated
    only what its own segmenter split, so an apostrophe marked a WORD boundary
    that pycantonese happened to find, not a syllable. The result was
    inconsistent in a way no caller could see or predict: ``你好`` segmented
    into two words and romanized as ``nei'hou``, while ``廣東話`` stayed one
    word and became ``gwongdungwaa``. Both are single CHAT words here, since
    this is called once per word.

    5.0.0 space-separates syllables within a word, so the whitespace collapse
    below now marks exactly what this docstring always said it did.
    """
    if not text:
        return text
    return _CoveredRomanization.admit(text, pc.characters_to_jyutping(text)).render()


__all__ = [
    "_hanzi_to_jyutping",
    "load_pycantonese",
]
