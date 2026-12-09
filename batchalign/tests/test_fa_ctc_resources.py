"""CTC admission is expressed in actual labels, repeats, frames and bytes."""

from __future__ import annotations

import pytest
import torch

from batchalign.inference.fa_ctc_resources import (
    AdmittedCtcShape,
    CtcFrameCapacityError,
    MmsAlphabet,
    MmsTargetSequence,
    Unheard,
    UnreadableReason,
)

ALPHABET = MmsAlphabet.admit({"-": 0, "a": 1, "b": 2, "*": 3})


def _written(*words: str, alphabet: MmsAlphabet = ALPHABET) -> MmsTargetSequence:
    """Latin words read as the worker reads them: as written."""
    return MmsTargetSequence.from_words([alphabet.hear_written(w, w) for w in words])


def test_targets_own_the_same_word_partition_used_for_native_alignment() -> None:
    """Guards: targets keep each word's own label count (the partition native
    spans are bound back by) and the alphabet snapshots its dictionary, so
    a later mutation of the source mapping cannot change labels.
    Kind: policy
    Not a type: the label partition is computed from the readings; the
    types fix that a target holds readings, and this pins the arithmetic
    (ids, lengths, minimum frames with repeats).
    State: none; an authored dictionary mutated after admission.
    Concurrency: none.
    """
    dictionary = {"-": 0, "a": 1, "b": 2, "*": 3}
    alphabet = MmsAlphabet.admit(dictionary)
    dictionary["a"] = 9
    targets = _written("aa", "b", "-", alphabet=alphabet)
    assert targets.ids == (1, 1, 2, 3)
    assert targets.word_lengths == (2, 1, 1)
    assert targets.minimum_frames == 5


def test_actual_ctc_frame_constraint_has_a_distinguishing_boundary() -> None:
    """Guards: CTC admission refuses one frame fewer than labels plus repeats
    require and admits exactly that many.
    Kind: boundary
    Not a type: the frame count is a property of the audio known only at
    admission; the refusal is the typed result, and this pins its
    threshold.
    State: none; an authored alphabet and frame counts.
    Concurrency: none.
    """
    targets = _written("aa", "b")
    with pytest.raises(CtcFrameCapacityError) as failure:
        AdmittedCtcShape.admit(targets, frames=3, classes=4, scalar_bytes=4)
    assert failure.value.available_frames == 3
    assert failure.value.required_frames == 4
    admitted = AdmittedCtcShape.admit(targets, frames=4, classes=4, scalar_bytes=4)
    assert admitted.targets is targets


def test_cpu_native_workspace_comes_from_its_allocation_shapes() -> None:
    """Guards: the native CPU workspace estimate is the sum of the
    allocations the native kernel makes (alpha rows, int8 backpointers, an
    int64 path) and grows with frames.
    Kind: measurement
    Not a type: byte counts are arithmetic over shapes read from the
    native source; a type cannot compute them.
    State: none; an authored alphabet.
    Concurrency: none.
    """
    targets = _written("ab")
    admitted = AdmittedCtcShape.admit(targets, frames=20, classes=4, scalar_bytes=4)
    # Native CPU source: two alpha rows of S=2L+1 scalars; T*S int8
    # backpointers; an int64 path per frame. Sizes are types, not time limits.
    states = 2 * len(targets.ids) + 1
    expected = (
        2 * states * 4 + 20 * states * torch.int8.itemsize + 20 * torch.int64.itemsize
    )
    assert admitted.native_workspace_bytes == expected
    larger = AdmittedCtcShape.admit(targets, frames=40, classes=4, scalar_bytes=4)
    assert larger.native_workspace_bytes > admitted.native_workspace_bytes


def test_missing_requested_words_are_rejected() -> None:
    """Guards: a target sequence of no words is refused at its constructor.
    Kind: boundary
    Not a type: the request's word list arrives as data from Rust; this
    pins the validating constructor's refusal of the empty case.
    State: none.
    Concurrency: none.
    """
    with pytest.raises(ValueError):
        MmsTargetSequence.from_words([])


def test_a_label_outside_the_actual_emission_vocabulary_is_rejected() -> None:
    """Guards: admission refuses a label id the model's emission matrix has
    no column for.
    Kind: boundary
    Not a type: the class count comes from the loaded model at run time,
    not from the alphabet type; this pins the cross-check between the two.
    State: none; an authored alphabet whose label exceeds the class count.
    Concurrency: none.
    """
    targets = _written("a", alphabet=MmsAlphabet.admit({"-": 0, "a": 9, "*": 1}))
    with pytest.raises(ValueError, match="vocabulary"):
        AdmittedCtcShape.admit(targets, frames=20, classes=4, scalar_bytes=4)


@pytest.mark.parametrize(
    "dictionary", [{}, {"*": 0}, {"*": -1}, {"*": 1, "a": -1}, {"*": True}]
)
def test_alphabet_rejects_malformed_native_vocabulary(
    dictionary: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        MmsAlphabet.admit(dictionary)


def test_only_a_word_with_a_real_letter_is_heard() -> None:
    """Guards: the alphabet hears a word only if one of its labels is a real
    letter. Written text keeps an unknown character as the wildcard and
    romanized text drops it; a character mapped to the blank is dropped from
    both; a word left with no real letter (a ``-``,
    digits) is unheard with one wildcard slot whatever its length, so its
    audio is absorbed and it is never timed. Every word keeps its requested
    (source) text.

    Kind: policy
    Not a type: which labels are letters is a property of the loaded model's
    alphabet; this constructor is the only mint of a reading, and this pins
    its decision against an authored alphabet.
    State: none; an authored four-symbol alphabet.
    Concurrency: none.
    """
    heard = ALPHABET.hear_written("a2", "a2")
    blank_inside = ALPHABET.hear_written("a-b", "a-b")
    dropped = ALPHABET.hear_romanized("x", "a 2")
    blank = ALPHABET.hear_written("-", "-")
    digits = ALPHABET.hear_written("12", "12")
    refused = ALPHABET.unheard("y", UnreadableReason.HAN_READING_UNKNOWN)
    assert (heard.labels, dropped.labels) == ((1, 3), (1,))
    # A character the dictionary maps to the CTC blank is dropped, not kept.
    assert blank_inside.labels == (1, 2)
    for word in (blank, digits):
        assert isinstance(word, Unheard)
        assert word.reason is UnreadableReason.NO_DICTIONARY_LETTER
    targets = MmsTargetSequence.from_words([blank, digits, heard, refused])
    assert targets.ids == (3, 3, 1, 3, 3)
    assert [word.source for word in targets.words] == ["-", "12", "a2", "y"]
