"""Shared fixtures and test doubles for Cantonese engine tests."""

from __future__ import annotations

import pathlib

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
CLIP_MP3 = FIXTURES / "05b_clip.mp3"
CLIP_WAV = FIXTURES / "05b_clip.wav"


@pytest.fixture
def pc_real():
    """Provide the real pycantonese module for jyutping tests.

    PyCantonese is a fast pure-Python library, no reason to fake it.
    Tests using this fixture exercise the actual jyutping dictionary.
    """
    import pycantonese

    return pycantonese
