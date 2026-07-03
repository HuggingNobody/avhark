"""评测指标测试。"""

from __future__ import annotations

import numpy as np

from avhark.metrics import (
    align_counts,
    character_error_rate,
    diarization_error_rate,
    edit_distance,
    word_error_rate,
)

def test_edit_distance_identical() -> None:
    assert edit_distance("abc", "abc") == 0


def test_edit_distance_empty() -> None:
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3


def test_edit_distance_substitution() -> None:
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_word_error_rate_perfect() -> None:
    assert word_error_rate(["你", "好"], ["你", "好"]) == 0.0


def test_word_error_rate_empty_ref() -> None:
    assert word_error_rate([], []) == 0.0
    assert word_error_rate([], ["a"]) == 1.0


def test_word_error_rate_value() -> None:
    ref = ["a", "b", "c", "d"]
    hyp = ["a", "x", "c", "d"]
    assert abs(word_error_rate(ref, hyp) - 0.25) < 1e-9


