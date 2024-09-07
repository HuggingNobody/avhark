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


def test_character_error_rate_chinese() -> None:
    assert abs(character_error_rate("今天天气好", "今天天气坏") - 0.2) < 1e-9


def test_align_counts_decomposition() -> None:
    counts = align_counts(list("abcd"), list("abxd"))
    assert counts.substitutions == 1
    assert counts.hits == 3
    assert counts.errors == 1
    assert counts.total_ref == 4


def test_align_counts_insertion() -> None:
    counts = align_counts(list("abc"), list("abxc"))
    assert counts.insertions == 1
    assert counts.hits == 3


def test_diarization_error_rate_perfect() -> None:
    ref = np.array([0, 0, 1, 1, 2, 2])
    # 假设标签是参考的一个排列（标签置换不应算错）
    hyp = np.array([2, 2, 0, 0, 1, 1])
    assert diarization_error_rate(ref, hyp) == 0.0


def test_diarization_error_rate_empty() -> None:
    assert diarization_error_rate(np.array([]), np.array([])) == 0.0


def test_diarization_error_rate_half_wrong() -> None:
    ref = np.array([0, 0, 1, 1])
    hyp = np.array([0, 0, 0, 0])
    der = diarization_error_rate(ref, hyp)
    assert 0.0 < der <= 0.5 + 1e-9
