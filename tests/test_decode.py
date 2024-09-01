"""CTC 解码测试。"""

from __future__ import annotations

import numpy as np

from avhark.decode import beam_search_decode, collapse_repeats, greedy_decode


def _one_hot_log_probs(path: list[int], vocab: int) -> np.ndarray:
    lp = np.full((len(path), vocab), -10.0)
    for t, sym in enumerate(path):
        lp[t, sym] = 0.0
    return lp


def test_collapse_repeats_basic() -> None:
    assert collapse_repeats([0, 1, 1, 0, 2, 2, 2, 0], blank=0) == [1, 2]


def test_collapse_repeats_all_blank() -> None:
    assert collapse_repeats([0, 0, 0], blank=0) == []


def test_greedy_decode_empty() -> None:
    assert greedy_decode(np.empty((0, 5))) == []


def test_greedy_decode_recovers_path() -> None:
    # 帧路径 blank,a,a,blank,b -> [a, b]  (a=1, b=2, blank=0)
    lp = _one_hot_log_probs([0, 1, 1, 0, 2], vocab=3)
    assert greedy_decode(lp) == [1, 2]


def test_beam_search_empty() -> None:
    assert beam_search_decode(np.empty((0, 4))) == []


def test_beam_matches_greedy_on_clean() -> None:
    lp = _one_hot_log_probs([0, 1, 1, 0, 2, 3, 0], vocab=4)
    assert beam_search_decode(lp, beam_width=4) == greedy_decode(lp)


def test_beam_handles_repeated_labels() -> None:
    # a,a 中间没有 blank，应折叠为单个 a；再经 blank 后的 a 是新的 a
    lp = _one_hot_log_probs([1, 1, 0, 1], vocab=2)
    out = beam_search_decode(lp, beam_width=4)
    assert out == [1, 1]


def test_beam_search_width_one_is_greedyish() -> None:
    lp = _one_hot_log_probs([0, 1, 0, 2], vocab=3)
    out = beam_search_decode(lp, beam_width=1)
    assert out == [1, 2]
