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


