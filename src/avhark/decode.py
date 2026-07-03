"""CTC 解码：从逐帧后验概率还原字符 / 音素序列。

AV-ASR 的声学 / 视听模型通常输出逐帧的 CTC 后验，需要一个解码器把带
空白符（blank）的帧级预测折叠成最终标签序列。本模块实现贪心解码与
带前缀合并的 beam search，均为纯 NumPy 实现，便于在无 GPU 环境下评测。
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "collapse_repeats",
    "greedy_decode",
]

def collapse_repeats(indices: list[int], blank: int = 0) -> list[int]:
    """CTC 折叠：合并连续重复标签并删除空白符。"""
    out: list[int] = []
    prev = None
    for idx in indices:
        if idx != prev and idx != blank:
            out.append(idx)
        prev = idx
    return out


def greedy_decode(log_probs: NDArray[np.floating], blank: int = 0) -> list[int]:
    """贪心（best-path）CTC 解码：逐帧取 argmax 后折叠。

    ``log_probs`` 形状为 ``(T, V)``，``V`` 为词表大小（含 blank）。
    """
    arr = np.asarray(log_probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("log_probs 必须是二维 (T, V)")
    if arr.shape[0] == 0:
        return []
    best = np.argmax(arr, axis=1).tolist()
    return collapse_repeats(best, blank=blank)


def _log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


