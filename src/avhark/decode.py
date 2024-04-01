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
    "greedy_decode",
    "collapse_repeats",
    "beam_search_decode",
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


def beam_search_decode(
    log_probs: NDArray[np.floating],
    beam_width: int = 8,
    blank: int = 0,
) -> list[int]:
    """带前缀合并的 CTC beam search。

    在每一帧维护若干候选前缀，分别累计“以 blank 结尾”和“以非 blank 结尾”
    的对数概率，从而正确处理重复标签的折叠。相比贪心解码，在低信噪比下
    通常能取回若干被 argmax 丢掉的正确假设。
    """
    arr = np.asarray(log_probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("log_probs 必须是二维 (T, V)")
    if arr.shape[0] == 0:
        return []
    t_len, vocab = arr.shape

    # beams: prefix(tuple) -> (log_prob_blank, log_prob_non_blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(t_len):
        next_beams: dict[tuple[int, ...], tuple[float, float]] = defaultdict(
            lambda: (-math.inf, -math.inf)
        )
        for prefix, (p_b, p_nb) in beams.items():
            for sym in range(vocab):
                p = arr[t, sym]
                if sym == blank:
                    nb, nnb = next_beams[prefix]
                    nb = _log_sum_exp(nb, _log_sum_exp(p_b, p_nb) + p)
                    next_beams[prefix] = (nb, nnb)
                    continue
                if prefix and sym == prefix[-1]:
                    # 与前缀末尾相同：不扩展（沿用非 blank 概率）
                    nb, nnb = next_beams[prefix]
                    nnb = _log_sum_exp(nnb, p_nb + p)
                    next_beams[prefix] = (nb, nnb)
                    # 扩展需先经过 blank
                    new_prefix = prefix + (sym,)
                    xb, xnb = next_beams[new_prefix]
                    xnb = _log_sum_exp(xnb, p_b + p)
                    next_beams[new_prefix] = (xb, xnb)
                else:
                    new_prefix = prefix + (sym,)
                    xb, xnb = next_beams[new_prefix]
                    xnb = _log_sum_exp(xnb, _log_sum_exp(p_b, p_nb) + p)
                    next_beams[new_prefix] = (xb, xnb)

        scored = sorted(
            next_beams.items(),
            key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
            reverse=True,
        )
        beams = dict(scored[:beam_width])

    best_prefix = max(beams.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]))[0]
    return list(best_prefix)
