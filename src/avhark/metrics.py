"""评测指标：词错误率 / 字错误率（WER/CER）与说话人分离错误率（DER）。

视听语音理解涉及两类任务：识别（用 WER/CER 衡量）与说话人 / 事件理解
（用 DER、准确率等衡量）。本模块提供纯 NumPy 的编辑距离与分段匹配实现，
不依赖任何外部评测工具。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "edit_distance",
    "word_error_rate",
    "character_error_rate",
    "AlignmentCounts",
    "align_counts",
]

def edit_distance(ref: Sequence[object], hyp: Sequence[object]) -> int:
    """Levenshtein 编辑距离（插入 / 删除 / 替换代价均为 1）。"""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


class AlignmentCounts:
    """记录一次对齐中的替换 / 删除 / 插入 / 命中数量。"""

    __slots__ = ("substitutions", "deletions", "insertions", "hits")

    def __init__(self, substitutions: int, deletions: int, insertions: int, hits: int) -> None:
        self.substitutions = substitutions
        self.deletions = deletions
        self.insertions = insertions
        self.hits = hits

    @property
    def total_ref(self) -> int:
        return self.substitutions + self.deletions + self.hits

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __repr__(self) -> str:  # pragma: no cover - 便于调试
        return (
            f"AlignmentCounts(S={self.substitutions}, D={self.deletions}, "
            f"I={self.insertions}, H={self.hits})"
        )


def align_counts(ref: Sequence[object], hyp: Sequence[object]) -> AlignmentCounts:
    """回溯编辑距离路径，统计 S/D/I/H，供 WER 分解使用。"""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int64)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)

    i, j = n, m
    sub = dele = ins = hit = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i, j] == dp[i - 1, j - 1] + cost:
                if cost == 0:
                    hit += 1
                else:
                    sub += 1
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            dele += 1
            i -= 1
            continue
        ins += 1
        j -= 1
    return AlignmentCounts(sub, dele, ins, hit)


def word_error_rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    """词错误率 = (S + D + I) / N_ref。参考为空时约定错误率为 0/1。"""
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0
    return edit_distance(ref, hyp) / len(ref)


def character_error_rate(ref: str, hyp: str) -> float:
    """字错误率：在字符层面计算编辑距离比率，适合中文等无空格文本。"""
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.0
    return edit_distance(list(ref), list(hyp)) / len(ref)


