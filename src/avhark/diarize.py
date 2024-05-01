"""说话人分离：把一段语音切分成同质片段并聚类到说话人。

“谁在何时说话”是视听语音理解的关键子任务。本模块提供：基于嵌入相似度
的变化点检测、凝聚层次聚类，以及把两者串起来的端到端分离流水线。全部
纯 NumPy 实现，输入为逐帧说话人嵌入（可来自任意编码器）。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "cosine_similarity_matrix",
    "detect_change_points",
]

_EPS = 1e-10

def _l2_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + _EPS)


def cosine_similarity_matrix(embeddings: NDArray[np.floating]) -> NDArray[np.float64]:
    """成对余弦相似度矩阵，形状 ``(N, N)``。"""
    emb = _l2_normalize(np.asarray(embeddings, dtype=np.float64))
    return emb @ emb.T


def detect_change_points(
    embeddings: NDArray[np.floating],
    window: int = 5,
    threshold: float = 0.4,
) -> list[int]:
    """基于相邻窗口嵌入均值的余弦距离检测说话人变化点。

    返回变化点的帧下标列表，用于把连续语音切成同质片段。
    """
    emb = np.asarray(embeddings, dtype=np.float64)
    n = emb.shape[0]
    if n < 2 * window:
        return []
    changes: list[int] = []
    for t in range(window, n - window):
        left = emb[t - window : t].mean(axis=0)
        right = emb[t : t + window].mean(axis=0)
        left = left / (np.linalg.norm(left) + _EPS)
        right = right / (np.linalg.norm(right) + _EPS)
        dist = 1.0 - float(left @ right)
        if dist > threshold:
            changes.append(t)
    # 抑制彼此过近的变化点
    pruned: list[int] = []
    for c in changes:
        if not pruned or c - pruned[-1] >= window:
            pruned.append(c)
    return pruned


