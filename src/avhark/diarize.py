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
    "agglomerative_cluster",
    "segments_from_labels",
    "diarize",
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


def agglomerative_cluster(
    embeddings: NDArray[np.floating],
    n_clusters: int | None = None,
    distance_threshold: float = 0.5,
) -> NDArray[np.int64]:
    """平均连接（average-linkage）凝聚层次聚类。

    可指定目标簇数 ``n_clusters``；若为 ``None``，则用 ``distance_threshold``
    自动决定说话人数量——这在真实场景中更实用，因为说话人数往往未知。
    """
    emb = _l2_normalize(np.asarray(embeddings, dtype=np.float64))
    n = emb.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    clusters: list[list[int]] = [[i] for i in range(n)]
    sim = emb @ emb.T
    dist = 1.0 - sim

    def cluster_distance(a: list[int], b: list[int]) -> float:
        sub = dist[np.ix_(a, b)]
        return float(sub.mean())

    while len(clusters) > 1:
        best = (float("inf"), -1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = cluster_distance(clusters[i], clusters[j])
                if d < best[0]:
                    best = (d, i, j)
        d, i, j = best
        if n_clusters is not None:
            if len(clusters) <= n_clusters:
                break
        elif d > distance_threshold:
            break
        clusters[i].extend(clusters[j])
        clusters.pop(j)

    labels = np.zeros(n, dtype=np.int64)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid
    return labels


def segments_from_labels(
    labels: NDArray[np.integer],
    hop_seconds: float = 0.01,
) -> list[tuple[float, float, int]]:
    """把逐帧说话人标签转成 ``(start_sec, end_sec, speaker)`` 片段列表。"""
    lab = np.asarray(labels, dtype=np.int64)
    if lab.size == 0:
        return []
    segments: list[tuple[float, float, int]] = []
    start = 0
    for i in range(1, lab.size + 1):
        if i == lab.size or lab[i] != lab[start]:
            segments.append((start * hop_seconds, i * hop_seconds, int(lab[start])))
            start = i
    return segments


def diarize(
    embeddings: NDArray[np.floating],
    n_speakers: int | None = None,
    distance_threshold: float = 0.5,
    hop_seconds: float = 0.01,
) -> list[tuple[float, float, int]]:
    """端到端说话人分离：逐帧嵌入 → 聚类 → 时间片段。"""
    labels = agglomerative_cluster(embeddings, n_speakers, distance_threshold)
    return segments_from_labels(labels, hop_seconds)
