"""声学事件理解：多标签事件打分与时间轴上的事件检测。

除了识别“说了什么”和“谁说的”，视听理解还关心场景中发生了哪些声学
事件（关门、掌声、犬吠、背景音乐等）。本模块提供一个轻量的原型匹配式
事件标注器：把逐帧特征与各事件的原型（模板）比对，输出多标签概率与
时间轴上的事件片段。它既是一个可用的弱基线，也定义了清晰的接口，方便
后续替换为学习式分类头。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "EventTagger",
    "frames_to_events",
]

_EPS = 1e-10


def _l2_normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (norm + _EPS)


class EventTagger:
    """基于原型（prototype）的多标签声学事件标注器。

    每个事件类别对应一个特征原型向量（例如若干示例帧的平均特征）。给定
    逐帧特征，标注器用余弦相似度打分，经 softmax / sigmoid 得到概率。这个
    最近邻式设计无需训练即可给出合理基线，也便于小样本扩充新事件。
    """

    def __init__(
        self,
        prototypes: Mapping[str, NDArray[np.floating]],
        temperature: float = 10.0,
    ) -> None:
        if not prototypes:
            raise ValueError("至少需要一个事件原型")
        if temperature <= 0:
            raise ValueError("temperature 必须为正")
        self.labels: list[str] = list(prototypes.keys())
        mat = np.stack([np.asarray(prototypes[k], dtype=np.float64) for k in self.labels], axis=0)
        self._protos = _l2_normalize(mat)
        self.temperature = float(temperature)

    @property
    def n_events(self) -> int:
        return len(self.labels)

    @classmethod
    def from_examples(
        cls,
        examples: Mapping[str, Sequence[NDArray[np.floating]]],
        temperature: float = 10.0,
    ) -> EventTagger:
        """从每个类别的若干示例帧构造原型（取平均）。"""
        protos = {}
        for label, feats in examples.items():
            stack = np.stack([np.asarray(f, dtype=np.float64) for f in feats], axis=0)
            protos[label] = stack.mean(axis=0)
        return cls(protos, temperature=temperature)

    def score(self, features: NDArray[np.floating]) -> NDArray[np.float64]:
        """返回逐帧、逐事件的相似度得分矩阵 ``(T, n_events)``。"""
        feat = _l2_normalize(np.asarray(features, dtype=np.float64))
        if feat.ndim == 1:
            feat = feat[None, :]
        return feat @ self._protos.T

    def predict_proba(self, features: NDArray[np.floating]) -> NDArray[np.float64]:
        """多标签概率：对每个事件独立做温度缩放的 sigmoid。"""
        scores = self.score(features) * self.temperature
        return 1.0 / (1.0 + np.exp(-scores))

    def predict(
        self,
        features: NDArray[np.floating],
        threshold: float = 0.5,
    ) -> NDArray[np.int64]:
        """多标签硬判决，返回 ``(T, n_events)`` 的 0/1 矩阵。"""
        return (self.predict_proba(features) >= threshold).astype(np.int64)


def frames_to_events(
    predictions: NDArray[np.integer],
    labels: Sequence[str],
    hop_seconds: float = 0.01,
    min_frames: int = 3,
) -> list[tuple[float, float, str]]:
    """把逐帧多标签判决转成 ``(start_sec, end_sec, label)`` 事件列表。

    对每个事件通道独立地寻找连续为 1 的区间，过短的区间被丢弃以抑制抖动。
    """
    pred = np.asarray(predictions, dtype=np.int64)
    if pred.ndim != 2:
        raise ValueError("predictions 必须是二维 (T, n_events)")
    events: list[tuple[float, float, str]] = []
    for e, label in enumerate(labels):
        col = pred[:, e]
        start = None
        for t in range(len(col) + 1):
            active = t < len(col) and col[t] == 1
            if active and start is None:
                start = t
            elif not active and start is not None:
                if t - start >= min_frames:
                    events.append((start * hop_seconds, t * hop_seconds, label))
                start = None
    events.sort(key=lambda x: x[0])
    return events
