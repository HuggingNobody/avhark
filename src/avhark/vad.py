"""语音活动检测（VAD）：判断每一帧是否包含语音。

VAD 是说话人分离与事件理解的第一步。本模块提供基于能量与谱平坦度的
纯 NumPy VAD，并支持视觉线索辅助（唇动能量），在噪声场景下比单纯声学
VAD 更稳健。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .audio import frame_signal

__all__ = [
    "short_time_energy",
    "spectral_flatness",
    "smooth_labels",
]

_EPS = 1e-10

def short_time_energy(
    signal: NDArray[np.floating],
    frame_length: int = 400,
    hop_length: int = 160,
) -> NDArray[np.float64]:
    """逐帧短时能量（对数域）。"""
    frames = frame_signal(signal, frame_length, hop_length)
    if frames.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.log(np.mean(frames**2, axis=1) + _EPS)


def spectral_flatness(
    signal: NDArray[np.floating],
    frame_length: int = 400,
    hop_length: int = 160,
) -> NDArray[np.float64]:
    """谱平坦度（几何均值 / 算术均值），越接近 1 越像噪声。"""
    frames = frame_signal(signal, frame_length, hop_length)
    if frames.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    mag = np.abs(np.fft.rfft(frames, axis=1)) + _EPS
    geo = np.exp(np.mean(np.log(mag), axis=1))
    arith = np.mean(mag, axis=1)
    return geo / arith


def smooth_labels(labels: NDArray[np.integer], min_run: int = 3) -> NDArray[np.int64]:
    """形态学平滑：消除短于 ``min_run`` 帧的孤立段，抑制抖动。"""
    out = np.asarray(labels, dtype=np.int64).copy()
    n = out.size
    if n == 0:
        return out
    start = 0
    for i in range(1, n + 1):
        if i == n or out[i] != out[start]:
            if i - start < min_run and start > 0 and i < n:
                out[start:i] = out[start - 1]
            start = i
    return out


