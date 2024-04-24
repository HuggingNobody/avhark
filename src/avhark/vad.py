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
    "energy_vad",
    "audiovisual_vad",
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


def energy_vad(
    signal: NDArray[np.floating],
    frame_length: int = 400,
    hop_length: int = 160,
    energy_percentile: float = 40.0,
    flatness_threshold: float = 0.5,
) -> NDArray[np.int64]:
    """能量 + 谱平坦度双准则 VAD，返回每帧 0/1 标签。

    自适应能量门限取自该段能量分布的分位数，因此对整体音量不敏感；再用
    谱平坦度剔除类噪声帧。
    """
    energy = short_time_energy(signal, frame_length, hop_length)
    if energy.size == 0:
        return np.empty(0, dtype=np.int64)
    flat = spectral_flatness(signal, frame_length, hop_length)
    thr = np.percentile(energy, energy_percentile)
    speech = (energy > thr) & (flat < flatness_threshold)
    return smooth_labels(speech.astype(np.int64))


def audiovisual_vad(
    signal: NDArray[np.floating],
    lip_motion_energy: NDArray[np.floating],
    frame_length: int = 400,
    hop_length: int = 160,
    motion_weight: float = 0.5,
) -> NDArray[np.int64]:
    """视听融合 VAD：把声学 VAD 与唇动能量结合。

    ``lip_motion_energy`` 是逐视频帧的唇部运动能量，会被重采样到声学帧栅格。
    当环境嘈杂、声学线索不可靠时，唇动能提供互补证据。
    """
    acoustic = energy_vad(signal, frame_length, hop_length).astype(np.float64)
    if acoustic.size == 0:
        return np.empty(0, dtype=np.int64)
    motion = np.asarray(lip_motion_energy, dtype=np.float64)
    if motion.size == 0:
        return smooth_labels(acoustic.astype(np.int64))
    idx = np.linspace(0, motion.size - 1, acoustic.size)
    motion_rs = np.interp(idx, np.arange(motion.size), motion)
    if motion_rs.max() > motion_rs.min():
        motion_rs = (motion_rs - motion_rs.min()) / (motion_rs.max() - motion_rs.min())
    score = (1.0 - motion_weight) * acoustic + motion_weight * motion_rs
    return smooth_labels((score > 0.5).astype(np.int64))
