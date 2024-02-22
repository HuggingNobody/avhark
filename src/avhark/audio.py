"""音频信号处理：分帧、加窗、短时傅里叶变换与对数梅尔 / MFCC 特征。

本模块只依赖 NumPy，实现视听语音理解所需的前端声学特征。所有函数都以
``float`` 波形（一维数组，取值大致在 ``[-1, 1]``）作为输入，采样率默认为
16 kHz —— 这是绝大多数唇读 / AV-ASR 语料的标准采样率。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "preemphasis",
    "frame_signal",
    "hann_window",
    "stft_magnitude",
]

_EPS = 1e-10

def preemphasis(signal: NDArray[np.floating], coeff: float = 0.97) -> NDArray[np.float64]:
    """一阶预加重滤波器，提升高频分量，抵消语音谱的 -6 dB/oct 斜率。"""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return sig
    return np.append(sig[0], sig[1:] - coeff * sig[:-1])


def frame_signal(
    signal: NDArray[np.floating],
    frame_length: int,
    hop_length: int,
) -> NDArray[np.float64]:
    """把一维波形切成形如 ``(n_frames, frame_length)`` 的重叠帧矩阵。

    末尾不足一帧的样本会被丢弃，这与 STFT 的常规做法一致。
    """
    sig = np.asarray(signal, dtype=np.float64)
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length 与 hop_length 必须为正整数")
    if sig.size < frame_length:
        return np.empty((0, frame_length), dtype=np.float64)
    n_frames = 1 + (sig.size - frame_length) // hop_length
    idx = np.arange(frame_length)[None, :] + hop_length * np.arange(n_frames)[:, None]
    return sig[idx]


def hann_window(size: int) -> NDArray[np.float64]:
    """周期性 Hann 窗，与 STFT 的 ``fftbins=True`` 约定一致。"""
    if size <= 1:
        return np.ones(max(size, 0), dtype=np.float64)
    n = np.arange(size, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / size)


def stft_magnitude(
    signal: NDArray[np.floating],
    frame_length: int = 400,
    hop_length: int = 160,
    n_fft: int | None = None,
) -> NDArray[np.float64]:
    """返回 STFT 幅度谱，形状为 ``(n_frames, n_fft // 2 + 1)``。"""
    n_fft = n_fft or frame_length
    frames = frame_signal(signal, frame_length, hop_length)
    if frames.shape[0] == 0:
        return np.empty((0, n_fft // 2 + 1), dtype=np.float64)
    windowed = frames * hann_window(frame_length)[None, :]
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    return np.abs(spectrum)


