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
    "mel_filterbank",
    "log_mel_spectrogram",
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


def _hz_to_mel(hz: NDArray[np.float64]) -> NDArray[np.float64]:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 40,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> NDArray[np.float64]:
    """构造 ``(n_mels, n_fft // 2 + 1)`` 的三角梅尔滤波器组矩阵。"""
    fmax = fmax if fmax is not None else sr / 2.0
    if fmax > sr / 2.0:
        raise ValueError("fmax 不能超过奈奎斯特频率")
    mel_pts = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        right = min(right, n_fft // 2)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return fb


def log_mel_spectrogram(
    signal: NDArray[np.floating],
    sr: int = 16000,
    frame_length: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> NDArray[np.float64]:
    """计算对数梅尔谱，是 AV-ASR 声学分支最常用的输入特征。

    返回形状 ``(n_frames, n_mels)``，数值为自然对数功率。
    """
    mag = stft_magnitude(signal, frame_length, hop_length, n_fft=frame_length)
    if mag.shape[0] == 0:
        return np.empty((0, n_mels), dtype=np.float64)
    power = mag**2
    fb = mel_filterbank(sr, frame_length, n_mels, fmin, fmax)
    mel = power @ fb.T
    return np.log(mel + _EPS)


