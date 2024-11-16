"""噪声与鲁棒性工具：可控信噪比加噪、混响、掩蔽增强。

视听语音理解的核心卖点之一是“在噪声场景下依然稳健”。本模块提供一组
可复现的退化算子，用于合成受控的噪声条件，既能做数据增强，也能在评测
时刻画模型的鲁棒性曲线（WER-vs-SNR）。所有随机性都通过显式的
``numpy.random.Generator`` 注入，保证实验可复现。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "signal_power",
    "add_noise_at_snr",
    "white_noise",
    "babble_noise",
    "apply_reverb",
    "spec_augment",
]

_EPS = 1e-12


def signal_power(signal: NDArray[np.floating]) -> float:
    """信号平均功率（均方值）。"""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return 0.0
    return float(np.mean(sig**2))


def add_noise_at_snr(
    signal: NDArray[np.floating],
    noise: NDArray[np.floating],
    snr_db: float,
) -> NDArray[np.float64]:
    """按目标信噪比把噪声叠加到语音上。

    噪声会被循环 / 截断到与语音等长，再整体缩放，使得混合后的信噪比恰好
    等于 ``snr_db``。这是构造鲁棒性评测集最常用的一步。
    """
    sig = np.asarray(signal, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if sig.size == 0:
        return sig
    if noise.size == 0:
        return sig.copy()
    reps = int(np.ceil(sig.size / noise.size))
    noise = np.tile(noise, reps)[: sig.size]

    sig_p = signal_power(sig)
    noise_p = signal_power(noise)
    if noise_p < _EPS:
        return sig.copy()
    target_noise_p = sig_p / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_p / noise_p)
    return sig + scale * noise


def white_noise(n_samples: int, rng: np.random.Generator | None = None) -> NDArray[np.float64]:
    """生成高斯白噪声。"""
    rng = rng or np.random.default_rng()
    return rng.standard_normal(n_samples).astype(np.float64)


def babble_noise(
    n_samples: int,
    n_talkers: int = 6,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """合成“人声嘈杂”（babble）噪声：多路带限随机信号叠加。

    babble 是最贴近真实场景、也最难对付的干扰之一，因为它的频谱与目标
    语音高度重叠，正好凸显视觉模态的价值。
    """
    rng = rng or np.random.default_rng()
    mix = np.zeros(n_samples, dtype=np.float64)
    for _ in range(max(n_talkers, 1)):
        raw = rng.standard_normal(n_samples)
        kernel = rng.standard_normal(15)
        kernel /= np.sum(np.abs(kernel)) + _EPS
        mix += np.convolve(raw, kernel, mode="same")
    return mix / np.sqrt(max(n_talkers, 1))


def apply_reverb(
    signal: NDArray[np.floating],
    decay: float = 0.3,
    n_taps: int = 8,
    delay: int = 200,
) -> NDArray[np.float64]:
    """用一个简易的指数衰减脉冲响应模拟房间混响。"""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return sig
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay 应在 [0, 1) 区间内")
    ir = np.zeros(delay * n_taps + 1, dtype=np.float64)
    ir[0] = 1.0
    for tap in range(1, n_taps + 1):
        ir[tap * delay] = decay**tap
    out = np.convolve(sig, ir, mode="full")[: sig.size]
    peak = np.max(np.abs(out))
    return out / peak if peak > _EPS else out


def spec_augment(
    spectrogram: NDArray[np.floating],
    n_time_masks: int = 2,
    n_freq_masks: int = 2,
    time_mask_width: int = 10,
    freq_mask_width: int = 8,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """SpecAugment：在时频谱上随机遮挡若干时间段与频带。

    ``spectrogram`` 形状为 ``(n_frames, n_features)``。遮挡值填充为该谱的
    全局均值，这是提升声学模型抗噪能力的标准增强手段。
    """
    spec = np.array(spectrogram, dtype=np.float64, copy=True)
    if spec.size == 0:
        return spec
    rng = rng or np.random.default_rng()
    n_frames, n_feats = spec.shape
    fill = float(spec.mean())

    for _ in range(n_time_masks):
        width = int(rng.integers(0, min(time_mask_width, n_frames) + 1))
        if width == 0:
            continue
        start = int(rng.integers(0, n_frames - width + 1))
        spec[start : start + width, :] = fill

    for _ in range(n_freq_masks):
        width = int(rng.integers(0, min(freq_mask_width, n_feats) + 1))
        if width == 0:
            continue
        start = int(rng.integers(0, n_feats - width + 1))
        spec[:, start : start + width] = fill

    return spec
