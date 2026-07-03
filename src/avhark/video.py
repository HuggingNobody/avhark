"""视觉前端：从唇部 ROI 视频中提取用于唇读的时空特征。

真实系统里，唇部区域来自人脸关键点检测；这里假设调用方已经裁剪出以嘴部
为中心的灰度 / 彩色帧序列，形状为 ``(T, H, W)`` 或 ``(T, H, W, C)``。本模块
提供几种轻量、纯 NumPy 的视觉描述子，既可作为 baseline，也可作为深度视觉
编码器的对照特征。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "to_grayscale",
    "normalize_frames",
    "temporal_derivative",
    "frame_difference_energy",
    "dct2_features",
    "lip_motion_descriptor",
]

_EPS = 1e-8


def to_grayscale(frames: NDArray[np.floating]) -> NDArray[np.float64]:
    """把 ``(T, H, W, C)`` 彩色帧转成 ``(T, H, W)`` 灰度帧（ITU-R BT.601 权重）。

    如果输入本就是灰度（三维），原样返回。
    """
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4 and arr.shape[-1] == 3:
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
        return arr @ weights
    if arr.ndim == 4 and arr.shape[-1] == 1:
        return arr[..., 0]
    raise ValueError(f"无法识别的帧张量形状: {arr.shape}")


def normalize_frames(frames: NDArray[np.floating]) -> NDArray[np.float64]:
    """逐视频做零均值单位方差归一化，缓解光照与肤色差异。"""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.size == 0:
        return arr
    mean = arr.mean()
    std = arr.std()
    return (arr - mean) / (std + _EPS)


def temporal_derivative(frames: NDArray[np.floating]) -> NDArray[np.float64]:
    """相邻帧之差，近似唇部运动的光流能量来源。

    返回形状 ``(T-1, H, W)``；若帧数不足 2，返回全零单帧。
    """
    arr = to_grayscale(frames)
    if arr.shape[0] < 2:
        return np.zeros((1,) + arr.shape[1:], dtype=np.float64)
    return np.diff(arr, axis=0)


def frame_difference_energy(frames: NDArray[np.floating]) -> NDArray[np.float64]:
    """每帧运动能量：相邻帧差的均方，形状 ``(T-1,)``。

    这是判断“嘴唇是否在动”的最简单、也出乎意料地稳健的线索，常被用于
    视觉语音活动检测（V-VAD）。
    """
    diff = temporal_derivative(frames)
    return np.mean(diff**2, axis=(1, 2))


def _dct_1d(n: int) -> NDArray[np.float64]:
    basis = np.zeros((n, n), dtype=np.float64)
    t = np.arange(n)
    for k in range(n):
        basis[k] = np.cos(np.pi * k * (2 * t + 1) / (2 * n))
    basis *= np.sqrt(2.0 / n)
    basis[0] *= 1.0 / np.sqrt(2.0)
    return basis


def dct2_features(frame: NDArray[np.floating], n_coeff: int = 8) -> NDArray[np.float64]:
    """对单帧灰度图做二维 DCT，取左上角 ``n_coeff × n_coeff`` 低频块并展平。

    低频 DCT 系数是一种经典的紧凑外观描述子，对小幅平移和噪声较为鲁棒。
    """
    img = np.asarray(frame, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("dct2_features 需要二维灰度帧")
    h, w = img.shape
    k = min(n_coeff, h, w)
    dh, dw = _dct_1d(h), _dct_1d(w)
    coeff = dh @ img @ dw.T
    return coeff[:k, :k].reshape(-1)


def lip_motion_descriptor(
    frames: NDArray[np.floating],
    n_coeff: int = 8,
) -> NDArray[np.float64]:
    """把唇部视频编码为逐帧描述子矩阵 ``(T, D)``。

    每帧特征 = 归一化灰度帧的低频 DCT 外观系数 ⊕ 该帧的运动能量标量。
    这条纯手工特征流水线为 AV-ASR 的视觉分支提供了一个可复现的强基线。
    """
    gray = normalize_frames(to_grayscale(frames))
    if gray.shape[0] == 0:
        return np.empty((0, n_coeff * n_coeff + 1), dtype=np.float64)
    appearance = np.stack([dct2_features(f, n_coeff) for f in gray], axis=0)
    energy = np.zeros((gray.shape[0], 1), dtype=np.float64)
    fde = frame_difference_energy(frames)
    energy[1:, 0] = fde
    return np.concatenate([appearance, energy], axis=1)
