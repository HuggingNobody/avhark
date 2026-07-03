"""视听特征融合：把音频与视觉两条特征流对齐并融合成统一表示。

融合是视听语音识别的核心：当音频被噪声污染时，视觉（唇动）分支应当获得
更大的权重；反之在安静环境下音频更可靠。本模块实现几种从简单到自适应的
融合策略，其中 SNR 自适应门控是本框架针对噪声鲁棒性的关键设计。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "resample_sequence",
    "align_streams",
]

_EPS = 1e-8

def resample_sequence(seq: NDArray[np.floating], target_len: int) -> NDArray[np.float64]:
    """把 ``(T, D)`` 序列沿时间轴线性重采样到 ``target_len`` 帧。

    音频帧率（通常 100 fps）与视频帧率（25~30 fps）不同，融合前必须对齐到
    同一时间栅格。
    """
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("resample_sequence 需要二维 (T, D) 输入")
    src_len = arr.shape[0]
    if src_len == 0:
        return np.zeros((target_len, arr.shape[1]), dtype=np.float64)
    if src_len == target_len:
        return arr.copy()
    src_idx = np.linspace(0.0, src_len - 1, target_len)
    lo = np.floor(src_idx).astype(int)
    hi = np.minimum(lo + 1, src_len - 1)
    frac = (src_idx - lo)[:, None]
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def align_streams(
    audio: NDArray[np.floating],
    video: NDArray[np.floating],
    target_len: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """把音频、视频两条流重采样到同一时间长度。

    默认对齐到音频长度（声学帧率更高、信息更细）。返回对齐后的两条流。
    """
    audio = np.asarray(audio, dtype=np.float64)
    video = np.asarray(video, dtype=np.float64)
    if target_len is None:
        target_len = audio.shape[0] if audio.shape[0] > 0 else video.shape[0]
    if target_len == 0:
        return (
            np.empty((0, audio.shape[1] if audio.ndim == 2 else 0)),
            np.empty((0, video.shape[1] if video.ndim == 2 else 0)),
        )
    return resample_sequence(audio, target_len), resample_sequence(video, target_len)


