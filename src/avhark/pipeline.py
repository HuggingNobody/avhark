"""端到端视听语音理解流水线。

把前面各模块（声学特征、视觉特征、SNR 自适应融合、CTC 解码、说话人分离、
事件标注）编排成一个可配置的高层接口。流水线不强制依赖深度模型：默认走
纯 NumPy 的手工特征与解码通路，从而在任何环境下都能跑通；若安装了 torch
扩展，可把某一环替换为学习式编码器。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .audio import add_deltas, log_mel_spectrogram
from .decode import beam_search_decode, greedy_decode
from .diarize import diarize
from .fusion import gated_fusion
from .noise import signal_power
from .vad import audiovisual_vad
from .video import frame_difference_energy, lip_motion_descriptor

__all__ = [
    "PipelineConfig",
    "estimate_snr_db",
]

def estimate_snr_db(signal: NDArray[np.floating], noise_floor_percentile: float = 10.0) -> float:
    """从单通道信号粗略估计信噪比（dB）。

    以逐帧能量的低分位数作为噪声底，其余能量作为语音+噪声，二者之比取对数。
    这是一个无参考的启发式估计，用于驱动 SNR 自适应融合门控。
    """
    from .vad import short_time_energy

    log_energy = short_time_energy(signal, 400, 160)
    if log_energy.size == 0:
        return 0.0
    energy = np.exp(log_energy)
    noise = np.percentile(energy, noise_floor_percentile)
    speech = np.percentile(energy, 90.0)
    if noise <= 0 or speech <= noise:
        return 0.0
    return float(10.0 * np.log10((speech - noise) / noise))


@dataclass
class PipelineConfig:
    """流水线配置。"""

    sr: int = 16000
    n_mels: int = 40
    use_deltas: bool = True
    decoder: str = "greedy"  # "greedy" 或 "beam"
    beam_width: int = 8
    fusion_midpoint: float = 5.0
    fusion_sharpness: float = 0.3
    diarize_threshold: float = 0.5
    hop_seconds: float = 0.01
    vocab: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.decoder not in ("greedy", "beam"):
            raise ValueError("decoder 必须是 'greedy' 或 'beam'")
        if self.n_mels <= 0:
            raise ValueError("n_mels 必须为正")


