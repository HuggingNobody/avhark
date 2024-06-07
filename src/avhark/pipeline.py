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

__all__ = ["PipelineConfig", "UnderstandingResult", "AVUnderstandingPipeline", "estimate_snr_db"]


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


@dataclass
class UnderstandingResult:
    """一次视听理解的结构化输出。"""

    tokens: list[int]
    transcript: str
    speaker_segments: list[tuple[float, float, int]]
    estimated_snr_db: float
    voice_activity: NDArray[np.int64]

    def num_speakers(self) -> int:
        return len({seg[2] for seg in self.speaker_segments})


class AVUnderstandingPipeline:
    """可配置的视听语音理解流水线。

    典型用法：先用 :meth:`extract_features` 得到融合特征，再交给下游声学 /
    视听模型产出 CTC 后验；:meth:`understand` 则把后验解码为文本，并在提供
    说话人嵌入时给出分离结果。识别与理解两条线共享同一套前端。
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def extract_audio_features(self, waveform: NDArray[np.floating]) -> NDArray[np.float64]:
        """从波形抽取对数梅尔（可选 delta）声学特征。"""
        feats = log_mel_spectrogram(waveform, sr=self.config.sr, n_mels=self.config.n_mels)
        if self.config.use_deltas:
            feats = add_deltas(feats)
        return feats

    def extract_visual_features(self, frames: NDArray[np.floating]) -> NDArray[np.float64]:
        """从唇部视频抽取运动 + 外观描述子。"""
        return lip_motion_descriptor(frames)

    def fuse(
        self,
        waveform: NDArray[np.floating],
        frames: NDArray[np.floating],
    ) -> NDArray[np.float64]:
        """抽取两模态特征并按估计 SNR 做自适应门控融合。"""
        audio = self.extract_audio_features(waveform)
        video = self.extract_visual_features(frames)
        snr = estimate_snr_db(waveform)
        # 把两条流投影到相同维度：取较小维度截断，保证 weighted_fusion 可用
        d = min(audio.shape[1], video.shape[1]) if audio.size and video.size else 0
        if d == 0:
            return audio if audio.size else video
        return gated_fusion(
            audio[:, :d],
            video[:, :d],
            estimated_snr_db=snr,
            midpoint=self.config.fusion_midpoint,
            sharpness=self.config.fusion_sharpness,
        )

    def decode(self, log_probs: NDArray[np.floating]) -> list[int]:
        """按配置选择贪心或 beam search 解码 CTC 后验。"""
        if self.config.decoder == "beam":
            return beam_search_decode(log_probs, beam_width=self.config.beam_width)
        return greedy_decode(log_probs)

    def tokens_to_text(self, tokens: list[int]) -> str:
        """用配置里的词表把 token 序列还原为字符串。"""
        vocab = self.config.vocab
        if not vocab:
            return " ".join(str(t) for t in tokens)
        return "".join(vocab[t] for t in tokens if 0 <= t < len(vocab))

    def understand(
        self,
        waveform: NDArray[np.floating],
        frames: NDArray[np.floating],
        log_probs: NDArray[np.floating],
        speaker_embeddings: NDArray[np.floating] | None = None,
    ) -> UnderstandingResult:
        """完整理解：解码文本 + 语音活动 + 说话人分离 + SNR 估计。"""
        tokens = self.decode(log_probs)
        transcript = self.tokens_to_text(tokens)
        snr = estimate_snr_db(waveform)
        motion = frame_difference_energy(frames)
        vad = audiovisual_vad(waveform, motion)
        segments: list[tuple[float, float, int]] = []
        if speaker_embeddings is not None and np.asarray(speaker_embeddings).size:
            segments = diarize(
                speaker_embeddings,
                distance_threshold=self.config.diarize_threshold,
                hop_seconds=self.config.hop_seconds,
            )
        return UnderstandingResult(
            tokens=tokens,
            transcript=transcript,
            speaker_segments=segments,
            estimated_snr_db=snr,
            voice_activity=vad,
        )

    def signal_report(self, waveform: NDArray[np.floating]) -> dict[str, float]:
        """返回信号级别的简要统计，便于日志与调试。"""
        return {
            "power": signal_power(waveform),
            "estimated_snr_db": estimate_snr_db(waveform),
            "duration_sec": len(waveform) / self.config.sr,
        }
