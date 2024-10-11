"""集成测试：把多个模块串成一条真实的视听理解链路。

这些测试不 mock 任何东西，直接用合成信号跑通「特征 → 融合 → 解码 →
说话人分离 → 事件」的完整路径，作为端到端回归保护。
"""

from __future__ import annotations

import numpy as np

from avhark import AVUnderstandingPipeline, PipelineConfig, word_error_rate
from avhark.decode import beam_search_decode, greedy_decode
from avhark.events import EventTagger, frames_to_events
from avhark.fusion import gated_fusion
from avhark.noise import add_noise_at_snr, white_noise

def _utterance(sr: int = 16000, dur: float = 0.6) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return 0.4 * np.sin(2 * np.pi * 180 * t) * (1 + 0.4 * np.sin(2 * np.pi * 3 * t))


def _posterior(tokens: list[int], vocab: int, n_frames: int) -> np.ndarray:
    lp = np.full((n_frames, vocab), -9.0)
    path: list[int] = []
    for tok in tokens:
        path += [tok, tok, 0]
    path = (path + [0] * n_frames)[:n_frames]
    for f, sym in enumerate(path):
        lp[f, sym] = 0.0
    return lp


def test_feature_to_fusion_shapes() -> None:
    pipe = AVUnderstandingPipeline(PipelineConfig())
    wav = _utterance()
    frames = np.random.default_rng(0).random((25, 24, 24))
    fused = pipe.fuse(wav, frames)
    assert fused.ndim == 2
    assert fused.shape[0] > 0


def test_decode_consistency_clean() -> None:
    lp = _posterior([1, 2, 3], vocab=5, n_frames=18)
    assert greedy_decode(lp) == [1, 2, 3]
    assert beam_search_decode(lp, beam_width=6) == [1, 2, 3]


