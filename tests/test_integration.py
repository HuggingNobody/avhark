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


def test_gated_fusion_prefers_video_when_noisy() -> None:
    audio = np.ones((20, 8))
    video = np.zeros((20, 8))
    noisy = gated_fusion(audio, video, estimated_snr_db=-20.0)
    clean = gated_fusion(audio, video, estimated_snr_db=20.0)
    assert noisy.mean() < clean.mean()


def test_end_to_end_understanding_with_speakers() -> None:
    rng = np.random.default_rng(3)
    pipe = AVUnderstandingPipeline(PipelineConfig(vocab=["", "甲", "乙", "丙"]))
    wav = _utterance()
    frames = rng.random((25, 24, 24))
    lp = _posterior([1, 2], vocab=4, n_frames=20)
    emb = np.concatenate(
        [
            rng.standard_normal((15, 8)) * 0.1 + np.array([1.0] + [0.0] * 7),
            rng.standard_normal((15, 8)) * 0.1 + np.array([0.0, 1.0] + [0.0] * 6),
        ]
    )
    result = pipe.understand(wav, frames, lp, emb)
    assert result.transcript == "甲乙"
    assert result.num_speakers() == 2
    assert result.estimated_snr_db == result.estimated_snr_db  # not NaN


def test_noise_degrades_snr_estimate() -> None:
    rng = np.random.default_rng(4)
    clean = np.concatenate([1e-3 * rng.standard_normal(4000), _utterance(dur=0.4)])
    from avhark.pipeline import estimate_snr_db

    noisy = add_noise_at_snr(clean, white_noise(clean.size, rng), -10.0)
    assert estimate_snr_db(clean) >= estimate_snr_db(noisy)


def test_event_pipeline_detects_span() -> None:
    tagger = EventTagger({"事件A": np.array([1.0, 0.0]), "事件B": np.array([0.0, 1.0])})
    feats = np.zeros((30, 2))
    feats[10:20] = np.array([1.0, 0.0])
    pred = tagger.predict(feats, threshold=0.5)
    events = frames_to_events(pred, tagger.labels, hop_seconds=0.05, min_frames=3)
    assert any(label == "事件A" for _, _, label in events)


def test_wer_on_perfect_decode() -> None:
    lp = _posterior([2, 4, 1], vocab=6, n_frames=18)
    hyp = [str(t) for t in greedy_decode(lp)]
    ref = ["2", "4", "1"]
    assert word_error_rate(ref, hyp) == 0.0
