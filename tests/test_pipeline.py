"""端到端流水线测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.pipeline import (
    AVUnderstandingPipeline,
    PipelineConfig,
    UnderstandingResult,
    estimate_snr_db,
)


@pytest.fixture
def pipeline() -> AVUnderstandingPipeline:
    return AVUnderstandingPipeline(PipelineConfig(vocab=["", "你", "好", "世", "界"]))


def test_config_rejects_bad_decoder() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(decoder="magic")


def test_config_rejects_bad_nmels() -> None:
    with pytest.raises(ValueError):
        PipelineConfig(n_mels=0)


def test_estimate_snr_clean_higher_than_noisy(rng: np.random.Generator) -> None:
    from avhark.noise import add_noise_at_snr, white_noise

    # 构造有语音 / 静音结构的信号，使 SNR 估计有意义（纯正弦无动态）
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    speech = 0.5 * np.sin(2 * np.pi * 200 * t)
    clean = np.concatenate([1e-3 * rng.standard_normal(sr // 2), speech])
    noisy = add_noise_at_snr(clean, white_noise(clean.size, rng), -5.0)
    assert estimate_snr_db(clean) >= estimate_snr_db(noisy)


def test_estimate_snr_empty() -> None:
    assert estimate_snr_db(np.array([])) == 0.0


def test_extract_audio_features_with_deltas(
    pipeline: AVUnderstandingPipeline, sine_wave: np.ndarray
) -> None:
    feats = pipeline.extract_audio_features(sine_wave)
    assert feats.shape[1] == 80  # 40 mel + 40 delta


def test_extract_visual_features(pipeline: AVUnderstandingPipeline, lip_frames: np.ndarray) -> None:
    feats = pipeline.extract_visual_features(lip_frames)
    assert feats.shape[0] == lip_frames.shape[0]


def test_fuse_produces_2d(
    pipeline: AVUnderstandingPipeline, sine_wave: np.ndarray, lip_frames: np.ndarray
) -> None:
    fused = pipeline.fuse(sine_wave, lip_frames)
    assert fused.ndim == 2


def test_tokens_to_text_with_vocab(pipeline: AVUnderstandingPipeline) -> None:
    assert pipeline.tokens_to_text([1, 2]) == "你好"


def test_tokens_to_text_without_vocab() -> None:
    pipe = AVUnderstandingPipeline(PipelineConfig())
    assert pipe.tokens_to_text([1, 2]) == "1 2"


def test_understand_returns_result(
    pipeline: AVUnderstandingPipeline,
    sine_wave: np.ndarray,
    lip_frames: np.ndarray,
    speaker_embeddings: np.ndarray,
) -> None:
    lp = np.full((20, 5), -10.0)
    # 帧路径：静音(blank) 你 你 blank 好 好，其余帧为 blank -> 折叠为 "你好"
    path = [0, 1, 1, 0, 2, 2] + [0] * 14
    for t, sym in enumerate(path):
        lp[t, sym] = 0.0
    result = pipeline.understand(sine_wave, lip_frames, lp, speaker_embeddings)
    assert isinstance(result, UnderstandingResult)
    assert result.transcript == "你好"
    assert result.num_speakers() >= 1
    assert result.voice_activity.size > 0


def test_understand_without_speakers(
    pipeline: AVUnderstandingPipeline, sine_wave: np.ndarray, lip_frames: np.ndarray
) -> None:
    lp = np.full((5, 5), -10.0)
    lp[0, 1] = 0.0
    result = pipeline.understand(sine_wave, lip_frames, lp)
    assert result.speaker_segments == []


def test_signal_report_keys(pipeline: AVUnderstandingPipeline, sine_wave: np.ndarray) -> None:
    report = pipeline.signal_report(sine_wave)
    assert set(report) == {"power", "estimated_snr_db", "duration_sec"}


def test_beam_decoder_config(sine_wave: np.ndarray) -> None:
    pipe = AVUnderstandingPipeline(PipelineConfig(decoder="beam", beam_width=4))
    lp = np.full((5, 3), -10.0)
    lp[:, 0] = -0.1  # 其余帧偏向 blank
    lp[1, 1] = 0.0
    lp[1, 0] = -10.0
    assert pipe.decode(lp) == [1]
