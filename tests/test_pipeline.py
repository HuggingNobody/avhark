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


