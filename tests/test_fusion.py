"""视听融合测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.fusion import (
    align_streams,
    concat_fusion,
    gated_fusion,
    resample_sequence,
    snr_adaptive_gate,
    weighted_fusion,
)


def test_resample_upsample() -> None:
    seq = np.arange(10).reshape(5, 2).astype(float)
    out = resample_sequence(seq, 9)
    assert out.shape == (9, 2)


def test_resample_identity() -> None:
    seq = np.random.default_rng(0).random((5, 3))
    out = resample_sequence(seq, 5)
    assert np.allclose(out, seq)


def test_resample_empty() -> None:
    out = resample_sequence(np.empty((0, 4)), 6)
    assert out.shape == (6, 4)


def test_resample_requires_2d() -> None:
    with pytest.raises(ValueError):
        resample_sequence(np.zeros(10), 5)


def test_align_streams_same_length() -> None:
    a = np.random.default_rng(1).random((100, 8))
    v = np.random.default_rng(2).random((25, 8))
    aa, vv = align_streams(a, v)
    assert aa.shape[0] == vv.shape[0] == 100


def test_concat_fusion_dim() -> None:
    a = np.random.default_rng(1).random((50, 8))
    v = np.random.default_rng(2).random((20, 5))
    out = concat_fusion(a, v)
    assert out.shape == (50, 13)


def test_weighted_fusion_requires_matching_dim() -> None:
    a = np.random.default_rng(1).random((50, 8))
    v = np.random.default_rng(2).random((20, 5))
    with pytest.raises(ValueError):
        weighted_fusion(a, v)


def test_weighted_fusion_bounds() -> None:
    a = np.ones((10, 4))
    v = np.zeros((10, 4))
    out = weighted_fusion(a, v, audio_weight=0.75)
    assert np.allclose(out, 0.75)


def test_weighted_fusion_rejects_bad_weight() -> None:
    with pytest.raises(ValueError):
        weighted_fusion(np.ones((5, 3)), np.zeros((5, 3)), audio_weight=2.0)


@pytest.mark.parametrize("snr,expected_high", [(-20.0, False), (20.0, True)])
def test_snr_adaptive_gate_monotonic(snr: float, expected_high: bool) -> None:
    w = snr_adaptive_gate(snr)
    assert (w > 0.5) == expected_high
    assert 0.0 <= w <= 1.0


def test_snr_gate_midpoint() -> None:
    assert abs(snr_adaptive_gate(5.0, midpoint=5.0) - 0.5) < 1e-9


def test_gated_fusion_low_snr_prefers_video() -> None:
    a = np.ones((10, 4))
    v = np.zeros((10, 4))
    low = gated_fusion(a, v, estimated_snr_db=-30.0)
    high = gated_fusion(a, v, estimated_snr_db=30.0)
    # 低信噪比时更偏向视觉（接近 0），高信噪比时更偏向音频（接近 1）
    assert low.mean() < high.mean()
    assert low.mean() < 0.2
    assert high.mean() > 0.8
