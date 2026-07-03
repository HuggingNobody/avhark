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


