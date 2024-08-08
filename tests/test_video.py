"""视觉前端测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.video import (
    dct2_features,
    frame_difference_energy,
    lip_motion_descriptor,
    normalize_frames,
    temporal_derivative,
    to_grayscale,
)


def test_to_grayscale_from_rgb(rng: np.random.Generator) -> None:
    rgb = rng.random((5, 8, 8, 3))
    gray = to_grayscale(rgb)
    assert gray.shape == (5, 8, 8)


def test_to_grayscale_passthrough(lip_frames: np.ndarray) -> None:
    assert to_grayscale(lip_frames).shape == lip_frames.shape


def test_to_grayscale_single_channel(rng: np.random.Generator) -> None:
    x = rng.random((3, 4, 4, 1))
    assert to_grayscale(x).shape == (3, 4, 4)


def test_to_grayscale_bad_shape() -> None:
    with pytest.raises(ValueError):
        to_grayscale(np.zeros((2, 2)))


def test_normalize_frames_zero_mean(lip_frames: np.ndarray) -> None:
    out = normalize_frames(lip_frames)
    assert abs(out.mean()) < 1e-6
    assert abs(out.std() - 1.0) < 1e-3


def test_normalize_empty() -> None:
    assert normalize_frames(np.array([])).size == 0


def test_temporal_derivative_shape(lip_frames: np.ndarray) -> None:
    d = temporal_derivative(lip_frames)
    assert d.shape[0] == lip_frames.shape[0] - 1


def test_temporal_derivative_single_frame() -> None:
    d = temporal_derivative(np.zeros((1, 4, 4)))
    assert d.shape == (1, 4, 4)


def test_frame_difference_energy_nonneg(lip_frames: np.ndarray) -> None:
    e = frame_difference_energy(lip_frames)
    assert e.shape[0] == lip_frames.shape[0] - 1
    assert np.all(e >= 0)


def test_dct2_features_length() -> None:
    frame = np.zeros((16, 16))
    feats = dct2_features(frame, n_coeff=8)
    assert feats.shape == (64,)


def test_dct2_features_requires_2d() -> None:
    with pytest.raises(ValueError):
        dct2_features(np.zeros((3, 4, 5)))


def test_lip_motion_descriptor_shape(lip_frames: np.ndarray) -> None:
    desc = lip_motion_descriptor(lip_frames, n_coeff=8)
    assert desc.shape[0] == lip_frames.shape[0]
    assert desc.shape[1] == 8 * 8 + 1


def test_lip_motion_descriptor_empty() -> None:
    desc = lip_motion_descriptor(np.zeros((0, 8, 8)))
    assert desc.shape[0] == 0
