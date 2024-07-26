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


