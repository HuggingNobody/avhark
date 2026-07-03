"""音频前端特征测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.audio import (
    add_deltas,
    frame_signal,
    hann_window,
    log_mel_spectrogram,
    mel_filterbank,
    mfcc,
    preemphasis,
    stft_magnitude,
)

def test_preemphasis_preserves_length(sine_wave: np.ndarray) -> None:
    out = preemphasis(sine_wave)
    assert out.shape == sine_wave.shape


def test_preemphasis_empty() -> None:
    assert preemphasis(np.array([])).size == 0


def test_frame_signal_shapes(sine_wave: np.ndarray) -> None:
    frames = frame_signal(sine_wave, 400, 160)
    assert frames.shape[1] == 400
    expected = 1 + (sine_wave.size - 400) // 160
    assert frames.shape[0] == expected


def test_frame_signal_too_short() -> None:
    frames = frame_signal(np.zeros(100), 400, 160)
    assert frames.shape == (0, 400)


def test_frame_signal_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        frame_signal(np.zeros(1000), 0, 160)


def test_hann_window_symmetry() -> None:
    w = hann_window(400)
    # 周期 Hann 窗对称性：w[k] == w[len-k]
    assert np.isclose(w[1], w[-1])
    assert np.isclose(w[10], w[-10])
    assert w.max() <= 1.0


