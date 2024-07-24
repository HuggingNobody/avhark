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


def test_hann_window_degenerate() -> None:
    assert hann_window(1).tolist() == [1.0]
    assert hann_window(0).size == 0


def test_stft_magnitude_shape(sine_wave: np.ndarray) -> None:
    mag = stft_magnitude(sine_wave, 400, 160)
    assert mag.shape[1] == 400 // 2 + 1


@pytest.mark.parametrize("n_mels", [23, 40, 80])
def test_log_mel_shape(sine_wave: np.ndarray, n_mels: int) -> None:
    feats = log_mel_spectrogram(sine_wave, n_mels=n_mels)
    assert feats.shape[1] == n_mels
    assert np.all(np.isfinite(feats))


def test_mel_filterbank_rejects_high_fmax() -> None:
    with pytest.raises(ValueError):
        mel_filterbank(16000, 400, fmax=20000)


def test_mel_filterbank_shape() -> None:
    fb = mel_filterbank(16000, 400, n_mels=40)
    assert fb.shape == (40, 400 // 2 + 1)
    assert np.all(fb >= 0)


@pytest.mark.parametrize("n_mfcc", [13, 20])
def test_mfcc_shape(sine_wave: np.ndarray, n_mfcc: int) -> None:
    c = mfcc(sine_wave, n_mfcc=n_mfcc)
    assert c.shape[1] == n_mfcc


def test_add_deltas_doubles_features(sine_wave: np.ndarray) -> None:
    feats = log_mel_spectrogram(sine_wave, n_mels=40)
    withd = add_deltas(feats)
    assert withd.shape[1] == 80
    assert withd.shape[0] == feats.shape[0]


def test_pure_numpy_frontend_finite(sine_wave: np.ndarray) -> None:
    assert np.all(np.isfinite(mfcc(sine_wave)))
