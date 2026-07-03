"""噪声与鲁棒性算子测试。"""

from __future__ import annotations

import numpy as np
import pytest

from avhark.noise import (
    add_noise_at_snr,
    apply_reverb,
    babble_noise,
    signal_power,
    spec_augment,
    white_noise,
)


def test_signal_power_zero() -> None:
    assert signal_power(np.zeros(100)) == 0.0


def test_signal_power_empty() -> None:
    assert signal_power(np.array([])) == 0.0


@pytest.mark.parametrize("snr", [-5.0, 0.0, 10.0, 20.0])
def test_add_noise_achieves_target_snr(
    sine_wave: np.ndarray, rng: np.random.Generator, snr: float
) -> None:
    noise = white_noise(sine_wave.size, rng)
    noisy = add_noise_at_snr(sine_wave, noise, snr)
    residual = noisy - sine_wave
    measured = 10 * np.log10(signal_power(sine_wave) / signal_power(residual))
    assert abs(measured - snr) < 0.5


def test_add_noise_tiles_short_noise(sine_wave: np.ndarray) -> None:
    short = np.array([0.1, -0.1, 0.2])
    out = add_noise_at_snr(sine_wave, short, 10.0)
    assert out.shape == sine_wave.shape


def test_add_noise_empty_noise(sine_wave: np.ndarray) -> None:
    out = add_noise_at_snr(sine_wave, np.array([]), 10.0)
    assert np.allclose(out, sine_wave)


def test_white_noise_reproducible() -> None:
    a = white_noise(50, np.random.default_rng(0))
    b = white_noise(50, np.random.default_rng(0))
    assert np.allclose(a, b)


def test_babble_noise_shape(rng: np.random.Generator) -> None:
    b = babble_noise(1000, n_talkers=4, rng=rng)
    assert b.shape == (1000,)
    assert np.all(np.isfinite(b))


def test_apply_reverb_length(sine_wave: np.ndarray) -> None:
    out = apply_reverb(sine_wave, decay=0.3)
    assert out.shape == sine_wave.shape
    assert np.max(np.abs(out)) <= 1.0 + 1e-9


def test_apply_reverb_rejects_bad_decay(sine_wave: np.ndarray) -> None:
    with pytest.raises(ValueError):
        apply_reverb(sine_wave, decay=1.5)


def test_spec_augment_preserves_shape(rng: np.random.Generator) -> None:
    spec = rng.random((50, 40))
    out = spec_augment(spec, rng=rng)
    assert out.shape == spec.shape


def test_spec_augment_masks_something(rng: np.random.Generator) -> None:
    spec = rng.random((50, 40)) + 5.0
    out = spec_augment(spec, n_time_masks=3, n_freq_masks=3, rng=np.random.default_rng(7))
    # 至少应有一些值被替换为均值（与原值不同）
    assert not np.allclose(out, spec)


def test_spec_augment_empty() -> None:
    assert spec_augment(np.empty((0, 40))).shape == (0, 40)
