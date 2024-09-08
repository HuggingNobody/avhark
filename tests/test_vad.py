"""语音活动检测测试。"""

from __future__ import annotations

import numpy as np

from avhark.vad import (
    audiovisual_vad,
    energy_vad,
    short_time_energy,
    smooth_labels,
    spectral_flatness,
)


def _speech_plus_silence(rng: np.random.Generator) -> np.ndarray:
    sr = 16000
    t = np.linspace(0, 0.5, sr // 2, endpoint=False)
    speech = 0.5 * np.sin(2 * np.pi * 200 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    silence = 0.001 * rng.standard_normal(sr // 2)
    return np.concatenate([silence, speech, silence])


def test_short_time_energy_shape(sine_wave: np.ndarray) -> None:
    e = short_time_energy(sine_wave)
    assert e.ndim == 1
    assert e.size > 0


def test_spectral_flatness_range(sine_wave: np.ndarray) -> None:
    sf = spectral_flatness(sine_wave)
    assert np.all(sf >= 0)
    assert np.all(sf <= 1.0 + 1e-6)


def test_smooth_labels_removes_blips() -> None:
    labels = np.array([1, 1, 1, 0, 1, 1, 1])
    out = smooth_labels(labels, min_run=2)
    assert out.tolist() == [1, 1, 1, 1, 1, 1, 1]


def test_smooth_labels_empty() -> None:
    assert smooth_labels(np.array([], dtype=int)).size == 0


def test_energy_vad_detects_speech(rng: np.random.Generator) -> None:
    sig = _speech_plus_silence(rng)
    vad = energy_vad(sig)
    # 中段语音应比首尾静音更活跃
    third = vad.size // 3
    assert vad[third : 2 * third].mean() > vad[:third].mean()


def test_energy_vad_empty() -> None:
    assert energy_vad(np.array([])).size == 0


def test_audiovisual_vad_shape(rng: np.random.Generator) -> None:
    sig = _speech_plus_silence(rng)
    motion = rng.random(30)
    vad = audiovisual_vad(sig, motion)
    assert vad.size == energy_vad(sig).size


def test_audiovisual_vad_no_motion(rng: np.random.Generator) -> None:
    sig = _speech_plus_silence(rng)
    vad = audiovisual_vad(sig, np.array([]))
    assert vad.size > 0
