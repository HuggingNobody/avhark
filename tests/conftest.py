"""共享测试夹具与合成信号生成器。"""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def sine_wave() -> np.ndarray:
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    return 0.5 * np.sin(2 * np.pi * 220.0 * t)


@pytest.fixture
def lip_frames(rng: np.random.Generator) -> np.ndarray:
    # 30 帧、32x32 的合成灰度唇部视频，带缓慢变化的运动
    frames = rng.standard_normal((30, 32, 32)) * 0.1
    for t in range(30):
        frames[t] += 0.5 * np.sin(t / 3.0)
    return frames


@pytest.fixture
def speaker_embeddings(rng: np.random.Generator) -> np.ndarray:
    # 两个说话人各 20 帧，构造两团可分的嵌入
    a = rng.standard_normal((20, 16)) * 0.1 + np.array([1.0] + [0.0] * 15)
    b = rng.standard_normal((20, 16)) * 0.1 + np.array([0.0, 1.0] + [0.0] * 14)
    return np.concatenate([a, b], axis=0)
