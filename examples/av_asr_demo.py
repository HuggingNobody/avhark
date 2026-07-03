"""示例：噪声鲁棒的视听语音识别（AV-ASR）最小演示。

演示在不同信噪比下，纯音频识别 vs. SNR 自适应视听融合的差异。为了可复现、
无需真实语料，这里用合成信号 + 合成 CTC 后验来模拟识别过程。
"""

from __future__ import annotations

import numpy as np

from avhark import AVUnderstandingPipeline, PipelineConfig
from avhark.noise import add_noise_at_snr, babble_noise


def synth_utterance(sr: int = 16000, dur: float = 1.0) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    formants = [300, 900, 2200]
    sig = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate(formants))
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    return 0.4 * sig * envelope


def synth_ctc_posterior(tokens: list[int], vocab_size: int, n_frames: int) -> np.ndarray:
    """构造一段 CTC 后验：token 之间插入 blank，其余帧为 blank。"""
    lp = np.full((n_frames, vocab_size), -8.0)
    path: list[int] = []
    for tok in tokens:
        path += [tok, tok, 0]
    path = (path + [0] * n_frames)[:n_frames]
    for f, sym in enumerate(path):
        lp[f, sym] = 0.0
    return lp


def main() -> None:
    vocab = ["", "你", "好", "世", "界"]
    pipe = AVUnderstandingPipeline(PipelineConfig(vocab=vocab, decoder="beam", beam_width=6))

    clean = synth_utterance()
    frames = np.random.default_rng(0).random((30, 32, 32))
    log_probs = synth_ctc_posterior([1, 2, 3, 4], len(vocab), n_frames=30)

    print("信噪比 (dB) | 估计 SNR | 转写")
    print("-" * 40)
    for snr in (20, 5, -5, -10):
        noise = babble_noise(clean.size, rng=np.random.default_rng(abs(snr) + 1))
        noisy = add_noise_at_snr(clean, noise, snr)
        result = pipe.understand(noisy, frames, log_probs)
        print(f"{snr:>9} | {result.estimated_snr_db:>7.1f} | {result.transcript}")


if __name__ == "__main__":
    main()
