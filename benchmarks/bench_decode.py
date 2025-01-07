"""基准：解码器吞吐与 WER-vs-SNR 鲁棒性曲线。

跑一遍贪心 vs. beam search 的解码速度，并用合成 CTC 后验（随信噪比逐渐
退化）画出错误率随信噪比变化的趋势。纯 NumPy，无需 GPU。
"""

from __future__ import annotations

import time

import numpy as np

from avhark.decode import beam_search_decode, greedy_decode
from avhark.metrics import word_error_rate


def degraded_posterior(
    tokens: list[int],
    vocab: int,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """信噪比越低，正确 token 的 logit 越被噪声淹没。"""
    n_frames = len(tokens) * 3
    lp = rng.standard_normal((n_frames, vocab)) * (1.0 + max(0.0, -snr_db) / 10.0)
    strength = 6.0 * (1.0 / (1.0 + np.exp(-0.2 * snr_db)))
    path = []
    for tok in tokens:
        path += [tok, tok, 0]
    for f, sym in enumerate(path[:n_frames]):
        lp[f, sym] += strength
    return np.log(np.exp(lp) / np.exp(lp).sum(axis=1, keepdims=True))


def bench_speed() -> None:
    rng = np.random.default_rng(0)
    lp = rng.standard_normal((200, 30))
    lp = np.log(np.exp(lp) / np.exp(lp).sum(axis=1, keepdims=True))

    t0 = time.perf_counter()
    for _ in range(50):
        greedy_decode(lp)
    t_greedy = (time.perf_counter() - t0) / 50 * 1e3

    t0 = time.perf_counter()
    for _ in range(50):
        beam_search_decode(lp, beam_width=8)
    t_beam = (time.perf_counter() - t0) / 50 * 1e3

    print("解码器速度（200 帧 × 30 词表）：")
    print(f"  贪心      : {t_greedy:6.2f} ms/次")
    print(f"  beam(8)   : {t_beam:6.2f} ms/次")


def bench_robustness() -> None:
    rng = np.random.default_rng(1)
    vocab = 12
    ref = [1, 5, 3, 7, 2]
    print("\nWER vs SNR（越低越好）：")
    print("  SNR(dB) | 贪心   | beam(8)")
    for snr in (20, 10, 5, 0, -5, -10):
        g_errs, b_errs = [], []
        for _ in range(20):
            lp = degraded_posterior(ref, vocab, snr, rng)
            g_errs.append(word_error_rate(ref, greedy_decode(lp)))
            b_errs.append(word_error_rate(ref, beam_search_decode(lp, beam_width=8)))
        print(f"  {snr:>6} | {np.mean(g_errs):5.2f}  | {np.mean(b_errs):5.2f}")


def main() -> None:
    bench_speed()
    bench_robustness()


if __name__ == "__main__":
    main()
