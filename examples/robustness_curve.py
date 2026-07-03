"""示例：绘制（文本版）WER-vs-SNR 鲁棒性曲线。

对比在一系列信噪比下，仅音频解码 vs. 视听融合的字错误率趋势。用合成的、
随信噪比退化的 CTC 后验来模拟识别，直观展示视觉模态在低信噪比下的价值。
"""

from __future__ import annotations

import numpy as np

from avhark.decode import beam_search_decode
from avhark.metrics import character_error_rate


def degraded_posterior(
    tokens: list[int],
    vocab: int,
    snr_db: float,
    audio_only: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """信噪比越低，正确 token 越被噪声淹没；视听融合等效于抬升有效信噪比。"""
    n_frames = len(tokens) * 3
    effective = snr_db + (0.0 if audio_only else 8.0)  # 视觉带来的等效增益
    noise_scale = 1.0 + max(0.0, -effective) / 8.0
    lp = rng.standard_normal((n_frames, vocab)) * noise_scale
    strength = 7.0 / (1.0 + np.exp(-0.25 * effective))
    path: list[int] = []
    for tok in tokens:
        path += [tok, tok, 0]
    for f, sym in enumerate(path[:n_frames]):
        lp[f, sym] += strength
    return np.log(np.exp(lp) / np.exp(lp).sum(axis=1, keepdims=True))


def main() -> None:
    rng = np.random.default_rng(2026)
    vocab_chars = ["", "你", "好", "世", "界", "视", "听"]
    ref_tokens = [1, 2, 3, 4]
    ref_text = "".join(vocab_chars[t] for t in ref_tokens)

    print(f"参考文本：{ref_text}")
    print("SNR(dB) | 仅音频 CER | 视听融合 CER")
    print("-" * 38)
    for snr in (20, 10, 5, 0, -5, -10):
        a_errs, av_errs = [], []
        for _ in range(30):
            lp_a = degraded_posterior(ref_tokens, len(vocab_chars), snr, True, rng)
            lp_av = degraded_posterior(ref_tokens, len(vocab_chars), snr, False, rng)
            hyp_a = "".join(vocab_chars[t] for t in beam_search_decode(lp_a, beam_width=6))
            hyp_av = "".join(vocab_chars[t] for t in beam_search_decode(lp_av, beam_width=6))
            a_errs.append(character_error_rate(ref_text, hyp_a))
            av_errs.append(character_error_rate(ref_text, hyp_av))
        print(f"{snr:>6}  | {np.mean(a_errs):>9.2f} | {np.mean(av_errs):>11.2f}")


if __name__ == "__main__":
    main()
