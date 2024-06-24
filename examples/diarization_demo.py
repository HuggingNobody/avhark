"""示例：说话人分离（谁在何时说话）。

用两团可分的合成嵌入模拟两位说话人交替发言，展示凝聚聚类如何在不指定
说话人数的情况下自动分离，并输出时间片段。
"""

from __future__ import annotations

import numpy as np

from avhark.diarize import diarize
from avhark.metrics import diarization_error_rate


def make_conversation(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """构造 6 段交替发言的嵌入序列，返回 (embeddings, 参考标签)。"""
    centers = {
        0: np.array([1.0, 0.0, 0.0, 0.0]),
        1: np.array([0.0, 1.0, 0.0, 0.0]),
        2: np.array([0.0, 0.0, 1.0, 0.0]),
    }
    turns = [0, 1, 0, 2, 1, 0]
    embs, labels = [], []
    for spk in turns:
        n = int(rng.integers(8, 15))
        embs.append(rng.standard_normal((n, 4)) * 0.08 + centers[spk])
        labels.extend([spk] * n)
    return np.concatenate(embs, axis=0), np.array(labels)


def main() -> None:
    rng = np.random.default_rng(2024)
    embeddings, ref = make_conversation(rng)

    segments = diarize(embeddings, distance_threshold=0.5, hop_seconds=0.1)
    print(f"检测到 {len({s[2] for s in segments})} 位说话人，共 {len(segments)} 个片段：")
    for start, end, spk in segments:
        print(f"  [{start:5.1f}s - {end:5.1f}s]  说话人 {spk}")

    # 用聚类标签重建逐帧标签，粗略评估 DER
    hyp = np.zeros_like(ref)
    hop = 0.1
    for start, end, spk in segments:
        hyp[int(round(start / hop)) : int(round(end / hop))] = spk
    print(f"\nDER ≈ {diarization_error_rate(ref, hyp):.3f}")


if __name__ == "__main__":
    main()
