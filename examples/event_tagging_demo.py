"""示例：声学事件理解。

用原型式 EventTagger 在一段合成特征上检测事件，并把逐帧判决转成
时间轴上的事件片段。
"""

from __future__ import annotations

import numpy as np

from avhark.events import EventTagger, frames_to_events


def main() -> None:
    rng = np.random.default_rng(7)
    # 三类事件的原型（4 维玩具特征）
    tagger = EventTagger(
        {
            "掌声": np.array([1.0, 0.0, 0.0, 0.0]),
            "犬吠": np.array([0.0, 1.0, 0.0, 0.0]),
            "关门": np.array([0.0, 0.0, 1.0, 0.0]),
        },
        temperature=12.0,
    )

    # 构造 60 帧特征：第 10-20 帧像掌声，第 35-45 帧像关门，其余为背景
    feats = rng.standard_normal((60, 4)) * 0.05
    feats[10:20] += np.array([1.0, 0.0, 0.0, 0.0])
    feats[35:45] += np.array([0.0, 0.0, 1.0, 0.0])

    pred = tagger.predict(feats, threshold=0.5)
    events = frames_to_events(pred, tagger.labels, hop_seconds=0.05, min_frames=3)

    print("检测到的声学事件：")
    for start, end, label in events:
        print(f"  [{start:4.2f}s - {end:4.2f}s]  {label}")


if __name__ == "__main__":
    main()
