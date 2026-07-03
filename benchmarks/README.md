# 基准

`bench_decode.py` 衡量两件事：

1. **解码吞吐**：贪心 vs. beam search 在 200 帧、30 词表下的单次耗时。
2. **鲁棒性曲线**：随着信噪比从 +20 dB 退化到 -10 dB，两种解码器的 WER 如何变化。

```bash
python benchmarks/bench_decode.py
```

结果依赖机器与随机种子，仅用于相对比较，不代表真实语料上的绝对性能。
