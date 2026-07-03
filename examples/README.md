# 示例

这些脚本只依赖 `avhark` 的纯 NumPy 核心，直接 `python examples/xxx.py` 即可运行。
它们用合成信号代替真实语料，方便快速理解各接口的用法。

| 脚本 | 演示内容 |
|------|----------|
| `av_asr_demo.py` | 不同信噪比下的 SNR 自适应视听语音识别 |
| `diarization_demo.py` | 说话人分离（谁在何时说话）与 DER 评估 |
| `event_tagging_demo.py` | 声学事件检测与事件片段抽取 |
| `robustness_curve.py` | 仅音频 vs. 视听融合的 WER/CER-vs-SNR 曲线 |

运行示例：

```bash
python examples/av_asr_demo.py
python examples/diarization_demo.py
python examples/event_tagging_demo.py
python examples/robustness_curve.py
```

> 提示：真实场景里，`frames` 应是人脸关键点裁剪出的唇部 ROI 序列，
> `waveform` 是与之对齐的 16 kHz 单声道音频，`log_probs` 来自声学 / 视听模型。
