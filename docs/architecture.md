# 架构说明

`avhark` 把「视听语音理解」拆成一条清晰的、可替换的处理链。设计上坚持两条原则：

1. **纯 NumPy 核心，torch 可选**。所有信号处理、特征、融合、解码与聚类都用 NumPy
   写成，`import avhark` 不引入任何重型依赖；深度编码器放在可选的
   `avhark.models` 子包里，按需惰性加载。
2. **识别与理解共享前端**。同一套声学 / 视觉特征既服务于 AV-ASR，也服务于
   说话人分离与事件理解，避免重复计算。

## 数据流

```
        波形 waveform ──► audio.py ──► 对数梅尔 / MFCC ──┐
                                                          ├─► fusion.py ─► 融合特征 ─► (模型) ─► CTC 后验 ─► decode.py ─► token 序列 ─► 文本
   唇部视频 frames ──► video.py ──► 运动 / 外观描述子 ──┘

        波形 ──► vad.py ─────────────► 语音活动 0/1
   说话人嵌入 ──► diarize.py ────────► (start, end, speaker) 片段
        特征 ──► events.py ─────────► (start, end, event) 事件
```

## 模块职责

| 模块 | 职责 |
|------|------|
| `audio.py` | 分帧、加窗、STFT、梅尔滤波器组、对数梅尔谱、MFCC、delta |
| `video.py` | 灰度化、归一化、时间差分、二维 DCT 外观特征、唇动描述子 |
| `noise.py` | 定信噪比加噪、白噪 / babble、混响、SpecAugment |
| `fusion.py` | 时间对齐重采样、早期 / 加权融合、**SNR 自适应门控融合** |
| `decode.py` | CTC 折叠、贪心解码、带前缀合并的 beam search |
| `vad.py` | 短时能量、谱平坦度、能量 VAD、**视听融合 VAD** |
| `diarize.py` | 余弦相似度、变化点检测、凝聚聚类、说话人分离流水线 |
| `events.py` | 原型式多标签事件标注、帧级判决转事件片段 |
| `metrics.py` | 编辑距离、WER / CER、对齐分解（S/D/I/H）、DER |
| `pipeline.py` | 把上述模块编排成端到端 `AVUnderstandingPipeline` |
| `cli.py` | `avhark understand` / `avhark info` 命令行入口 |
| `models/` | 可选 PyTorch 编码器与训练工具（`pip install avhark[torch]`） |

## 为什么是 SNR 自适应门控

噪声鲁棒性是本框架的核心诉求。音频分支在安静环境下最可靠，但一旦信噪比
下降，唇部视觉信息的相对价值急剧上升。`fusion.snr_adaptive_gate` 用一条
logistic 曲线把估计信噪比映射为音频权重，从而在嘈杂场景自动「多看少听」。
这个门控既可用于纯 NumPy 的加权融合，也可作为 `AVFusionEncoder` 的偏置项
注入到可学习的跨模态融合中。

## 可替换性

每个环节都通过数组接口解耦：只要你能提供 `(T, D)` 的特征或 `(T, V)` 的 CTC
后验，就可以把任意一环换成自己的实现（例如用 conformer 声学模型替换手工
特征，或用神经说话人嵌入替换默认输入）。`pipeline.py` 只负责编排，不绑定
任何具体模型。
