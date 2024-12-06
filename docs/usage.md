# 使用指南

本页介绍 `avhark` 的常见用法。所有示例只依赖 NumPy；涉及深度模型的部分
需要额外安装 `avhark[torch]`。

## 安装

```bash
pip install avhark            # 纯 NumPy 核心
pip install "avhark[torch]"   # 追加 PyTorch 编码器与训练工具
```

## 声学特征

```python
import numpy as np
from avhark.audio import log_mel_spectrogram, mfcc, add_deltas

wav = np.random.randn(16000) * 0.1          # 1 秒 16 kHz 波形
logmel = log_mel_spectrogram(wav, n_mels=40)   # (T, 40)
feats = add_deltas(mfcc(wav, n_mfcc=13))       # (T, 26)
```

## 唇部视觉特征

```python
from avhark.video import lip_motion_descriptor

frames = np.random.rand(30, 32, 32)            # 30 帧灰度唇部 ROI
visual = lip_motion_descriptor(frames)         # (30, 65)
```

## SNR 自适应融合

```python
from avhark.fusion import gated_fusion, snr_adaptive_gate

w = snr_adaptive_gate(estimated_snr_db=-5.0)   # 低信噪比 -> 权重偏小，偏向视觉
fused = gated_fusion(audio_feats, visual_feats, estimated_snr_db=-5.0)
```

## CTC 解码

```python
from avhark.decode import greedy_decode, beam_search_decode

tokens = greedy_decode(log_probs)                     # (T, V) -> [int]
tokens = beam_search_decode(log_probs, beam_width=8)  # 低信噪比下通常更准
```

## 端到端理解

```python
from avhark import AVUnderstandingPipeline, PipelineConfig

pipe = AVUnderstandingPipeline(PipelineConfig(vocab=["", "你", "好"]))
result = pipe.understand(wav, frames, log_probs, speaker_embeddings=emb)

print(result.transcript)          # 识别文本
print(result.num_speakers())      # 说话人数
print(result.speaker_segments)    # [(start, end, speaker), ...]
print(result.estimated_snr_db)    # 估计信噪比
```

## 说话人分离

```python
from avhark.diarize import diarize

segments = diarize(embeddings, distance_threshold=0.5, hop_seconds=0.01)
```

## 声学事件标注

```python
from avhark.events import EventTagger, frames_to_events

tagger = EventTagger.from_examples({"掌声": clap_feats, "犬吠": bark_feats})
pred = tagger.predict(frame_features, threshold=0.5)
events = frames_to_events(pred, tagger.labels, hop_seconds=0.01)
```

## 评测

```python
from avhark.metrics import word_error_rate, character_error_rate, diarization_error_rate

wer = word_error_rate(ref_words, hyp_words)
cer = character_error_rate("今天天气不错", "今天天气不粗")
der = diarization_error_rate(ref_labels, hyp_labels)
```

## 命令行

```bash
avhark info features.npz                       # 打印信号统计
avhark understand features.npz --decoder beam  # 视听理解
avhark understand features.npz --json          # JSON 输出
```

`.npz` 需包含 `waveform`、`frames`、`log_probs`，可选 `speaker_embeddings`。
