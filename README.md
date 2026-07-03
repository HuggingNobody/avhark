# avhark

**面向噪声场景的视听语音理解框架** —— 把唇部视觉与音频融合起来，做鲁棒的
视听语音识别（AV-ASR）、说话人分离与声学事件理解。

## 为什么是视听

纯音频识别在嘈杂环境下会迅速崩溃，而人靠看嘴唇仍能听懂。avhark 用一个
SNR 自适应门控，在安静时多信任音频、嘈杂时多信任唇动。

## 安装

```bash
pip install avhark
pip install "avhark[torch]"
```

## 快速上手

```python
from avhark import AVUnderstandingPipeline, PipelineConfig

pipe = AVUnderstandingPipeline(PipelineConfig(vocab=["", "你", "好"]))
result = pipe.understand(wav, frames, log_probs)
print(result.transcript)
```
