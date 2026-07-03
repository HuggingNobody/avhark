# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 计划中
- 基于谐波性的 SNR 估计，改善浊音段鲁棒性。
- 逐帧 SNR 门控（现为整段标量）。
- 重叠语音的说话人分离。

## [0.1.0] - 2026-07-03

首个公开版本。

### 新增
- 声学前端：分帧、STFT、梅尔滤波器组、对数梅尔谱、MFCC 与 delta 特征。
- 视觉前端：灰度化、归一化、时间差分、二维 DCT 外观特征、唇动描述子。
- 噪声工具：定信噪比加噪、白噪 / babble 噪声、简易混响、SpecAugment。
- 视听融合：时间对齐重采样、早期 / 加权融合、SNR 自适应门控融合。
- CTC 解码：贪心解码与带前缀合并的 beam search。
- 说话人理解：能量 / 谱平坦度 VAD、视听融合 VAD、凝聚聚类说话人分离。
- 事件理解：原型式多标签声学事件标注与事件片段抽取。
- 评测指标：WER / CER、对齐分解（S/D/I/H）、说话人分离错误率 DER。
- 端到端 `AVUnderstandingPipeline` 与 `avhark` 命令行工具。
- 可选 PyTorch 子包 `avhark.models`：视听编码器与 CTC 训练骨架。

[0.1.0]: https://github.com/HuggingNobody/avhark/releases/tag/v0.1.0
