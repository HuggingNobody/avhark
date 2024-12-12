# API 参考

本页汇总 `avhark` 的公开接口。完整签名以源码 docstring 为准。

## 顶层 `avhark`

```python
from avhark import (
    AVUnderstandingPipeline,   # 端到端流水线
    PipelineConfig,            # 流水线配置
    UnderstandingResult,       # 理解结果
    estimate_snr_db,           # 无参考 SNR 估计
    word_error_rate,           # WER
    character_error_rate,      # CER
    diarization_error_rate,    # DER
)
```

## `avhark.audio`

| 函数 | 说明 |
|------|------|
| `preemphasis(signal, coeff=0.97)` | 一阶预加重 |
| `frame_signal(signal, frame_length, hop_length)` | 分帧 |
| `hann_window(size)` | 周期 Hann 窗 |
| `stft_magnitude(signal, ...)` | STFT 幅度谱 |
| `mel_filterbank(sr, n_fft, n_mels=40, ...)` | 梅尔滤波器组 |
| `log_mel_spectrogram(signal, sr=16000, ...)` | 对数梅尔谱 |
| `mfcc(signal, sr=16000, n_mfcc=13, ...)` | MFCC |
| `add_deltas(features, width=2)` | 拼接一阶差分 |

## `avhark.video`

| 函数 | 说明 |
|------|------|
| `to_grayscale(frames)` | 彩色转灰度 |
| `normalize_frames(frames)` | 零均值单位方差归一化 |
| `temporal_derivative(frames)` | 相邻帧差 |
| `frame_difference_energy(frames)` | 逐帧运动能量 |
| `dct2_features(frame, n_coeff=8)` | 单帧二维 DCT 外观特征 |
| `lip_motion_descriptor(frames, n_coeff=8)` | 唇动描述子 `(T, D)` |

## `avhark.noise`

| 函数 | 说明 |
|------|------|
| `signal_power(signal)` | 平均功率 |
| `add_noise_at_snr(signal, noise, snr_db)` | 定信噪比加噪 |
| `white_noise(n, rng=None)` | 高斯白噪声 |
| `babble_noise(n, n_talkers=6, rng=None)` | 人声嘈杂噪声 |
| `apply_reverb(signal, decay=0.3, ...)` | 简易混响 |
| `spec_augment(spectrogram, ...)` | SpecAugment 时频遮挡 |

## `avhark.fusion`

| 函数 | 说明 |
|------|------|
| `resample_sequence(seq, target_len)` | 时间轴线性重采样 |
| `align_streams(audio, video, target_len=None)` | 两模态对齐 |
| `concat_fusion(audio, video)` | 早期拼接融合 |
| `weighted_fusion(audio, video, audio_weight=0.5)` | 加权融合 |
| `snr_adaptive_gate(snr_db, midpoint=5.0, sharpness=0.3)` | 门控权重 |
| `gated_fusion(audio, video, estimated_snr_db, ...)` | SNR 自适应融合 |

## `avhark.decode`

| 函数 | 说明 |
|------|------|
| `collapse_repeats(indices, blank=0)` | CTC 折叠 |
| `greedy_decode(log_probs, blank=0)` | 贪心解码 |
| `beam_search_decode(log_probs, beam_width=8, blank=0)` | beam search |

## `avhark.vad`

| 函数 | 说明 |
|------|------|
| `short_time_energy(signal, ...)` | 短时对数能量 |
| `spectral_flatness(signal, ...)` | 谱平坦度 |
| `energy_vad(signal, ...)` | 能量 + 平坦度 VAD |
| `audiovisual_vad(signal, lip_motion_energy, ...)` | 视听融合 VAD |
| `smooth_labels(labels, min_run=3)` | 标签形态学平滑 |

## `avhark.diarize`

| 函数 | 说明 |
|------|------|
| `cosine_similarity_matrix(embeddings)` | 成对余弦相似度 |
| `detect_change_points(embeddings, window=5, threshold=0.4)` | 变化点检测 |
| `agglomerative_cluster(embeddings, n_clusters=None, ...)` | 凝聚聚类 |
| `segments_from_labels(labels, hop_seconds=0.01)` | 标签转片段 |
| `diarize(embeddings, n_speakers=None, ...)` | 端到端分离 |

## `avhark.events`

| 名称 | 说明 |
|------|------|
| `EventTagger(prototypes, temperature=10.0)` | 原型式事件标注器 |
| `EventTagger.from_examples(examples, ...)` | 从示例帧构造原型 |
| `EventTagger.predict_proba / predict / score` | 打分与判决 |
| `frames_to_events(predictions, labels, ...)` | 帧级判决转事件片段 |

## `avhark.metrics`

| 函数 | 说明 |
|------|------|
| `edit_distance(ref, hyp)` | Levenshtein 距离 |
| `word_error_rate(ref, hyp)` | 词错误率 |
| `character_error_rate(ref, hyp)` | 字错误率 |
| `align_counts(ref, hyp)` | S/D/I/H 分解 |
| `diarization_error_rate(ref_labels, hyp_labels)` | 说话人分离错误率 |

## `avhark.models`（需 `avhark[torch]`）

| 名称 | 说明 |
|------|------|
| `AudioEncoder(in_features, ...)` | 时序卷积音频编码器 |
| `VisualEncoder(out_dim=256, ...)` | 唇部视频编码器 |
| `AVFusionEncoder(audio_in, vocab_size, ...)` | 视听融合编码器（输出 CTC 后验） |
| `ctc_loss(log_probs, targets, ...)` | CTC 损失 |
| `train_step(model, optimizer, batch, ...)` | 单步训练 |
| `fit(model, batches, lr=1e-3, epochs=1)` | 最小训练循环 |
