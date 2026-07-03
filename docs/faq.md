# 常见问题

**Q：一定要装 PyTorch 吗？**
不需要。核心的特征、融合、解码、说话人分离与事件标注全是纯 NumPy，
`pip install avhark` 即可使用。只有当你要用 `avhark.models` 里的深度编码器 /
训练工具时，才需要 `pip install "avhark[torch]"`。

**Q：`import avhark` 会不会顺带把 torch 也导进来？**
不会。`avhark.models` 通过模块级 `__getattr__` 惰性加载，只有在你真正访问
`avhark.models.AudioEncoder` 这类名字时才导入 torch。

**Q：为什么低信噪比下转写反而更依赖视觉？**
这正是 `snr_adaptive_gate` 的设计：它用 logistic 曲线把估计信噪比映射为音频
权重。SNR 越低，音频权重越小，融合结果越偏向唇动视觉特征。

**Q：`estimate_snr_db` 准吗？**
它是一个无参考的启发式估计，对平稳噪声较可靠，对非平稳干扰（babble、
突发噪声）会低估。它只用于驱动融合门控这类软决策，不做硬判决，因此偏差
可以容忍。详见 [design-notes](design-notes.md)。

**Q：说话人数必须提前知道吗？**
不必。`agglomerative_cluster` / `diarize` 可以用 `distance_threshold` 自动决定
说话人数；当然你也可以通过 `n_clusters` / `n_speakers` 显式指定。

**Q：CTC 解码用贪心还是 beam？**
安静场景下两者常常一致，贪心更快；低信噪比或后验较平的场景，beam search
往往能找回被 argmax 丢掉的正确假设。通过 `PipelineConfig(decoder="beam")`
切换。

**Q：中文用 WER 还是 CER？**
中文没有天然的词边界，通常用字错误率 CER（`character_error_rate`）更稳妥；
英文等空格分词语言用 WER（`word_error_rate`）。
