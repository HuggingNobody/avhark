"""avhark —— 视听语音理解框架。

avhark（audio-visual hark，“聆听并观看”）是一个面向噪声场景的视听语音
理解工具箱，覆盖三条主线：

* **AV-ASR**：唇部视觉与音频融合的语音识别，含 SNR 自适应门控与 CTC 解码；
* **说话人理解**：语音活动检测与“谁在何时说话”的说话人分离；
* **事件理解**：时间轴上的多标签声学事件标注。

核心算法全部以纯 NumPy 实现，``import avhark`` 不会引入任何重型依赖；深度
学习编码器位于可选的 ``avhark.models`` 子包（``pip install avhark[torch]``）。
"""

from __future__ import annotations

from .metrics import character_error_rate, diarization_error_rate, word_error_rate
from .pipeline import (
    AVUnderstandingPipeline,
    PipelineConfig,
    UnderstandingResult,
    estimate_snr_db,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AVUnderstandingPipeline",
    "PipelineConfig",
    "UnderstandingResult",
    "estimate_snr_db",
    "word_error_rate",
    "character_error_rate",
    "diarization_error_rate",
]
