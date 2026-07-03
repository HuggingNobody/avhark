"""基于 PyTorch 的视听编码器。

这些模块把手工特征通路升级为可学习的表示：音频分支用时序卷积编码对数
梅尔谱，视觉分支用轻量 3D/2D 卷积编码唇部帧序列，融合分支实现带 SNR
门控偏置的跨模态注意力。仅在安装了 ``torch`` 扩展时可用。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class AudioEncoder(nn.Module):
    """时序卷积音频编码器：``(B, T, F) -> (B, T, D)``。"""

    def __init__(
        self,
        in_features: int,
        hidden: int = 256,
        out_dim: int = 256,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for _ in range(n_layers):
            layers += [
                nn.Conv1d(prev, hidden, kernel_size=5, padding=2),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
            ]
            prev = hidden
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.proj(h)


class VisualEncoder(nn.Module):
    """唇部视频编码器：``(B, T, H, W) -> (B, T, D)``。"""

    def __init__(self, out_dim: int = 256, hidden: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, hidden, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        b, t, h, w = x.shape
        feats = self.stem(x.reshape(b * t, 1, h, w)).reshape(b, t, -1)
        return self.proj(feats)


class AVFusionEncoder(nn.Module):
    """视听融合编码器，输出 CTC 对数后验。

    音频、视觉两支各自编码后按 SNR 门控加权相加，再经 Transformer 编码层
    与线性分类头映射到词表。``snr_gate`` 为 ``(B,)`` 的音频权重（0~1），可由
    :func:`avhark.fusion.snr_adaptive_gate` 提供。
    """

    def __init__(
        self,
        audio_in: int,
        vocab_size: int,
        dim: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.audio = AudioEncoder(audio_in, out_dim=dim)
        self.visual = VisualEncoder(out_dim=dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, batch_first=True, dim_feedforward=dim * 2
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(dim, vocab_size)

    def forward(
        self,
        audio_feats: Tensor,
        video_frames: Tensor,
        snr_gate: Tensor | None = None,
    ) -> Tensor:
        a = self.audio(audio_feats)
        v = self.visual(video_frames)
        t = min(a.shape[1], v.shape[1])
        a, v = a[:, :t], v[:, :t]
        if snr_gate is None:
            gate = torch.full((a.shape[0],), 0.5, device=a.device)
        else:
            gate = snr_gate.to(a.device)
        g = gate.view(-1, 1, 1)
        fused = g * a + (1.0 - g) * v
        encoded = self.transformer(fused)
        return torch.log_softmax(self.head(encoded), dim=-1)
