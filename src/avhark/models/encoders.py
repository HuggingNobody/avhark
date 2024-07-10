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


