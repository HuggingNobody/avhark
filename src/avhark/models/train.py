"""视听模型的训练工具：CTC 损失与最小训练循环。

保持轻量：只提供把 :class:`AVFusionEncoder` 训练起来所需的最小骨架，方便
在小规模数据 / 单元测试中验证前后向可用。真实实验通常会替换成更完整的
数据管线与学习率调度。仅在安装了 ``torch`` 扩展时可用。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .encoders import AVFusionEncoder

def ctc_loss(
    log_probs: Tensor,
    targets: Tensor,
    input_lengths: Tensor,
    target_lengths: Tensor,
    blank: int = 0,
) -> Tensor:
    """对 ``(B, T, V)`` 的对数后验计算 CTC 损失。

    内部转成 CTC 要求的 ``(T, B, V)`` 布局。返回批平均标量损失。
    """
    lp = log_probs.transpose(0, 1)
    return nn.functional.ctc_loss(
        lp, targets, input_lengths, target_lengths, blank=blank, zero_infinity=True
    )


@dataclass
class TrainState:
    """训练过程中的轻量状态记录。"""

    step: int = 0
    last_loss: float = 0.0

    def update(self, loss: float) -> None:
        self.step += 1
        self.last_loss = loss


