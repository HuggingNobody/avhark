"""可选的深度模型子包（需要 ``pip install avhark[torch]``）。

本子包提供基于 PyTorch 的视听编码器与训练工具。为了让 ``import avhark`` 在
没有安装 torch 时依然可用，这里通过模块级 ``__getattr__`` 惰性加载具体类：
只有当你真正访问 ``avhark.models.AudioEncoder`` 等名字时才会导入 torch。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "AudioEncoder",
    "VisualEncoder",
    "AVFusionEncoder",
    "ctc_loss",
    "TrainState",
    "train_step",
    "fit",
]

if TYPE_CHECKING:
    from .encoders import AudioEncoder, AVFusionEncoder, VisualEncoder
    from .train import TrainState, ctc_loss, fit, train_step


_ENCODERS = {"AudioEncoder", "VisualEncoder", "AVFusionEncoder"}
_TRAIN = {"ctc_loss", "TrainState", "train_step", "fit"}


def __getattr__(name: str) -> Any:
    if name in _ENCODERS:
        from . import encoders

        return getattr(encoders, name)
    if name in _TRAIN:
        from . import train

        return getattr(train, name)
    raise AttributeError(f"module 'avhark.models' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
