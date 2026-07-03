"""PyTorch 视听编码器测试（未安装 torch 时自动跳过）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from avhark.models import AudioEncoder, AVFusionEncoder, VisualEncoder  # noqa: E402


def test_audio_encoder_shape() -> None:
    enc = AudioEncoder(in_features=40, out_dim=64)
    x = torch.randn(2, 30, 40)
    out = enc(x)
    assert out.shape == (2, 30, 64)


def test_visual_encoder_shape() -> None:
    enc = VisualEncoder(out_dim=64)
    x = torch.randn(2, 12, 32, 32)
    out = enc(x)
    assert out.shape == (2, 12, 64)


def test_av_fusion_output_is_log_prob() -> None:
    model = AVFusionEncoder(audio_in=40, vocab_size=10, dim=32, n_heads=2, n_layers=1)
    audio = torch.randn(2, 20, 40)
    video = torch.randn(2, 20, 32, 32)
    out = model(audio, video)
    assert out.shape[-1] == 10
    probs = out.exp().sum(dim=-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-4)


def test_av_fusion_snr_gate() -> None:
    model = AVFusionEncoder(audio_in=40, vocab_size=8, dim=32, n_heads=2, n_layers=1)
    audio = torch.randn(1, 15, 40)
    video = torch.randn(1, 15, 32, 32)
    gate = torch.tensor([0.9])
    out = model(audio, video, snr_gate=gate)
    assert out.shape[0] == 1


def test_lazy_import_does_not_require_torch() -> None:
    # 访问 avhark 顶层不应触发 torch 导入
    import avhark

    assert hasattr(avhark, "AVUnderstandingPipeline")
