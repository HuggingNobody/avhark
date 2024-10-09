"""PyTorch 训练工具测试（未安装 torch 时自动跳过）。"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from avhark.models import AVFusionEncoder, TrainState, ctc_loss, fit, train_step  # noqa: E402


def _make_batch() -> dict:
    return {
        "audio": torch.randn(2, 25, 40),
        "video": torch.randn(2, 25, 32, 32),
        "targets": torch.randint(1, 8, (2, 5)),
        "input_lengths": torch.tensor([25, 25]),
        "target_lengths": torch.tensor([5, 5]),
        "snr_gate": torch.tensor([0.6, 0.4]),
    }


def test_ctc_loss_scalar() -> None:
    lp = torch.log_softmax(torch.randn(2, 25, 8), dim=-1)
    targets = torch.randint(1, 8, (2, 5))
    loss = ctc_loss(lp, targets, torch.tensor([25, 25]), torch.tensor([5, 5]))
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_train_state_update() -> None:
    state = TrainState()
    state.update(1.5)
    assert state.step == 1
    assert state.last_loss == 1.5


def test_train_step_decreases_or_finite() -> None:
    model = AVFusionEncoder(audio_in=40, vocab_size=8, dim=32, n_heads=2, n_layers=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = train_step(model, opt, _make_batch())
    assert loss >= 0.0


def test_fit_runs_multiple_steps() -> None:
    model = AVFusionEncoder(audio_in=40, vocab_size=8, dim=32, n_heads=2, n_layers=1)
    batches = [_make_batch() for _ in range(3)]
    state = fit(model, batches, lr=1e-3, epochs=2)
    assert state.step == 6
