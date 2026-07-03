"""CLI 测试。"""

from __future__ import annotations

import numpy as np

from avhark.cli import main


def _write_npz(path: str, with_speakers: bool = True) -> None:
    sr = 16000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    wav = 0.5 * np.sin(2 * np.pi * 220 * t)
    frames = np.random.default_rng(0).random((10, 16, 16))
    lp = np.full((8, 4), -10.0)
    for i, sym in enumerate([0, 1, 0, 2, 0, 3, 0, 1]):
        lp[i, sym] = 0.0
    arrays = {"waveform": wav, "frames": frames, "log_probs": lp}
    if with_speakers:
        arrays["speaker_embeddings"] = np.random.default_rng(1).random((8, 8))
    np.savez(path, **arrays)


def test_cli_no_command() -> None:
    assert main([]) == 1


def test_cli_understand_text(tmp_path, capsys) -> None:
    npz = tmp_path / "sample.npz"
    _write_npz(str(npz))
    code = main(["understand", str(npz)])
    out = capsys.readouterr().out
    assert code == 0
    assert "转写结果" in out


def test_cli_understand_json(tmp_path, capsys) -> None:
    npz = tmp_path / "sample.npz"
    _write_npz(str(npz))
    code = main(["understand", str(npz), "--json"])
    out = capsys.readouterr().out
    assert code == 0
    assert "transcript" in out


def test_cli_understand_missing_array(tmp_path, capsys) -> None:
    npz = tmp_path / "bad.npz"
    np.savez(str(npz), waveform=np.zeros(100))
    code = main(["understand", str(npz)])
    assert code == 2


def test_cli_info(tmp_path, capsys) -> None:
    npz = tmp_path / "sample.npz"
    _write_npz(str(npz), with_speakers=False)
    code = main(["info", str(npz)])
    out = capsys.readouterr().out
    assert code == 0
    assert "estimated_snr_db" in out


def test_cli_beam(tmp_path) -> None:
    npz = tmp_path / "sample.npz"
    _write_npz(str(npz))
    assert main(["understand", str(npz), "--decoder", "beam"]) == 0
