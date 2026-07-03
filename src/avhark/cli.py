"""avhark 命令行入口：对单个音视频特征做视听理解并打印结果。

为了保持零重依赖、可在 CI 中稳定运行，CLI 接受 ``.npz`` 特征文件而非原始
媒体（音视频解码交给用户侧的 ffmpeg / opencv）。``.npz`` 中约定包含
``waveform``、``frames``、``log_probs``，可选 ``speaker_embeddings``。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import numpy as np

from . import __version__
from .pipeline import AVUnderstandingPipeline, PipelineConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="avhark",
        description="视听语音理解框架 —— 命令行工具",
    )
    parser.add_argument("--version", action="version", version=f"avhark {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("understand", help="对 .npz 特征做视听理解")
    run.add_argument("input", help="包含 waveform/frames/log_probs 的 .npz 文件")
    run.add_argument("--decoder", choices=["greedy", "beam"], default="greedy")
    run.add_argument("--beam-width", type=int, default=8)
    run.add_argument("--sr", type=int, default=16000)
    run.add_argument("--json", action="store_true", help="以 JSON 输出结果")

    info = sub.add_parser("info", help="打印一段波形的信号统计")
    info.add_argument("input", help="包含 waveform 的 .npz 文件")
    info.add_argument("--sr", type=int, default=16000)
    return parser


def _cmd_understand(args: argparse.Namespace) -> int:
    data = np.load(args.input)
    for key in ("waveform", "frames", "log_probs"):
        if key not in data:
            print(f"错误：输入缺少必需数组 '{key}'", file=sys.stderr)
            return 2
    config = PipelineConfig(sr=args.sr, decoder=args.decoder, beam_width=args.beam_width)
    pipe = AVUnderstandingPipeline(config)
    spk = None
    if "speaker_embeddings" in data:
        spk = data["speaker_embeddings"]
    result = pipe.understand(data["waveform"], data["frames"], data["log_probs"], spk)

    if args.json:
        payload = {
            "transcript": result.transcript,
            "tokens": result.tokens,
            "estimated_snr_db": round(result.estimated_snr_db, 3),
            "num_speakers": result.num_speakers(),
            "speaker_segments": [
                {"start": round(s, 3), "end": round(e, 3), "speaker": spk}
                for s, e, spk in result.speaker_segments
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"转写结果 : {result.transcript}")
        print(f"估计信噪比: {result.estimated_snr_db:.2f} dB")
        print(f"说话人数 : {result.num_speakers()}")
        print(f"语音活动帧: {int(result.voice_activity.sum())}/{result.voice_activity.size}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    data = np.load(args.input)
    if "waveform" not in data:
        print("错误：输入缺少 'waveform'", file=sys.stderr)
        return 2
    pipe = AVUnderstandingPipeline(PipelineConfig(sr=args.sr))
    report = pipe.signal_report(data["waveform"])
    for k, v in report.items():
        print(f"{k:18s}: {v:.4f}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "understand":
        return _cmd_understand(args)
    if args.command == "info":
        return _cmd_info(args)
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
