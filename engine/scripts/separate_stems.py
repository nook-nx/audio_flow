"""Demucs 分轨：成品 → 人声轨 + 伴奏轨，设备可指定。

用法：
    python separate_stems.py <输入.wav> <输出目录> [--device auto|cpu|xpu|cuda] [--model htdemucs]

- `auto`：xpu > cuda > cpu（Intel Arc 上实测比 CPU 快，见 data/state/stems_bench.json）
- 只认这一个输出契约：<输出目录>/vocal_stem.wav、<输出目录>/accompaniment_stem.wav
- 音频读写走 soundfile，不依赖 torchcodec / torchaudio 的后端（XPU 环境里没有可用后端）
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def pick_device(want: str) -> str:
    want = (want or "auto").strip().lower()
    if want == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if want == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise SystemExit("这台机器没有可用的 XPU，改用 --device cpu")
    if want == "cuda" and not torch.cuda.is_available():
        raise SystemExit("这台机器没有可用的 CUDA，改用 --device cpu")
    return want


def load_audio(path: Path, samplerate: int) -> torch.Tensor:
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    wav = torch.from_numpy(data.T.copy())  # [channels, samples]
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if sr != samplerate:
        # 线性插值足够分轨用：只是换采样率，不改内容
        target = int(round(wav.shape[1] * samplerate / sr))
        wav = torch.nn.functional.interpolate(
            wav.unsqueeze(0), size=target, mode="linear", align_corners=False
        ).squeeze(0)
    return wav


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("outdir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model", default="htdemucs")
    parser.add_argument("--overlap", type=float, default=0.25)
    args = parser.parse_args(argv)

    src = Path(args.source)
    outdir = Path(args.outdir)
    if not src.is_file():
        raise SystemExit(f"输入不存在：{src}")
    outdir.mkdir(parents=True, exist_ok=True)

    device = pick_device(args.device)
    started = time.perf_counter()

    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model(args.model)
    model.eval()
    model.to(device)
    wav = load_audio(src, int(model.samplerate))

    with torch.no_grad():
        sources = apply_model(
            model, wav.unsqueeze(0).to(device),
            device=device, shifts=0, split=True,
            overlap=args.overlap, progress=False,
        )[0]

    names = list(model.sources)
    vocals = sources[names.index("vocals")].detach().cpu()
    others = [s for i, s in enumerate(sources) if i != names.index("vocals")]
    accomp = torch.stack(others).sum(dim=0).detach().cpu()

    vocal_path = outdir / "vocal_stem.wav"
    accomp_path = outdir / "accompaniment_stem.wav"
    sr = int(model.samplerate)
    # 峰值归一只是防削波：分轨是给测量用的，不该把动态压掉
    for tensor, path in ((vocals, vocal_path), (accomp, accomp_path)):
        peak = float(tensor.abs().max()) if tensor.numel() else 0.0
        scale = (0.99 / peak) if peak > 0.99 else 1.0
        sf.write(str(path), (tensor * scale).T.numpy(), sr, subtype="FLOAT")

    elapsed = time.perf_counter() - started
    duration = wav.shape[1] / sr
    print(
        f"device={device} model={args.model} audio={duration:.1f}s "
        f"elapsed={elapsed:.1f}s realtime={duration / max(elapsed, 1e-6):.2f}x",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
