"""分轨速度基准：同一段音频在 cpu / xpu / cuda 上各跑一遍，写最快的那个。

    python engine/scripts/bench_stems.py <音频.wav> [--seconds 30] [--devices cpu,xpu]

结果写 data/state/stems_bench.json（`best_device` 就是分轨默认会用的设备）。
为什么不用"理论算力"估：demucs 是混合时域/频域网络，瓶颈在 STFT 与内存搬运，
纸面 TFLOPS 排不出真实快慢，只能真跑。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def probe(device: str, script: Path, sample: Path, outdir: Path, model: str, python: str) -> dict:
    started = time.perf_counter()
    proc = subprocess.run(
        [python, str(script), str(sample), str(outdir),
         "--device", device, "--model", model],
        capture_output=True, text=True,
    )
    elapsed = round(time.perf_counter() - started, 2)
    ok = proc.returncode == 0 and (outdir / "vocal_stem.wav").is_file()
    return {
        "device": device,
        "ok": ok,
        "elapsed_s": elapsed,
        "detail": (proc.stdout.strip() or proc.stderr.strip())[-300:],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--devices", default="cpu,xpu,cuda")
    parser.add_argument("--model", default="htdemucs")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--out", default=str(project_root / "data" / "state" / "stems_bench.json"))
    parser.add_argument("--python", default="")
    args = parser.parse_args(argv)

    src = Path(args.audio)
    if not src.is_file():
        raise SystemExit(f"音频不存在：{src}")
    script = Path(__file__).with_name("separate_stems.py")
    # 必须用带 XPU 的那套解释器：XPU 版 torch 只装在 engine/venv_xpu 里，
    # 拿主 venv（torch+cpu）去跑 xpu 只会得到"没有可用设备"。
    python = args.python
    if not python:
        candidate = Path(__file__).resolve().parent.parent / "venv_xpu" / "Scripts" / "python.exe"
        python = str(candidate) if candidate.is_file() else sys.executable
    import tempfile

    work = Path(tempfile.gettempdir()) / "stems_bench"
    work.mkdir(parents=True, exist_ok=True)

    # 截一小段：跑全曲太慢，30s 足够看出设备间的差距
    import soundfile as sf

    data, sr = sf.read(str(src), always_2d=True, dtype="float32")
    frames = int(sr * args.seconds)
    sample = work / "sample.wav"
    sf.write(str(sample), data[:frames], sr, subtype="FLOAT")

    rows = []
    for device in [item.strip() for item in args.devices.split(",") if item.strip()]:
        outdir = work / device
        if outdir.exists():
            for stale in outdir.glob("*.wav"):
                stale.unlink()
        row = probe(device, script, sample, outdir, args.model, python)
        row["audio_s"] = round(min(args.seconds, len(data) / sr), 2)
        if row["ok"]:
            row["realtime_x"] = round(row["audio_s"] / max(row["elapsed_s"], 1e-6), 2)
        rows.append(row)
        print(f"{device:5s} ok={row['ok']} elapsed={row['elapsed_s']}s "
              f"realtime={row.get('realtime_x', 0)}x")

    usable = [row for row in rows if row["ok"]]
    best = min(usable, key=lambda row: row["elapsed_s"])["device"] if usable else "cpu"
    payload = {
        "audio": str(src.resolve()),
        "audio_s": rows[0]["audio_s"] if rows else 0,
        "model": args.model,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rows": rows,
        "best_device": best,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"best={best} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
