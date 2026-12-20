"""人声轨 / 伴奏轨的交付前自检。

分轨不是“多两个文件”就算完：两轨必须都在、时长与成品一致、不是静音。
这里只做机械验收，不评价分离质量——分离质量要靠人听。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _rms_db(path: Path) -> float:
    import soundfile as sf

    data, _rate = sf.read(str(path), always_2d=True)
    if not len(data):
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(data.astype(np.float64)))))
    return round(20.0 * np.log10(max(rms, 1e-12)), 2)


def check_audio(path: str | Path, *, expected_seconds: float | None = None) -> dict[str, Any]:
    """单轨交付前自检：存在、不是静音、时长是否有明显偏差。"""
    import soundfile as sf

    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return {"status": "fail", "missing": str(p)}
    info = sf.info(str(p))
    data, _rate = sf.read(str(p), always_2d=True)
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    rms = float(np.sqrt(np.mean(np.square(data.astype(np.float64))))) if len(data) else 0.0
    seconds = round(info.frames / max(1, info.samplerate), 3)
    # “时长对不对”首先防的是少唱/截断；多出来的尾奏不是 composition 缺陷。
    # 短于谱面 2 秒即视为没唱完；长于谱面 12%+6 秒才提示尾部异常长。
    if expected_seconds is None:
        short = long = False
        duration_ok = True
    else:
        short = seconds < float(expected_seconds) - 2.0
        long = seconds > float(expected_seconds) + max(6.0, float(expected_seconds) * 0.12)
        duration_ok = not short
    status = "pass" if peak > 1e-5 and duration_ok else "warn"
    return {
        "status": status,
        "seconds": seconds,
        "samplerate": info.samplerate,
        "channels": info.channels,
        "peak": round(peak, 4),
        "rms_db": round(20.0 * np.log10(max(rms, 1e-12)), 2),
        "duration_ok": duration_ok,
        "duration_short": short,
        "duration_long": long,
    }


def check_stems(mix: str | Path, vocal: str | Path, accompaniment: str | Path) -> dict[str, Any]:
    import soundfile as sf

    paths = {"mix": Path(mix), "vocal": Path(vocal), "accompaniment": Path(accompaniment)}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        return {"status": "fail", "missing": missing, "tracks": {}}

    tracks: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        info = sf.info(str(path))
        tracks[name] = {
            "path": str(path),
            "seconds": round(info.frames / max(1, info.samplerate), 3),
            "samplerate": info.samplerate,
            "channels": info.channels,
            "rms_db": _rms_db(path),
        }

    mix_s = tracks["mix"]["seconds"]
    duration_ok = all(abs(tracks[name]["seconds"] - mix_s) <= 1.5
                      for name in ("vocal", "accompaniment"))
    silent = [name for name in ("vocal", "accompaniment")
              if tracks[name]["rms_db"] <= -55.0]
    status = "pass" if duration_ok and not silent else "warn"
    return {
        "status": status,
        "duration_ok": duration_ok,
        "silent": silent,
        "tracks": tracks,
    }
