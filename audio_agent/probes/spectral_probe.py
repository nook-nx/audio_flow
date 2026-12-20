"""频谱探针：从真实波形算频段分布。

能量曲线**不在这里**了：它需要"段落"这个坐标系，而段落来自 StructureCheck。
把两者塞进同一个探针的后果实测过——没有段落时只能用首尾各 1/3 冒充主副歌，
读数看起来正常、对象却是错的（结尾带 outro 的歌会被读成"副歌更轻"）。
测量对象不同，就该是两个能力、两套前置。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import AgentError
from .audio_io import load_audio


def analyze_spectrum(
    audio_path: str,
    *,
    sr: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> dict[str, Any]:
    """计算频段占比。失败显式报错。"""
    try:
        import librosa
    except ImportError as exc:
        raise AgentError("频谱探针依赖 librosa 未安装") from exc
    y, actual_sr = load_audio(audio_path, sr=sr)
    try:
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
        freq = librosa.fft_frequencies(sr=actual_sr, n_fft=n_fft)
        power = S ** 2
        total = float(power.sum()) + 1e-12
        bands = {
            "low": (20, 250), "mud": (250, 500), "body": (500, 2000),
            "presence": (2000, 6000), "air": (6000, min(12000, actual_sr / 2)),
        }
        bands_pct = {
            name: round(float(power[(freq >= lo) & (freq < hi)].sum()) / total, 4)
            for name, (lo, hi) in bands.items()
        }
        # 频段用**占比**本身，不用"是否达标"的合成分数：
        # 合成分数只有一个方向，而 air 不能太少、mud 不能太多，必须两头都能表达。
        spectral_balance = {
            "air": bands_pct["air"],
            "mud": bands_pct["mud"],
        }
        return {
            "bands_pct": bands_pct,
            "spectral_balance": spectral_balance,
            "duration_sec": round(len(y) / actual_sr, 3),
        }
    except AgentError:
        raise
    except Exception as exc:
        raise AgentError(f"频谱分析失败：{exc}") from exc
