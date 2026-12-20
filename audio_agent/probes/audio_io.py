"""音频加载：唯一入口，解码失败显式报错。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import AgentError

DEFAULT_SR = 22050  # pyin 不需要 44.1k，降采样省算力且足够唱腔分析


def load_audio(path: str | Path, sr: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
    """加载音频为单声道 float32。文件缺失/解码失败一律抛错，不返回静音。"""
    p = Path(path)
    if not p.exists():
        raise AgentError(f"音频文件不存在：{p}。真机评测需要真实音频，不能用静音代替。")
    if not p.is_file():
        raise AgentError(f"音频路径不是文件：{p}")
    try:
        import soundfile as sf
    except ImportError as exc:
        raise AgentError("音频解码依赖 soundfile 未安装，无法做真机评测。") from exc
    try:
        y, file_sr = sf.read(str(p), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AgentError(f"音频解码失败：{p}（{exc}）。这是真实失败，不静音兜底。") from exc
    # 单声道化
    mono = y.mean(axis=1)
    if sr != file_sr:
        try:
            import librosa
            mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
        except Exception as exc:
            raise AgentError(f"音频重采样失败：{p}（{exc}）") from exc
    if mono.size == 0:
        raise AgentError(f"音频为空：{p}")
    if not np.all(np.isfinite(mono)):
        raise AgentError(f"音频含非有限值（NaN/Inf）：{p}")
    return np.asarray(mono, dtype=np.float32), sr
