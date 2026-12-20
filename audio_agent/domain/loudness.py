"""响度与电平测量：ITU-R BS.1770-4 积分响度（LUFS）。

为什么自己实现而不是装 pyloudnorm：这个数字要跟旧项目对得上（那边用
pyloudnorm），而两套实现如果各自"差不多"，母带前后的 LUFS 差值就没有可比性
——"响度对齐到 -14"这件事要么按同一标准算，要么等于没算。

BS.1770 本身是公开标准且实现不长：K 加权（高架 + RLB 高通两级双二阶）
→ 400ms 分块、75% 重叠 → 绝对门限 -70 LUFS → 相对门限 -10 LU。
滤波器系数按当前采样率重算（标准给的 48k 数字不能直接套到 44.1k 上，
这一步做错会带来 0.1~0.3 LU 的系统偏差，比它想解决的门限问题还大）。
"""
from __future__ import annotations

from typing import Any

import numpy as np

# BS.1770 的 K 加权参数（与 pyloudnorm 的实现一致）
_SHELF_GAIN_DB = 3.999843853973347
_SHELF_Q = 0.7071752369554196
_SHELF_FC = 1681.974450955533
_HP_Q = 0.5003270373238773
_HP_FC = 38.13547087602444

_BLOCK_S = 0.4
_HOP_S = 0.1  # 75% 重叠
_ABS_GATE = -70.0
_REL_GATE = -10.0


def _high_shelf(rate: float) -> tuple[np.ndarray, np.ndarray]:
    a = 10 ** (_SHELF_GAIN_DB / 40.0)
    w0 = 2.0 * np.pi * _SHELF_FC / rate
    alpha = np.sin(w0) / (2.0 * _SHELF_Q)
    cos_w0 = np.cos(w0)
    sqrt_a = np.sqrt(a)
    b = np.array([
        a * ((a + 1) + (a - 1) * cos_w0 + 2 * sqrt_a * alpha),
        -2 * a * ((a - 1) + (a + 1) * cos_w0),
        a * ((a + 1) + (a - 1) * cos_w0 - 2 * sqrt_a * alpha),
    ])
    den = np.array([
        (a + 1) - (a - 1) * cos_w0 + 2 * sqrt_a * alpha,
        2 * ((a - 1) - (a + 1) * cos_w0),
        (a + 1) - (a - 1) * cos_w0 - 2 * sqrt_a * alpha,
    ])
    return b / den[0], den / den[0]


def _high_pass(rate: float) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * np.pi * _HP_FC / rate
    alpha = np.sin(w0) / (2.0 * _HP_Q)
    cos_w0 = np.cos(w0)
    b = np.array([(1 + cos_w0) / 2.0, -(1 + cos_w0), (1 + cos_w0) / 2.0])
    den = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    return b / den[0], den / den[0]


def k_weight(data: np.ndarray, rate: int) -> np.ndarray:
    """两级 K 加权。data 形状 (frames, channels)。"""
    from scipy.signal import lfilter

    out = np.asarray(data, dtype=np.float64)
    for b, a in (_high_shelf(float(rate)), _high_pass(float(rate))):
        out = lfilter(b, a, out, axis=0)
    return out


def integrated_loudness(data: np.ndarray, rate: int) -> float:
    """BS.1770-4 积分响度（LUFS）。静音返回 -inf，不返回 0 假值。"""
    frames = np.asarray(data, dtype=np.float64)
    if frames.ndim == 1:
        frames = frames[:, None]
    if frames.size == 0 or rate <= 0:
        return float("-inf")
    weighted = k_weight(frames, rate)
    block = max(1, int(round(_BLOCK_S * rate)))
    hop = max(1, int(round(_HOP_S * rate)))
    if weighted.shape[0] < block:
        return float("-inf")
    # 每块的"均方和"：各声道**先各自求均方再相加**（BS.1770 的声道权重都是 1.0）。
    # 这里如果要成"所有声道样本一起求均值"，立体声会被除以 2，读数整整低
    # 3.01 LU —— 实测同一段 20s 音频：错误写法 -15.83，pyloudnorm -12.79。
    starts = range(0, weighted.shape[0] - block + 1, hop)
    powers = np.array([
        float(np.sum(np.mean(weighted[s:s + block] ** 2, axis=0)))
        for s in starts
    ])
    powers = powers[powers > 0]
    if powers.size == 0:
        return float("-inf")
    loud = -0.691 + 10.0 * np.log10(powers)
    keep = powers[loud > _ABS_GATE]
    if keep.size == 0:
        return float("-inf")
    relative = -0.691 + 10.0 * np.log10(float(keep.mean())) + _REL_GATE
    keep = keep[(-0.691 + 10.0 * np.log10(keep)) > relative]
    if keep.size == 0:
        return float("-inf")
    return round(float(-0.691 + 10.0 * np.log10(float(keep.mean()))), 2)


def peak_dbfs(data: np.ndarray) -> float:
    """样本峰值（dBFS）。"""
    frames = np.asarray(data)
    if frames.size == 0:
        return float("-inf")
    peak = float(np.max(np.abs(frames)))
    if peak <= 0:
        return float("-inf")
    return round(20.0 * np.log10(peak), 2)


# 真峰值整首过采样的内存上限。超过就显式报错，不偷偷改成分块——
# 分块会在块边界造出假峰（滤波器瞬态），那个峰会被写进"交付是否合格"的判决里。
_TRUE_PEAK_MAX_SECONDS = 900.0


def true_peak_dbtp(data: np.ndarray, rate: int, oversample: int = 4) -> float:
    """真峰值（dBTP）：过采样后取样本峰值。

    BS.1770-4 附件 2 的做法：至少 4 倍过采样再按样本峰值算。不做这一步，
    文件里的 -1 dBFS 在 DAC 重建后可能高出 0.5–1.5 dB——"峰值 -1 就安全"
    是一句没有根据的话，而母带限幅器正是按这个数设的上限。

    为什么用 float32：4 倍过采样后数组会变成 4 倍长，float64 在 3 分钟的
    立体声上要 1GB；float32 的精度（约 1e-7 相对误差）对 0.01 dB 的读数
    绰绰有余，省下来的内存是实打实的。
    """
    frames = np.asarray(data, dtype=np.float32)
    if frames.size == 0 or rate <= 0:
        return float("-inf")
    if frames.ndim == 1:
        frames = frames[:, None]
    if frames.shape[0] > rate * _TRUE_PEAK_MAX_SECONDS:
        raise ValueError(
            f"真峰值整首过采样需要一次性载入 {frames.shape[0] / rate:.0f}s 音频，"
            f"超过 {_TRUE_PEAK_MAX_SECONDS:.0f}s 的安全上限。"
            "分块测量会在块边界造出假峰，先把它切开再逐段量。"
        )
    from scipy.signal import resample_poly

    upsampled = resample_poly(frames, oversample, 1, axis=0)
    peak = float(np.max(np.abs(upsampled))) if upsampled.size else 0.0
    if peak <= 0:
        return float("-inf")
    return round(20.0 * np.log10(peak), 2)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """布尔数组里的连续 True 段：[(起点, 长度)]。"""
    index = np.flatnonzero(mask)
    if index.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(index) > 1)
    starts = np.concatenate(([index[0]], index[breaks + 1]))
    ends = np.concatenate((index[breaks], [index[-1]])) + 1
    return [(int(s), int(e - s)) for s, e in zip(starts, ends)]


def clipping(
    data: np.ndarray,
    rate: int,
    *,
    ceiling: float = 0.99,
    min_run: int = 3,
    flat_run: int = 4,
    flat_ratio: float = 0.5,
) -> dict[str, Any]:
    """削波证据：满刻度平台 + 被削平后又被缩放的平顶。

    两把尺子缺一不可：

    1. `hard`：连续 ≥3 个样本 |x| ≥ 0.99。单个满刻度样本可能只是合法峰值
       （限幅器打出来的那一刻），连续三个才是"顶被按住了"。
    2. `flat`：连续 ≥4 个样本**逐位相等**，且电平不低于当前峰值的 `flat_ratio`。
       这条是为了一种很容易逃掉的证据：削波发生之后整体乘 0.8，满刻度计数
       立刻归零，但波形顶部那道水平线还在。只看第 1 条，等于允许用一条增益
       把证据洗掉。

    平顶门限用**相对峰值**而不是绝对电平：降增益之后平台电平跟着降，
    绝对门限（如 0.9）会漏掉；而 16bit 素材升采样留下的量化台阶集中在
    低电平，被相对门限挡掉。

    `clip_samples` 是两者的并集（硬削波平台同时满足平顶，不去重会重复计数）。
    """
    frames = np.asarray(data)
    if frames.size == 0:
        return {
            "clip_samples": 0, "clip_runs": 0, "max_run_ms": 0.0,
            "hard_samples": 0, "flat_samples": 0, "ceiling": ceiling,
            "silent": True,
        }
    if frames.ndim == 1:
        frames = frames[:, None]
    magnitude = np.max(np.abs(frames), axis=1)
    peak = float(magnitude.max())
    # 全零（数字静音）不是削波。这条分支是补上的：平顶门限按**峰值**的比例算，
    # 峰值为 0 时相对门限也是 0，`0 < 0` 不成立 → 每一帧都满足"不低于门限"，
    # 于是一份 0.2s 的静音成品报出 8820 个削波样本（=全部帧）。那个数会一路
    # 变成"削波超标"的交付判定，让智能体去修一个不存在的缺陷。
    if peak <= 0.0:
        return {
            "clip_samples": 0, "clip_runs": 0, "max_run_ms": 0.0,
            "hard_samples": 0, "flat_samples": 0, "ceiling": ceiling,
            "silent": True,
        }
    # 平顶的相对门限：跟着这份文件的峰值走，降增益不会改变判定。
    floor = flat_ratio * peak

    hard = np.zeros(magnitude.shape[0], dtype=bool)
    hard_runs = 0
    for start, length in _runs(magnitude >= ceiling):
        if length >= min_run:
            hard[start:start + length] = True
            hard_runs += 1

    # 逐位相等：所有声道在这一帧与上一帧完全相同。
    flat = np.zeros(magnitude.shape[0], dtype=bool)
    flat_runs = 0
    if magnitude.shape[0] > 1:
        same = np.all(np.diff(frames, axis=0) == 0, axis=1)
        same = np.concatenate(([False], same))
        for start, length in _runs(same):
            # `same` 标记的是"与前一帧相同"的帧，so run 长度为 n 时
            # 实际覆盖 n+1 个相同的样本。
            if length + 1 < flat_run:
                continue
            if magnitude[start] < floor:
                continue
            flat[start - 1:start + length] = True
            flat_runs += 1

    both = hard | flat
    runs = _runs(both)
    max_run = max((length for _s, length in runs), default=0)
    return {
        "clip_samples": int(both.sum()),
        "clip_runs": int(hard_runs + flat_runs),
        "max_run_ms": round(max_run / rate * 1000.0, 2) if rate > 0 else 0.0,
        "hard_samples": int(hard.sum()),
        "flat_samples": int(flat.sum()),
        "ceiling": ceiling,
        "silent": False,
    }


def delivery_report(data: np.ndarray, rate: int) -> dict[str, Any]:
    """一份交付验收快照：响度、真峰值、削波。三个数都来自这份音频本身。

    显式 `float()`：这些值会直接进档案 JSON，numpy 标量写不进去。

    `measurable` 是给调用方的一条硬信息：静音或过短的文件拿不到积分响度
    （`-inf`），这不是"响度很低"，是**没有可测对象**。谁来判交付，都得先看它。
    """
    clip = clipping(data, rate)
    lufs = float(integrated_loudness(data, rate))
    true_peak = float(true_peak_dbtp(data, rate))
    return {
        "lufs": lufs,
        "true_peak_dbtp": true_peak,
        "sample_peak_dbfs": float(peak_dbfs(data)),
        "clip_samples": int(clip["clip_samples"]),
        "clip": clip,
        "silent": bool(clip.get("silent")),
        "measurable": bool(np.isfinite(lufs) and np.isfinite(true_peak)),
        "rate": int(rate),
        "duration_s": round(float(np.asarray(data).shape[0]) / rate, 2) if rate > 0 else 0.0,
    }


def band_share(data: np.ndarray, rate: int, low: float, high: float) -> float:
    """一个频段的能量占比（FFT 功率），用于自适应低频搁架。"""
    mono = np.asarray(data, dtype=np.float64)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if mono.size == 0:
        return 0.0
    window = np.hanning(mono.size)
    power = np.abs(np.fft.rfft(mono * window)) ** 2
    freqs = np.fft.rfftfreq(mono.size, 1.0 / rate)
    total = float(power.sum()) or 1.0
    return float(power[(freqs >= low) & (freqs < high)].sum() / total)
