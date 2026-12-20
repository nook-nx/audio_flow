"""MasterEQ：真实母带处理（EQ + 响度对齐 + 峰值限制），非破坏性写新文件。

为什么这条能力必须是真处理而不是 mock：
`spectral_balance` 是目标维度（air 占比 ≥1%），它的修复路径就是 MasterEQ。
只有 mock 时，空气感不足这条 gap 会指向一个拿不出现实动作的能力——智能体
要么重复调用它（分数不动），要么请人插手。而"高频发闷"恰恰是纯 DSP 就能
真解决的一类问题，不该占用人。

链路顺序沿用旧项目已验证的 folk-safe 预设（这是被耳朵验收过的顺序，
换顺序会改变互调结果）：高通 → 低频动态控制 → 自适应低频搁架 → mud cut
→ presence → air shelf → LUFS 对齐 → look-ahead 峰值限制 → 淡入淡出。

非破坏性：写到 `<原名>_mastered.flac`，原文件不动。母带是"可回退的一步"，
in-place 改写会让"母带前后"的对比失去参照物。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ...domain.loudness import band_share, integrated_loudness, peak_dbfs
from ...errors import AgentError
from ...events import EventLog
from ...state import AgentState

# 默认旋钮（folk-safe 预设的数值；可被 args 覆盖，便于按归因单独调一档）
DEFAULTS: dict[str, float] = {
    "target_lufs": -14.0,
    "highpass_hz": 30.0,
    "mud_cut_hz": 320.0,
    "mud_cut_db": -1.2,
    "presence_hz": 3500.0,
    "presence_db": 1.5,
    "air_hz": 9000.0,
    "air_db": 0.8,
    "low_shelf_hz": 100.0,
    "low_shelf_q": 0.7,
    "peak_ceiling_db": -1.0,
    # 交付目标是真峰值（dBTP），不是样本峰值。两者在 EQ 之后能差 0.8 dB：
    # 实测母带成品 sample −1.00 dBFS / true peak −0.19 dBTP，按流媒体要求已超标。
    "true_peak_ceiling_db": -1.0,
    "fade_in": 0.15,
    "fade_out": 4.0,
    "gain_clamp_low": -12.0,
    "gain_clamp_high": 6.0,
}

# 低频占比 → 低频搁架衰减（越低频越肥，压得越多）
LOW_SHELF_TIERS = ((0.45, -2.5), (0.38, -1.5), (0.32, -0.8))


def _peaking(rate: int, f0: float, gain_db: float, q: float = 1.0):
    a = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / rate
    alpha = np.sin(w0) / (2.0 * q)
    cos_w0 = np.cos(w0)
    b = np.array([1 + alpha * a, -2 * cos_w0, 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * cos_w0, 1 - alpha / a])
    return b / den[0], den / den[0]


def _high_shelf(rate: int, f0: float, gain_db: float, slope: float = 1.0):
    a = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / rate
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / 2.0 * np.sqrt((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0)
    sqrt_a = 2.0 * np.sqrt(a) * alpha
    b = np.array([
        a * ((a + 1) + (a - 1) * cos_w0 + sqrt_a),
        -2 * a * ((a - 1) + (a + 1) * cos_w0),
        a * ((a + 1) + (a - 1) * cos_w0 - sqrt_a),
    ])
    den = np.array([
        (a + 1) - (a - 1) * cos_w0 + sqrt_a,
        2 * ((a - 1) - (a + 1) * cos_w0),
        (a + 1) - (a - 1) * cos_w0 - sqrt_a,
    ])
    return b / den[0], den / den[0]


def _limit_peak(data: np.ndarray, rate: int, ceiling_db: float) -> np.ndarray:
    """Look-ahead 峰值限制。不用软饱和——饱和会在长音尾巴上生出可听的谐波。

    增益包络必须**向量化**求：一首 100s 立体声有 480 万个采样点，逐点递推的
    Python 循环要跑好几秒，而这类"每次改一档旋钮都要重跑"的操作不该把时间
    花在解释器上。做法是 min-filter 取瞬时快攻 + 一阶低通做慢释放，最后对
    两者取较小值——快攻那一段不能被释放平滑拖慢，否则削不住峰。
    """
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    from scipy.signal import lfilter

    ceiling = 10.0 ** (ceiling_db / 20.0)
    lookahead = max(1, int(rate * 0.005))
    attack = max(1, int(rate * 0.001))
    release = max(1, int(rate * 0.050))
    peak = np.max(np.abs(data), axis=1)
    envelope = maximum_filter1d(peak, size=lookahead * 2 + 1, mode="nearest")
    wanted = np.minimum(1.0, ceiling / np.maximum(envelope, 1e-9))
    fast = minimum_filter1d(wanted, size=attack * 2 + 1, mode="nearest")
    coeff = 1.0 - np.exp(-1.0 / release)
    smooth = lfilter([coeff], [1.0, -(1.0 - coeff)], fast)
    gain = np.minimum(smooth, wanted)
    out = data * gain[:, None]
    overshoot = float(np.max(np.abs(out))) if out.size else 0.0
    if overshoot > ceiling:
        out *= ceiling / overshoot
    return out


def _true_peak_guard(
    data: np.ndarray, rate: int, ceiling_db: float
) -> tuple[np.ndarray, float]:
    """把真峰值压到 ceiling 以下：整体线性增益，不动任何参数。

    为什么必须有这一步：`_limit_peak` 限的是**样本**峰值，而 EQ（presence /
    air shelf）会抬高样本之间的重建峰。实测同一份成品——
    母带前 sample −1.00 dBFS / true peak −0.96 dBTP，
    母带后 sample −1.00 dBFS / true peak **−0.19 dBTP**：
    "响度到了、峰值也限了"，但按 −1 dBTP 的交付标准它其实超标 0.8 dB。

    线性缩放对真峰值是精确的（过采样是线性滤波，缩放前后比值不变），
    所以一次算准即可，不需要迭代；剩下的浮点误差再量一次确认。
    """
    from ...domain.loudness import true_peak_dbtp

    peak = true_peak_dbtp(data, rate)
    if peak == float("-inf"):
        raise AgentError("母带输出没有可测峰值（全静音？），不放行")
    if peak <= ceiling_db:
        return data, 0.0
    gain_db = float(ceiling_db - peak)
    scaled = data * (10.0 ** (gain_db / 20.0))
    check = true_peak_dbtp(scaled, rate)
    if check > ceiling_db + 0.05:
        # 理论上到不了这里（线性缩放），真到了说明读数本身不可信——
        # 不静默放宽，直接报错，别让一份超标文件带着"已限幅"的标签出去。
        raise AgentError(
            f"真峰值限幅未收敛：目标 {ceiling_db} dBTP，缩放 {gain_db:.2f} dB 后仍为 "
            f"{check} dBTP。读数或信号有问题，不放行。"
        )
    return scaled, round(gain_db, 2)


def _dynamic_low_control(data: np.ndarray, rate: int) -> np.ndarray:
    """只在 80-180Hz 能量明显过强时压它，避免整曲低频糊成一片。

    用包络驱动的比值压缩，而不是静态 EQ：静态 EQ 会把本来就正常的段落
    一起削薄，而"低频只在副歌糊"是这类成品的典型形态。
    """
    if data.shape[0] < rate // 10:
        return data
    from scipy.signal import butter, lfilter, sosfilt

    sos = butter(2, (80.0, 180.0), btype="bandpass", fs=rate, output="sos")
    band = sosfilt(sos, data, axis=0)
    env = np.sqrt(np.mean(band ** 2, axis=1) + 1e-12)
    threshold = 10 ** (-26.0 / 20.0)
    ratio = 3.0
    max_reduce_db = 2.5
    over = env > threshold
    if not np.any(over):
        return data
    reduce_db = np.zeros_like(env)
    reduce_db[over] = np.minimum(
        max_reduce_db,
        20.0 * np.log10(env[over] / threshold) * (1.0 - 1.0 / ratio),
    )
    target_gain = 10.0 ** (-reduce_db / 20.0)
    # 单极平滑（20ms）：避免在块边界产生"抽气"。用 lfilter 而不是 convolve——
    # 480 万点 × 960 抽头的直接卷积要跑几十秒，而这是一步可以免费做对的数学。
    coeff = 1.0 - np.exp(-1.0 / max(1.0, rate * 0.02))
    smooth = lfilter([coeff], [1.0, -(1.0 - coeff)], target_gain)
    return data * smooth[:, None]


def _fades(data: np.ndarray, rate: int, fade_in: float, fade_out: float) -> np.ndarray:
    length = data.shape[0]
    n_in = min(int(fade_in * rate), length // 4)
    n_out = min(int(fade_out * rate), length // 3)
    if n_in > 0:
        data[:n_in] *= np.linspace(0.0, 1.0, n_in)[:, None]
    if n_out > 0:
        # 等功率余弦收尾：线性淡出在结尾听起来像"被掐断"
        t = np.linspace(0.0, 1.0, n_out)[:, None]
        data[-n_out:] *= np.cos(t * np.pi / 2.0) ** 2
    return data


def _low_shelf_gain(data: np.ndarray, rate: int) -> float:
    share = band_share(data, rate, 40.0, 200.0)
    for threshold, gain in LOW_SHELF_TIERS:
        if share >= threshold:
            return gain
    return 0.0


class MasterEqTool:
    """MasterEQ：整曲母带。"""

    def execute(
        self, state: AgentState, args: dict[str, Any], events: EventLog
    ) -> dict[str, Any]:
        src = state.artifacts.get("audio_path") or args.get("audio_path")
        if not src or not Path(str(src)).is_file():
            raise AgentError("MasterEQ 需要真实成品音频，当前状态没有可用的 audio_path")
        src_path = Path(str(src))
        params = {**DEFAULTS, **{k: float(v) for k, v in args.items()
                                 if k in DEFAULTS and isinstance(v, (int, float))}}

        try:
            data, rate = sf.read(str(src_path), always_2d=True)
        except Exception as exc:  # noqa: BLE001 - 交给下面的显式错误
            raise AgentError(f"MasterEQ 读取失败：{exc}") from exc
        if data.size == 0 or rate <= 0:
            raise AgentError(f"MasterEQ 输入无效（空音频或非法采样率）：{src_path}")
        data = data.astype(np.float64, copy=False)

        from scipy.signal import butter, lfilter, sosfilt

        before = self._snapshot(data, rate)
        sos = butter(2, params["highpass_hz"], btype="highpass", fs=rate, output="sos")
        data = sosfilt(sos, data, axis=0)
        data = _dynamic_low_control(data, rate)
        shelf_db = _low_shelf_gain(data, rate)
        if shelf_db:
            b, a = _peaking(rate, params["low_shelf_hz"], shelf_db, params["low_shelf_q"])
            data = lfilter(b, a, data, axis=0)
        b, a = _peaking(rate, params["mud_cut_hz"], params["mud_cut_db"], 1.0)
        data = lfilter(b, a, data, axis=0)
        b, a = _peaking(rate, params["presence_hz"], params["presence_db"], 0.9)
        data = lfilter(b, a, data, axis=0)
        b, a = _high_shelf(rate, params["air_hz"], params["air_db"])
        data = lfilter(b, a, data, axis=0)

        loud = integrated_loudness(data, rate)
        if loud == float("-inf"):
            raise AgentError("MasterEQ 处理后的音频没有可测响度（全静音？），不放行")
        gain_db = float(np.clip(
            params["target_lufs"] - loud,
            params["gain_clamp_low"], params["gain_clamp_high"],
        ))
        data *= 10.0 ** (gain_db / 20.0)
        data = _limit_peak(data, rate, params["peak_ceiling_db"])
        data = _fades(data, rate, params["fade_in"], params["fade_out"])
        # 顺序有意如此：先淡入淡出，再限真峰值——guard 量到的就是最终波形。
        data, tp_gain_db = _true_peak_guard(
            data, rate, float(params["true_peak_ceiling_db"])
        )

        out_path = src_path.with_name(f"{src_path.stem}_mastered.flac")
        sf.write(str(out_path), data, rate, subtype="PCM_24")
        after = self._snapshot(data, rate)

        report = {
            "before": before,
            "after": after,
            "gain_db": round(gain_db, 2),
            "true_peak_gain_db": tp_gain_db,
            "low_shelf_db": shelf_db,
            "params": params,
            "audio": str(out_path),
        }
        events.emit(
            "agent.tool.result", 0, provider="dsp-mastering",
            note="母带：EQ + 响度对齐 + 峰值限制 + 真峰值守卫（原文件保留）",
            source=str(src_path), output=str(out_path),
            lufs_before=before["lufs"], lufs_after=after["lufs"],
            air_before=before["air_share"], air_after=after["air_share"],
            peak_after=after["peak_dbfs"], true_peak_after=after["true_peak_dbtp"],
            true_peak_gain_db=tp_gain_db,
        )
        return {
            "audio": str(out_path),
            "audio_path": str(out_path),
            "master_report": report,
        }

    @staticmethod
    def _snapshot(data: np.ndarray, rate: int) -> dict[str, Any]:
        """母带前后用同一套口径取快照，差值才有意义。"""
        from ...domain.loudness import true_peak_dbtp

        return {
            "lufs": integrated_loudness(data, rate),
            "peak_dbfs": peak_dbfs(data),
            "true_peak_dbtp": true_peak_dbtp(data, rate),
            "air_share": round(band_share(data, rate, 6000.0, 12000.0), 4),
            "low_share": round(band_share(data, rate, 40.0, 200.0), 4),
            "presence_share": round(band_share(data, rate, 2000.0, 6000.0), 4),
        }


def load() -> MasterEqTool:
    return MasterEqTool()
