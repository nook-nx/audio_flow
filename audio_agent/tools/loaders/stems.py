"""分轨工具：把成品拆成人声轨与伴奏轨（Demucs）。

为什么音高测量必须先用它：
ACE 出的是整轨混音，pyin 在混音上会被贝斯/低频声部抢走 F0。实测同一份成品
（38.6s，女声）——整轨 F0 中位数 57.0（A3 以下）、p10 45.0（A2，那是贝斯），
人声轨中位数 61.2。差了整整 4 个半音，且 p10 直接把音高拉到低八度。
在这种数据上算出来的"符号偏差中位数 -12.0 半音"会被归因器读成"整体移调一个
八度"——于是智能体去移调乐谱，而真正的错在**我量错了对象**。

这就是把"感官"修对的优先级高于调参的原因：测量对象错了，后面每一步推理
都在错误的事实上继续。

实现上不重造轮子：用本机已发现的引擎解释器跑旧项目验证过的 Demucs 脚本
（htdemucs，CPU 约 35s）。失败显式报错，不退回"在混音上测"这种降级。
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from ...errors import AgentError
from ...events import EventLog
from ...probes.host_probe import HostProfile, probe_host
from ...state import AgentState

_HOST_CACHE: HostProfile | None = None
# Demucs 分离的墙钟上限。实测这台机器 30s 音频要 181s（0.17x 实时），
# 一首 3 分半的歌约 20 分钟，600s 根本不够，给到 40 分钟。
TIMEOUT_S = 2400
def _device_file() -> Path:
    """上次基准测出来的最快设备：bench 写它，分轨读它，省得每次都探一遍。"""
    from ...paths import state_file

    return state_file("stems_bench.json")


def _preferred_device() -> str:
    """用基准测出来的赢家；没测过就让脚本自己 auto（xpu > cuda > cpu）。"""
    try:
        raw = json.loads(_device_file().read_text(encoding="utf-8"))
        best = str(raw.get("best_device") or "").strip()
        if best in {"cpu", "xpu", "cuda"}:
            return best
    except (OSError, ValueError):
        pass
    return "auto"


def _host() -> HostProfile:
    global _HOST_CACHE
    if _HOST_CACHE is None:
        _HOST_CACHE = probe_host()
    return _HOST_CACHE


def _engine_python(host: HostProfile) -> tuple[str, Path]:
    """找到跑得动 Demucs 的解释器与引擎根目录。

    不猜路径：脚本来自宿主探测发现的引擎根，解释器优先用**这套引擎自己的**
    venv（Demucs 装在哪套环境里，只有那套认得）。
    """
    scripts = [a for a in host.assets if a.kind == "script"]
    if not scripts:
        raise AgentError("本机未发现引擎脚本，无法定位分轨脚本")
    engine_root = Path(scripts[0].path).parents[1]
    root = engine_root.resolve()
    own = [a for a in host.accelerators if root in Path(a.python).resolve().parents]
    acc = max(own, key=lambda a: (a.usable, a.free_gb)) if own else host.render_python
    if acc is None:
        raise AgentError("引擎目录下没有可执行解释器——无法做分轨，也不假装能分")
    script = engine_root / "scripts" / "separate_stems.py"
    if not script.is_file():
        raise AgentError(f"分轨脚本不存在：{script}（不退回在混音上测音高）")
    return acc.python, script


class StemSplitTool:
    """StemSplit：成品 → 人声轨 + 伴奏轨。"""

    def __init__(self, host: HostProfile | None = None) -> None:
        self.host = host or _host()

    def execute(self, state: AgentState, args: dict[str, Any], events: EventLog) -> dict[str, Any]:
        audio = state.artifacts.get("audio_path") or args.get("audio_path")
        if not audio:
            raise AgentError("分轨需要真实成品音频，当前状态没有 audio_path")
        src = Path(str(audio))
        if not src.is_file():
            raise AgentError(f"分轨源文件不存在：{src}")

        out_dir = Path(args.get("output_dir") or (src.parent / f"{src.stem}_stems"))
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            python, script = _engine_python(self.host)
        except AgentError as exc:
            # 分轨不可用不该把整轮循环打死：音高只是"测不了"，不是"歌坏了"。
            events.emit("agent.tool.unavailable", 0, capability="StemSplit",
                        reason=str(exc))
            return {"_unavailable": True, "_reason": str(exc)}

        events.emit(
            "agent.tool.call", 0, provider="demucs",
            note="把成品拆成人声/伴奏，音高测量要用纯净人声轨",
            python=python, script=str(script), source=str(src), output=str(out_dir),
        )
        started = time.perf_counter()
        device = _preferred_device()
        cancel = args.get("_cancel")
        cmd = [python, str(script), str(src), str(out_dir), "--device", device]
        hide = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if cancel is None:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=TIMEOUT_S,
                creationflags=hide,
            )
        else:
            # 带中断信号：用 Popen 轮询，用户按「中断」就 kill 分轨子进程（Demucs 可能跑几十分钟）。
            child = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", creationflags=hide,
            )
            stdout = stderr = ""
            returncode: int | None = None
            while True:
                try:
                    stdout, stderr = child.communicate(timeout=0.25)
                    returncode = child.returncode
                    break
                except subprocess.TimeoutExpired:
                    if cancel.is_set():
                        child.kill()
                        try:
                            child.communicate(timeout=5)
                        except Exception:  # noqa: BLE001 - 已经要中断了，收尸失败不添乱
                            pass
                        return {"_unavailable": True, "_cancelled": True, "_reason": "分轨已中断"}
                    if time.perf_counter() - started > TIMEOUT_S:
                        child.kill()
                        try:
                            child.communicate(timeout=5)
                        except Exception:  # noqa: BLE001
                            pass
                        return {"_unavailable": True, "_reason": f"分轨超时（超过 {TIMEOUT_S}s）"}
            proc = subprocess.CompletedProcess(cmd, returncode, stdout, stderr)
        elapsed = round(time.perf_counter() - started, 1)
        vocal = out_dir / "vocal_stem.wav"
        accomp = out_dir / "accompaniment_stem.wav"
        if proc.returncode != 0 or not vocal.is_file() or not accomp.is_file():
            return {
                "_unavailable": True,
                "_reason": (
                    "分轨失败（不退回在混音上测音高）："
                    f"exit {proc.returncode}; {(proc.stderr or proc.stdout)[-600:]}"
                ),
            }

        events.emit(
            "agent.tool.result", 0, provider="demucs",
            vocal=str(vocal), accompaniment=str(accomp), elapsed_s=elapsed,
        )
        return {
            "stems": {"vocal": str(vocal), "accompaniment": str(accomp)},
            # 音高探针直接用这两个键，不必再解析 stems 结构
            "vocal_path": str(vocal),
            "accompaniment_path": str(accomp),
        }


def load() -> StemSplitTool:
    return StemSplitTool()
