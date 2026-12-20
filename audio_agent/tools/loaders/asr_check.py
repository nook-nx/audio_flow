"""LyricASR：把成品唱词转写回来，与目标歌词逐字比对。

为什么这条能力是"必须补"而不是"锦上添花"：
`vocal_goal` 里 lyric_clarity 是 7 个目标维度之一（weight 0.9，target 0.7）。
它绑定的测量能力就是 LyricASR。在只有 mock 实现时，这一维永远进
`unmeasured_dimensions`，于是"吐字清不清楚"根本不在达标判定里——成品可以被
宣布完成，而用户听到的是含混的咬字。测量缺失会被读成"合格"。

实现走旧项目已验证的 faster-whisper small（离线 int8，96s 约 15s）：
不做本地重写，是因为"中文歌唱 ASR 的误差特征"本身就是被验证过的知识——
逐字差异只能当疑似点，真正可靠的是跨 take 的相对排序（同一份歌词下
ASR 相似度更高 = 咬字更清楚）。自己实现一份，就丢掉了那个标定。

测量对象：默认整轨，可用 `source="vocal_stem"` 显式改量人声轨。
为什么默认整轨：用户最终听到的是混音，"咬字可辨"必须按成品判断；而且
SeedTrial 的几版试唱没有分轨，若循环用分轨、试唱用整轨，两个分数根本不是
同一把尺子——曾因此把 0.514 的一版换成总分更低的 0.451。人声轨仍保留为
可选项，用于排查"是唱不清还是被伴奏盖住"。
报告里 `source` 字段始终写清楚这次量的是哪一条，不留含糊。
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ...errors import AgentError
from ...events import EventLog
from ...probes.host_probe import HostProfile, probe_host
from ...state import AgentState
from ._engine import engine_python_and_root

BRIDGE = Path(__file__).with_name("_asr_bridge.py")
SERVER_SCRIPT = Path(__file__).with_name("_asr_server.py")
# small 模型 96s 音频约 15s；首次加载权重另有几秒。给 10 分钟余量。
TIMEOUT_S = 600
# 从 agent 进程里起的子进程会继承同一个 Job 的提交额度；ASR small 模型
# 在 LM+DiT 驻留时就会 `mkl_malloc`。BREAKAWAY_FROM_JOB 让它拿到自己
# 的额度（实测同样内存下可加载，非 breakaway 必失败）。
# 同时加 CREATE_NO_WINDOW：这些是后台工具，不该在桌面上弹控制台。
_BREAKAWAY = (
    (0x01000000 | 0x08000000) if os.name == "nt" else 0
)

# 常驻 ASR 进程：模型只加载一次，避免渲染后内存紧张时反复 mkl_malloc。
_SERVER_LOCK = threading.Lock()
_SERVER: dict[str, Any] = {"proc": None, "python": None, "root": None}


def _stop_server() -> None:
    proc = _SERVER.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 - 退出清理不抛
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
    _SERVER.update({"proc": None, "python": None, "root": None})


atexit.register(_stop_server)

_HOST_CACHE: HostProfile | None = None


def _host() -> HostProfile:
    global _HOST_CACHE
    if _HOST_CACHE is None:
        _HOST_CACHE = probe_host()
    return _HOST_CACHE


def _ensure_server(python: str, root: str):
    """启动（或复用）常驻 ASR 进程；返回 Popen，失败返回 None。"""
    proc = _SERVER.get("proc")
    if proc is not None and proc.poll() is None:
        return proc
    _stop_server()
    try:
        proc = subprocess.Popen(
            [python, str(SERVER_SCRIPT), str(root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=_BREAKAWAY,
        )
    except OSError:
        return None
    # 模型加载没有内建超时；用计时器兜底，避免 readline 永久卡住。
    timer = threading.Timer(180.0, proc.kill)
    timer.daemon = True
    timer.start()
    try:
        line = proc.stdout.readline() if proc.stdout is not None else ""
    finally:
        timer.cancel()
    if line.strip() != "AUDIOFLOW_ASR_READY":
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        detail = ""
        try:
            detail = (proc.stderr.read() if proc.stderr is not None else "") or ""
        except Exception:  # noqa: BLE001
            pass
        _SERVER["last_error"] = (
            f"启动行={line!r}; stderr={detail[-600:]}"
        )
        return None
    _SERVER.update({"proc": proc, "python": python, "root": root})
    return proc


def _query_server(proc, request: dict[str, Any]) -> dict[str, Any]:
    if proc.stdin is None or proc.stdout is None:
        raise AgentError("常驻 ASR 进程管道不可用")
    proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    timer = threading.Timer(TIMEOUT_S, proc.kill)
    timer.daemon = True
    timer.start()
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise AgentError("常驻 ASR 进程已退出（转写中途）")
            if line.startswith("AUDIOFLOW_ASR_ERROR="):
                raise AgentError(
                    "常驻 ASR 转写失败：" + line.split("=", 1)[1].strip()[:300]
                )
            if line.startswith("AUDIOFLOW_ASR="):
                return json.loads(line.split("=", 1)[1])
    finally:
        timer.cancel()


class LyricAsrTool:
    """LyricASR：成品 → 转写文本 → 与目标歌词的相似度。"""

    def __init__(self, host: HostProfile | None = None) -> None:
        self.host = host or _host()

    def warmup(self) -> bool:
        """在渲染前把 ASR 模型加载好；之后转写不再申请大块内存。"""
        python, root = engine_python_and_root(self.host)
        with _SERVER_LOCK:
            return _ensure_server(python, root) is not None

    def execute(
        self, state: AgentState, args: dict[str, Any], events: EventLog
    ) -> dict[str, Any]:
        lyrics = str(args.get("lyrics") or state.artifacts.get("lyrics") or "")
        if not lyrics.strip():
            raise AgentError(
                "LyricASR 需要目标歌词作为比对基准，当前状态没有 lyrics。"
                "没有基准就没有'清不清楚'——不拿空字符串比出一个相似度。"
            )
        audio, source = self._pick_audio(state, args)
        python, root = engine_python_and_root(
            args.get("_host_profile") or self.host
        )

        request = {
            "audio": str(audio),
            "lyrics": lyrics,
            "engine_root": str(root),
            "language": str(args.get("language") or "zh"),
        }
        events.emit(
            "agent.tool.call", 0, provider="faster-whisper",
            note=f"转写成品并与目标歌词比对（测量对象：{source}）",
            audio=str(audio), source=source, python=python,
        )
        started = time.perf_counter()
        report: dict[str, Any] | None = None
        with _SERVER_LOCK:
            proc = _ensure_server(python, str(root))
            if proc is not None:
                try:
                    report = _query_server(proc, request)
                except AgentError as exc:
                    events.emit(
                        "agent.asr.server_fallback", 0,
                        reason=str(exc)[:300],
                        note="常驻 ASR 本次失败，退回一次性桥接",
                    )
                    _stop_server()
        if report is None:
            report = self._run_bridge(python, request)
        elapsed = round(time.perf_counter() - started, 1)

        similarity = float(report.get("similarity") or 0.0)
        events.emit(
            "agent.tool.result", 0, provider="faster-whisper",
            source=source, similarity=similarity,
            suspicious=report.get("suspicious_count"),
            transcript=str(report.get("transcript") or "")[:120],
            elapsed_s=elapsed,
        )
        return {
            "lyric_report": {
                **report,
                "source": source,
                "audio": str(audio),
                "elapsed_s": elapsed,
            },
            "lyric_clarity": similarity,
        }

    @staticmethod
    def _pick_audio(state: AgentState, args: dict[str, Any]) -> tuple[Path, str]:
        """选测量对象：默认整轨（用户听到的成品），显式要求才量人声轨。"""
        explicit = args.get("audio_path")
        if explicit and Path(str(explicit)).is_file():
            return Path(str(explicit)), "explicit"
        source = str(args.get("source") or "mix")
        if source == "vocal_stem":
            candidates = (
                ("vocal_stem", state.artifacts.get("vocal_path")),
                ("mix", state.artifacts.get("audio_path")),
            )
        else:
            candidates = (
                ("mix", state.artifacts.get("audio_path")),
                ("vocal_stem", state.artifacts.get("vocal_path")),
            )
        for label, value in candidates:
            if value and Path(str(value)).is_file():
                return Path(str(value)), label
        raise AgentError(
            "LyricASR 需要真实音频：状态里既没有 audio_path 也没有 vocal_path"
        )

    @staticmethod
    def _run_bridge(python: str, request: dict[str, Any]) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8", delete=False
        ) as handle:
            json.dump(request, handle, ensure_ascii=False)
            request_path = Path(handle.name)
        try:
            proc = None
            for attempt in range(3):
                proc = subprocess.run(
                    [python, str(BRIDGE), str(request_path)],
                    capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
                    creationflags=_BREAKAWAY,
                )
                if proc.returncode == 0:
                    break
                detail = (proc.stderr or proc.stdout or "").lower()
                # 刚渲染完时 LM+DiT 还占着提交额度，ASR 子进程会偶发
                # `mkl_malloc: failed`。退避后另起一个干净进程重试，
                # 比把整轮自主循环判死更符合"测量失败不是成品失败"。
                if "mkl_malloc" in detail and attempt < 2:
                    time.sleep(4 * (attempt + 1))
                    continue
                break
        finally:
            request_path.unlink(missing_ok=True)

        assert proc is not None
        if proc.returncode != 0:
            raise AgentError(
                "ASR 回读失败（不拿模拟相似度顶替）："
                f"exit {proc.returncode}; {(proc.stderr or proc.stdout or '')[-800:]}"
            )
        line = next(
            (ln for ln in (proc.stdout or "").splitlines()
             if ln.startswith("AUDIOFLOW_ASR=")),
            "",
        )
        if not line:
            raise AgentError(
                "ASR 桥接没有返回结果行——不假设转写成功。"
                f"stdout 尾部：{(proc.stdout or '')[-400:]}"
            )
        return json.loads(line.split("=", 1)[1])


def load() -> LyricAsrTool:
    return LyricAsrTool()
