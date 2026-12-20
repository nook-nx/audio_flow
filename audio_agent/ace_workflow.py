"""ACE-only song pipeline, with inspectable nodes.

The route is fixed; only the parameters of a node move:

    brief → codes (4B LM, XPU 独占) → render (XL SFT BF16 DiT, XPU 独占) → review → master

16.5GiB 的卡装不下 4B LM（7.9G）和 XL SFT（9.3G）同时驻留，所以 codes 与
render 是两个顺序阶段，各自独占 XPU；渲染只吃上一阶段产出的 audio codes。
steps / guidance / shift / cover 是模型契约（model_profiles.json），不是创作
旋钮，聊天层与 LLM 都改不了。

ACE-Step is text2music: there is no per-character F0 channel. This pipeline
therefore does not pretend to have a score-based pitch verdict. Review uses
ASR / delivery / stems / spectral evidence only.
"""
from __future__ import annotations

import hashlib
import json
import queue as _queue
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

from core.domain import JobCancelled
from .artifact_versions import VersionStore, VersionStoreError
from .domain.stem_check import check_audio, check_stems
from .errors import AgentError
from .events import EventLog
from .paths import data_dir
from .project_state import DEFAULT_NODES, _profile_render
from .song_text import _normalize_lines
from .state import AgentState
from .tagging import tag_audio
from .tools.loaders.asr_check import LyricAsrTool

# 拉起引擎（引擎自己的 python）时不要在桌面上弹一个控制台窗口：
# CREATE_NO_WINDOW 管“不建控制台”，CREATE_BREAKAWAY_FROM_JOB 让子进程不被宿主 Job 一起回收。
# 两个标志在非 Windows 上不存在，取不到就是 0。
_HIDDEN_FLAGS = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0)
    | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
)
from .tools.loaders.delivery_check import DeliveryCheckTool
from .tools.loaders.mastering import MasterEqTool
from .tools.loaders.stems import StemSplitTool

NODES = ("brief", "codes", "render", "review", "master")
NODE_LABELS = {
    "brief": "词 / 风格 / 速度 / 时长",
    "codes": "4B LM · 出 audio codes",
    "render": "XL SFT BF16 · 吃 codes 出整曲",
    "review": "ASR / 分轨 / 交付 / 频谱",
    "master": "母带 EQ + 分轨",
}
ROUTE = "lm-4b→xl-sft-bf16→master"
WORKFLOW_VERSION = "ace-nodes-v3"
DEFAULT_STYLE = (
    "Mandarin, solo vocal, intimate indie pop, 96 bpm, "
    "soft piano and warm guitar in verses, fast double-time drums and bright synths in chorus, "
    "emotional bridge, regretful outro"
)
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "brief": {"style": DEFAULT_STYLE, "bpm": 96, "duration": None, "target_voice": ""},
    "codes": {"temperature": 0.85, "lm_model": "acestep-5Hz-lm-4B"},
    "render": {"profile": "sft-4b-bf16", "steps": 50, "seed": 20261128, "guidance": 6.0, "shift": 3.0},
    # stems 是"要了才做"：默认链路只跑 LM → DiT → 整曲母带，分轨/小样/逐句
    # 这类额外产物不进默认流程（分轨在这台机器上 0.17x 实时，一首要二十分钟）。
    "review": {"asr_min": 0.55, "spectral_mud_max": 0.40, "spectral_air_min": 0.02, "stems": False},
    "master": {"target_lufs": -14.0, "stems": False},
}
PARAM_ALIASES = {
    "duration_s": "duration",
    "target_seconds": "duration",
    "caption": "style",
    "code_temperature": "temperature",
    "dit_steps": "steps",
    "cfg": "guidance",
}

# target_voice 以前只是 brief 里的一个标签，ACE 从来没收到过；人声性别全靠
# 模型自己猜，交付文案却把标签当事实说。这里把它翻成 caption 里的演唱提示，
# 至少让模型真的收到“男声/女声”。
VOICE_CAPTIONS = {
    "女声": "女声主唱（female vocal）",
    "男声": "男声主唱（male vocal）",
    "气声": "气声唱法（breathy vocal）",
    "低语": "低语唱法（whispered vocal）",
}


def _caption_with_voice(style: str, voice: str) -> str:
    tag = VOICE_CAPTIONS.get(str(voice or "").strip())
    text = str(style or "").strip()
    if not tag:
        return text
    low = text.lower()
    if "女声" in text or "男声" in text or "vocal" in low:
        return text
    return f"{text}，{tag}" if text else tag


def _sha(*parts: Any) -> str:
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


def _read_json(path: Path) -> dict[str, Any]:
    # 调用处常常直接拿 manifest 里记的字符串路径进来，这里统一收成 Path。
    path = Path(path) if path else Path("")
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _clean_number(value: Any, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(number):
        return float(default)
    return float(min(high, max(low, number)))


def estimate_duration(lyrics: str, bpm: int) -> float:
    """A starting point, not a rule. 1.27 chars/sec at 96 BPM is what the ACE
    full-song test actually produced; the caller can override it at `brief`."""
    singable, _ = _normalize_lines(lyrics)
    chars = len(re.sub(r"\s+", "", singable))
    if chars <= 0:
        return 0.0
    return round(chars * 1.27 * 60.0 / max(1, int(bpm)), 1)


def _as_wav(src: str | Path, dst: Path) -> Path:
    src = Path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".wav":
        shutil.copy2(src, dst)
        return dst
    data, rate = sf.read(str(src), always_2d=True)
    sf.write(str(dst), data, rate, subtype="PCM_24")
    return dst


@dataclass
class WorkflowResult:
    stage: str
    audio: str | None
    artifacts: dict[str, Any]
    report: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "audio": self.audio,
            "artifacts": self.artifacts,
            "report": self.report,
        }


class AceEngine:
    """Thin process boundary around the ACE render script.

    The route is two XPU-exclusive stages: `lm_codes.py` runs the 4B LM to
    produce audio codes, then `render_standalone.py` runs the XL SFT DiT on
    those codes. The two models never co-reside on a 16.5GiB card.
    """

    def __init__(self, engine_root: str | Path | None = None) -> None:
        self.root = Path(engine_root) if engine_root else _project_root() / "engine"
        self.python = self.root / "venv_xpu" / "Scripts" / "python.exe"
        self.render_script = self.root / "scripts" / "render_standalone.py"
        self.codes_script = self.root / "scripts" / "lm_codes.py"
        self.start_script = self.root / "start_engine.py"
        self.checkpoints = self.root / "checkpoints"
        self.last_log = ""

    def _run(self, cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
        if not Path(cmd[0]).is_file():
            raise AgentError(f"ACE 解释器不存在：{cmd[0]}")
        started = time.perf_counter()
        proc = subprocess.run(
            cmd, cwd=str(self.root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            creationflags=_HIDDEN_FLAGS,
        )
        self.last_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return proc

    def _run_stream(self, cmd: list[str], timeout: int, on_progress: Any | None = None,
                    cancel: Any | None = None) -> subprocess.CompletedProcess:
        """跑子进程并逐行读输出：把引擎脚本的 AUDIOFLOW_PROGRESS= 行实时转给上层。

        render / codes 脚本会定期打印 `AUDIOFLOW_PROGRESS={"progress":..., "stage":"..."}`
        （render 的 progress 来自 ACE `/query_result` 的 job.progress，是引擎自己报的）；
        其余输出照旧收进 last_log 用于报错。

        cancel 是 threading.Event：置位后立刻 kill 子进程并抛 JobCancelled——
        读管道放到旁路线程、主循环每 0.1s 查一次信号，模型加载几分钟不出声时也能中断。
        """
        if not Path(cmd[0]).is_file():
            raise AgentError(f"ACE 解释器不存在：{cmd[0]}")
        proc = subprocess.Popen(
            cmd, cwd=str(self.root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=_HIDDEN_FLAGS,
        )
        assert proc.stdout is not None
        started = time.perf_counter()
        lines: list[str] = []
        chunks: "_queue.Queue[str | None]" = _queue.Queue()

        def _reader() -> None:
            try:
                for raw_line in proc.stdout:  # type: ignore[union-attr]
                    chunks.put(raw_line)
            except (OSError, ValueError):
                pass
            finally:
                chunks.put(None)

        reader = threading.Thread(target=_reader, name="af-engine-reader", daemon=True)
        reader.start()
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    proc.kill()
                    raise JobCancelled("用户中断")
                try:
                    line = chunks.get(timeout=0.1)
                except _queue.Empty:
                    if time.perf_counter() - started > timeout:
                        proc.kill()
                        raise AgentError(f"ACE 阶段超时（超过 {timeout}s 还没跑完）") from None
                    continue
                if line is None:
                    # 管道 EOF：等进程真正退出（别把刚关掉 stdout、还在收尾的进程当卡死杀掉）
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                lines.append(line)
                if on_progress is not None and line.startswith("AUDIOFLOW_PROGRESS="):
                    try:
                        info = json.loads(line.split("=", 1)[1])
                        raw_progress = info.get("progress")
                        on_progress(
                            None if raw_progress is None else float(raw_progress),
                            str(info.get("stage") or ""),
                        )
                    except Exception:  # noqa: BLE001 - 进度行坏了不能影响渲染
                        pass
                if time.perf_counter() - started > timeout:
                    proc.kill()
                    raise AgentError(f"ACE 阶段超时（超过 {timeout}s 还没跑完）")
        finally:
            if proc.poll() is None:
                proc.kill()
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
            reader.join(timeout=1)
        out = "".join(lines)
        self.last_log = out
        return subprocess.CompletedProcess(cmd, int(proc.returncode or 0), out, "")

    def codes(
        self, *, style: str, lyrics: str, duration: float, bpm: int,
        temperature: float, seed: int, output_path: Path,
        on_progress: Any | None = None, cancel: Any | None = None,
    ) -> dict[str, Any]:
        """LM 阶段：XPU 上出 audio codes，落盘后返回 payload。"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        request = {
            "caption": style,
            "lyrics": lyrics,
            "duration": float(duration),
            "bpm": int(bpm),
            "keyscale": "C major",
            "timesignature": "4",
            "language": "zh",
            "temperature": float(temperature),
            "seed": int(seed),
            "output": str(output_path),
        }
        request_path = output_path.with_suffix(".request.json")
        _write_json(request_path, request)
        proc = self._run_stream(
            [str(self.python), str(self.codes_script), str(request_path)], 3600, on_progress,
            cancel=cancel,
        )
        payload = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("AUDIOFLOW_CODES="):
                try:
                    payload = json.loads(line.split("=", 1)[1])
                except json.JSONDecodeError:
                    payload = None
        if proc.returncode != 0 or not payload or not payload.get("audio_codes"):
            raise AgentError(
                "ACE codes 生成失败：" + ((proc.stderr or proc.stdout or "")[-2400:])
            )
        return payload

    def render(
        self, *, style: str, lyrics: str, duration: float, bpm: int,
        seed: int, codes: str, output_dir: Path, render: dict[str, Any],
        on_progress: Any | None = None, cancel: Any | None = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        request = {
            "engine_root": str(self.root),
            "plan": {
                "lyrics": lyrics,
                "caption": style,
                "bpm": int(bpm),
                "keyscale": "C major",
                "timesignature": "4",
                "language": "zh",
                "instrumental": False,
                "duration": float(duration),
            },
            "notes": [],
            "output_dir": str(output_dir),
            "seed": int(seed),
            # 来自风格预设（或契约兜底）；不经过聊天层。
            "render": dict(render),
            "audio_code_string": codes,
        }
        request_path = output_dir / "request.json"
        _write_json(request_path, request)
        proc = self._run_stream(
            [str(self.python), str(self.render_script), str(request_path)], 3600, on_progress,
            cancel=cancel,
        )
        payload = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("AUDIOFLOW_RENDER="):
                try:
                    payload = json.loads(line.split("=", 1)[1])
                except json.JSONDecodeError:
                    payload = None
        if proc.returncode != 0 or not payload or not payload.get("audio"):
            raise AgentError(
                "ACE DiT 渲染失败：" + ((proc.stderr or proc.stdout or "")[-2400:])
            )
        src = Path(str(payload["audio"]))
        if not src.is_file() or src.stat().st_size == 0:
            raise AgentError(f"ACE 渲染没有产出音频：{src}")
        payload["_request"] = str(request_path)
        payload["_source"] = str(src)
        return payload

    def stop(self) -> None:
        """Best effort: a leaked 17GB DiT server is worse than a failed stop."""
        try:
            subprocess.run(
                [str(self.python), "-c",
                 "from start_engine import stop_server; stop_server()"],
                cwd=str(self.root), capture_output=True, text=True, timeout=90,
                creationflags=_HIDDEN_FLAGS,
            )
        except (OSError, subprocess.SubprocessError):
            pass


class AceWorkflow:
    """Fixed ACE route with content-addressed nodes and per-node reruns."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        engine: Any | None = None,
        asr: LyricAsrTool | None = None,
        stems: StemSplitTool | None = None,
        delivery: DeliveryCheckTool | None = None,
        master_eq: MasterEqTool | None = None,
        version_store: VersionStore | None = None,
    ) -> None:
        self.root = Path(root) if root else data_dir() / "songs"
        self._engine = engine or AceEngine()
        self._asr = asr or LyricAsrTool()
        self._stems = stems or StemSplitTool()
        self._delivery = delivery or DeliveryCheckTool()
        self._master_eq = master_eq or MasterEqTool()
        self._version_store = version_store
        # 节点落盘时通知上层，用于把"跑到哪一步"实时给到界面。
        self.on_node: Any | None = None
        # 节点内部进度：on_progress(node, progress 0~1|None, detail 文案)。
        self.on_progress: Any | None = None
        # 单通道执行器调用前设置、调用后清空；只影响这一次任务。
        self._song_override = ""
        # 正在跑这单的中断信号（threading.Event，来自 JobQueue.cancel）；没在跑为 None。
        self.cancel_event: Any | None = None

    # ── paths / manifest ───────────────────────────────────────
    def shutdown(self) -> None:
        """任务收尾时把常驻引擎放掉。

        引擎服务不会自己退：DiT/LM 一旦加载就一直占着 XPU（实测 12G+）。
        只在 render 的 finally 里停过，所以 codes 跑完就失败、或者被外部
        打断再手工恢复的那些情况，显存会一直挂在那儿。空闲就该还回去。
        """
        try:
            self._engine.stop()
        except Exception:  # noqa: BLE001 - 释放失败不能影响任务收尾
            pass

    def song_dir(self, intent: str, lyrics: str) -> Path:
        # v2 内核自己分配 song_id：调用前挂上 override，引擎就写进那首歌的目录，
        # 不再按歌词哈希另起一个文件夹（这是“一句话多出一个工程”的根）。
        if self._song_override:
            return self.root / self._song_override
        singable, _ = _normalize_lines(lyrics)
        return self.root / _sha(f"{intent}|{singable}")

    def _nodes_path(self, song_dir: Path) -> Path:
        return song_dir / "nodes.json"

    def _nodes(self, song_dir: Path) -> dict[str, Any]:
        raw = _read_json(self._nodes_path(song_dir))
        if not raw:
            raw = {
                "schema": "audioflow.ace.nodes.v1",
                "engine": "ace-step-1.5",
                "route": ROUTE,
                "version": WORKFLOW_VERSION,
                "nodes": {},
                "takes": [],
            }
        raw.setdefault("nodes", {})
        raw.setdefault("takes", [])
        return raw

    def _save(self, song_dir: Path, manifest: dict[str, Any]) -> None:
        _write_json(self._nodes_path(song_dir), manifest)

    def _params(self, manifest: dict[str, Any], node: str) -> dict[str, Any]:
        saved = ((manifest.get("nodes") or {}).get(node) or {}).get("params") or {}
        return {**DEFAULT_PARAMS[node], **saved}

    def _check_cancel(self) -> None:
        """节点之间/进入节点前的检查点：用户按了「中断」就不开始下一步。"""
        event = self.cancel_event
        if event is not None and event.is_set():
            raise JobCancelled("用户中断")

    def _notify(self, node: str) -> None:
        """节点一开工就推进度条，不能等跑完才从上一阶段跳过来。"""
        callback = self.on_node
        if callable(callback):
            try:
                callback(node)
            except Exception:  # noqa: BLE001 - 进度通知不能影响生成
                pass

    def _set_node(
        self, manifest: dict[str, Any], node: str, *,
        params: dict[str, Any], input_hash: str, output: str | None,
        status: str, extra: dict[str, Any] | None = None,
    ) -> None:
        callback = self.on_node
        if callable(callback):
            try:
                callback(node)
            except Exception:  # noqa: BLE001 - 进度通知不能影响生成
                pass
        manifest["nodes"][node] = {
            "name": node,
            "label": NODE_LABELS[node],
            "status": status,
            "params": params,
            "input_hash": input_hash,
            "output": output,
            "updated_at": time.time(),
            **(extra or {}),
        }

    def _stale_after(self, manifest: dict[str, Any], node: str) -> None:
        order = list(NODES)
        start = order.index(node) + 1
        for name in order[start:]:
            item = manifest["nodes"].get(name)
            if isinstance(item, dict) and item.get("status") not in {"pending", "stale"}:
                item["status"] = "stale"

    # ── brief ──────────────────────────────────────────────────
    def _run_brief(
        self, *, song_dir: Path, manifest: dict[str, Any], intent: str,
        lyrics: str, params: dict[str, Any],
    ) -> dict[str, Any]:
        self._check_cancel()
        raw = str(lyrics or "").strip()
        singable, sections = _normalize_lines(raw)
        if not singable.strip():
            raise AgentError("歌词为空：没有可唱的词。")
        bpm = int(_clean_number(params.get("bpm"), 96, 30, 220))
        duration = params.get("duration")
        if duration is None or float(duration or 0) <= 0:
            duration = estimate_duration(singable, bpm)
        duration = round(_clean_number(duration, 0, 20, 600), 1)
        style = str(params.get("style") or DEFAULT_STYLE).strip() or DEFAULT_STYLE
        # keep the caption honest about the one bpm the engine receives
        style = re.sub(r"\b\d+\s*bpm\b", f"{bpm} bpm", style)
        voice = str(params.get("target_voice") or "")
        brief = {
            "intent": intent,
            "title": str(params.get("title") or intent or "").strip(),
            "lyrics": raw,
            "singable": singable,
            "sections": sections,
            "style": style,
            # 真正喂给 ACE 的 caption：把 target_voice 变成演唱提示，而不是只记在 brief 里。
            "caption": _caption_with_voice(style, voice),
            "bpm": bpm,
            "duration": duration,
            "target_voice": voice,
            "engine": "ace-step-1.5",
            "workflow_version": WORKFLOW_VERSION,
        }
        brief_hash = _sha("brief", intent, raw, style, bpm, duration, brief["target_voice"])
        _write_json(song_dir / "brief.json", brief)
        self._set_node(
            manifest, "brief", params={**params, "bpm": bpm, "duration": duration, "style": style},
            input_hash=brief_hash, output=str(song_dir / "brief.json"),
            status="approved", extra={"chars": len(re.sub(r"\s+", "", singable))},
        )
        manifest.update({
            "song_id": song_dir.name, "intent": intent,
            "lyrics_hash": _sha(raw), "bpm": bpm, "duration": duration,
        })
        self._save(song_dir, manifest)
        return brief

    # ── codes ──────────────────────────────────────────────────
    def _run_codes(
        self, *, song_dir: Path, manifest: dict[str, Any], brief: dict[str, Any],
        params: dict[str, Any], force: bool = False,
    ) -> dict[str, Any]:
        """LM 阶段：4B LM 独占 XPU，把歌词出成 audio codes 并落盘。

        渲染阶段不再让 LM 现场抽 codes：同一份"固定参数"必须对应同一份 codes，
        否则每次重跑都会变成另一首歌。
        """
        self._check_cancel()
        code_params = {**DEFAULT_PARAMS["codes"], **params}
        code_params["temperature"] = round(
            _clean_number(code_params.get("temperature"), 0.85, 0.0, 2.0), 3
        )
        # seed 必须在算哈希前定下来：否则同一份输入两次算出的 codes 哈希不同，
        # 下游 render 会被无谓地重跑。
        code_params["seed"] = int(_clean_number(
            code_params.get("seed"), DEFAULT_NODES["render"]["seed"], 0, 2**31 - 1,
        ))
        brief_hash = manifest["nodes"]["brief"]["input_hash"]
        input_hash = _sha("codes", brief_hash, code_params)
        codes_dir = song_dir / "codes"
        codes_path = codes_dir / f"{input_hash}.json"
        old = manifest["nodes"].get("codes") or {}
        if (
            not force and codes_path.is_file()
            and old.get("input_hash") == input_hash
            and old.get("status") in {"approved", "cached"}
        ):
            payload = _read_json(codes_path)
            payload["_cache_hit"] = True
            self._set_node(
                manifest, "codes", params=code_params, input_hash=input_hash,
                output=str(codes_path), status="cached",
            )
            self._save(song_dir, manifest)
            return payload

        def _progress(progress: Any, text: str) -> None:
            callback = self.on_progress
            if callable(callback):
                try:
                    callback("codes", progress, text)
                except Exception:  # noqa: BLE001 - 进度通知不能影响生成
                    pass

        self._notify("codes")
        try:
            payload = self._engine.codes(
                style=str(brief.get("caption") or brief.get("style") or DEFAULT_STYLE),
                lyrics=str(brief.get("lyrics") or ""),
                duration=float(brief.get("duration") or 0),
                bpm=int(brief.get("bpm") or 96),
                temperature=float(code_params["temperature"]),
                seed=int(code_params["seed"]),
                output_path=codes_path,
                on_progress=_progress,
                cancel=self.cancel_event,
            )
        finally:
            self._engine.stop()

        _write_json(codes_path, payload)
        self._set_node(
            manifest, "codes", params=code_params,
            input_hash=input_hash, output=str(codes_path), status="approved",
            extra={
                "lm_model": payload.get("lm_model"),
                "codes_count": payload.get("codes_count"),
                "codes_len": payload.get("codes_len"),
            },
        )
        self._save(song_dir, manifest)
        return payload

    # ── render ─────────────────────────────────────────────────
    def _adopt_orphan_render(
        self, *, song_dir: Path, manifest: dict[str, Any], brief: dict[str, Any],
    ) -> dict[str, Any] | None:
        """引擎把整曲写完、进程却在拷回/打标签/登记之前断了，盘上只剩
        `render/<hash>.engine/*.wav`，节点表是空的。

        以前这种局面不会自愈：渲染其实已经完成，但节点没登记，status 一直报
        render pending、audio 为空，前端等到死也拿不到这一版。这里按文件时长
        校验后把产物收回成正式 wav 并补登记——只要时长对得上（±8%），就不重跑。
        """
        render_dir = song_dir / "render"
        if not render_dir.is_dir():
            return None
        if (manifest["nodes"].get("render") or {}).get("input_hash"):
            return None
        target = float(brief.get("duration") or 0)
        for src in sorted(render_dir.glob("*.engine/*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                seconds = float(sf.info(str(src)).duration)
            except Exception:  # noqa: BLE001 - 读不了就当不是成品
                continue
            # 断在半截的文件也躺在同一个目录里，只收时长对得上的
            if target > 5 and abs(seconds - target) / target > 0.08:
                continue
            input_hash = src.parent.name.split(".")[0]
            wav_path = render_dir / f"{input_hash}.wav"
            if not wav_path.is_file():
                try:
                    shutil.copy2(src, wav_path)
                except OSError:
                    continue
            report = {
                "audio": str(wav_path),
                "duration": round(seconds, 2),
                "recovered": True,
                "source": str(src),
            }
            _write_json(render_dir / f"{input_hash}.json", report)
            self._set_node(
                manifest, "render", params=self._params(manifest, "render"),
                input_hash=input_hash, output=str(wav_path),
                status="approved", extra={"recovered": True},
            )
            self._save(song_dir, manifest)
            return report
        return None

    def _run_render(
        self, *, song_dir: Path, manifest: dict[str, Any], brief: dict[str, Any],
        codes_payload: dict[str, Any], params: dict[str, Any], force: bool = False,
    ) -> dict[str, Any]:
        self._check_cancel()
        render_params = {**DEFAULT_PARAMS["render"], **params}
        # 预设按风格固化的值优先；没给的键才用 profile 契约补。
        # 聊天层/LLM 写不进这些键（project_state.LOCKED_RENDER_KEYS 拦截）。
        profile = str(render_params.get("profile") or DEFAULT_NODES["render"]["profile"])
        contract = _profile_render(profile)
        render_params["profile"] = profile
        for key in ("steps", "guidance", "shift", "use_adg", "cover_strength", "cover_noise_strength"):
            if render_params.get(key) is None and key in contract:
                render_params[key] = contract[key]
        # 收口区间照 ACE-Step 1.5 官方文档（INFERENCE.md / API.md）：
        # steps base 1–200（推荐 32–64）、guidance 1.0–15.0、shift 1.0–5.0、
        # audio_cover_strength 0.0–1.0。越界值不静默放行。
        render_params["steps"] = int(_clean_number(render_params.get("steps"), contract.get("steps", 50), 1, 200))
        render_params["guidance"] = round(float(_clean_number(render_params.get("guidance"), contract.get("guidance", 6.0), 1.0, 15.0)), 1)
        render_params["shift"] = round(float(_clean_number(render_params.get("shift"), contract.get("shift", 3.0), 1.0, 5.0)), 2)
        render_params["cover_strength"] = round(float(_clean_number(render_params.get("cover_strength"), contract.get("cover_strength", 0.7), 0.0, 1.0)), 2)
        render_params["cover_noise_strength"] = round(float(_clean_number(render_params.get("cover_noise_strength"), contract.get("cover_noise_strength", 0.0), 0.0, 1.0)), 2)
        render_params["seed"] = int(_clean_number(render_params.get("seed"), 20261128, 0, 2**31 - 1))
        codes_hash = manifest["nodes"]["codes"]["input_hash"]
        input_hash = _sha("render", codes_hash, render_params)
        render_dir = song_dir / "render"
        wav_path = render_dir / f"{input_hash}.wav"
        report_path = render_dir / f"{input_hash}.json"
        old = manifest["nodes"].get("render") or {}
        if (
            not force and wav_path.is_file() and report_path.is_file()
            and old.get("input_hash") == input_hash
            and old.get("status") in {"approved", "cached"}
        ):
            report = _read_json(report_path)
            report["_cache_hit"] = True
            self._set_node(
                manifest, "render", params=render_params, input_hash=input_hash,
                output=str(wav_path), status="cached",
            )
            self._save(song_dir, manifest)
            return report

        def _progress(progress: Any, text: str) -> None:
            callback = self.on_progress
            if callable(callback):
                try:
                    callback("render", progress, text)
                except Exception:  # noqa: BLE001 - 进度通知不能影响生成
                    pass

        # codes 由上一阶段产出；渲染阶段只把 codes 喂给 DiT。
        self._notify("render")
        codes_text = str(codes_payload.get("audio_codes") or "")
        if not codes_text.startswith("<|audio_code_"):
            raise AgentError("codes 节点没有 audio_codes；先跑 codes 再渲染。")
        out_dir = render_dir / f"{input_hash}.engine"
        try:
            payload = self._engine.render(
                style=str(brief.get("caption") or brief.get("style") or DEFAULT_STYLE), lyrics=brief["lyrics"],
                duration=float(brief["duration"]), bpm=int(brief["bpm"]),
                seed=int(render_params["seed"]), codes=codes_text, output_dir=out_dir,
                render={
                    "steps": render_params["steps"],
                    "guidance": render_params["guidance"],
                    "shift": render_params["shift"],
                    "cover_strength": render_params["cover_strength"],
                    "cover_noise_strength": render_params["cover_noise_strength"],
                    "use_adg": bool(render_params.get("use_adg", False)),
                },
                on_progress=_progress,
                cancel=self.cancel_event,
            )
        finally:
            self._engine.stop()

        _as_wav(payload["audio"], wav_path)
        # 渲染产物也要自带词：评审阶段就可能被人拷走试听。
        render_tags = tag_audio(
            wav_path,
            title=str(brief.get("title") or brief.get("intent") or ""),
            lyrics=str(brief.get("lyrics") or ""),
            artist="AudioFlow",
            album=str(brief.get("intent") or ""),
            comment="ACE-Step 1.5 · XL SFT BF16 · render",
        )
        report = {
            "provider": "ace-step-1.5",
            "route": ROUTE,
            "tags": render_tags,
            "audio": str(wav_path),
            "source": payload.get("_source"),
            "request": payload.get("_request"),
            "duration_requested_s": brief["duration"],
            "duration_s": payload.get("duration_s") or check_audio(wav_path, expected_seconds=None).get("seconds"),
            "seed": render_params["seed"],
            "steps": render_params["steps"],
            "guidance": float(render_params["guidance"]),
            "shift": float(render_params.get("shift") or 1.0),
            "model": payload.get("model") or "acestep-v15-xl-sft-bf16",
            "audio_check": check_audio(wav_path, expected_seconds=float(brief["duration"])),
            "input_hash": input_hash,
            "cache_hit": False,
        }
        _write_json(report_path, report)
        self._set_node(
            manifest, "render", params=render_params, input_hash=input_hash,
            output=str(wav_path), status="approved",
            extra={"report": str(report_path), "audio_check": report["audio_check"]},
        )
        # keep the take list as a real A/B/C source, not a fake label
        takes = [
            row for row in manifest.get("takes", [])
            if row.get("render_hash") != input_hash
        ]
        takes.append({
            "render_hash": input_hash, "audio": str(wav_path),
            "seed": render_params["seed"], "created_at": time.time(),
        })
        manifest["takes"] = takes
        self._save(song_dir, manifest)
        return report

    # ── review ─────────────────────────────────────────────────
    def _run_review(
        self, *, song_dir: Path, manifest: dict[str, Any], brief: dict[str, Any],
        render_report: dict[str, Any], params: dict[str, Any], force: bool = False,
    ) -> dict[str, Any]:
        review_params = {**DEFAULT_PARAMS["review"], **params}
        render_hash = manifest["nodes"]["render"]["input_hash"]
        input_hash = _sha("review", render_hash, review_params)
        review_dir = song_dir / "review"
        review_path = review_dir / f"{input_hash}.json"
        metrics_path = review_dir / f"{input_hash}.metrics.json"
        old = manifest["nodes"].get("review") or {}
        if (
            not force and review_path.is_file() and metrics_path.is_file()
            and old.get("input_hash") == input_hash
            and old.get("status") in {"approved", "cached", "blocked"}
        ):
            review = _read_json(review_path)
            review["_cache_hit"] = True
            self._set_node(
                manifest, "review", params=review_params, input_hash=input_hash,
                output=str(review_path), status="cached",
            )
            self._save(song_dir, manifest)
            return review

        self._check_cancel()
        self._notify("review")
        audio = Path(str(render_report["audio"]))
        if not audio.is_file():
            raise AgentError("review 需要真实音频；先跑 render。")
        metrics = self._measure(
            audio=audio, lyrics=brief["lyrics"], bpm=int(brief["bpm"]),
            duration=float(brief["duration"]), params=review_params,
        )
        self._check_cancel()
        review = build_ace_review(metrics, thresholds=review_params)
        review.update({
            "candidate": str(audio),
            "render_hash": render_hash,
            "lyrics": brief["lyrics"],
            "style": brief["style"],
            "bpm": int(brief["bpm"]),
            "seed": int(self._params(manifest, "render")["seed"]),
        })
        _write_json(review_path, review)
        _write_json(metrics_path, metrics)
        self._set_node(
            manifest, "review", params=review_params, input_hash=input_hash,
            output=str(review_path),
            # verdict=incomplete 且 blocking 为空，意思是“有警告、但没有非改不可的问题”
            # （ASR 桥接缺失、低频偏多都只是 warning）。这种情况不放行，母带永远 stale，
            # 人就会在一首已经出声的歌上等一辈子。真有 blocking 才拦。
            status="approved" if (
                review.get("verdict") in {"pass", "incomplete"}
                and not review.get("blocking")
            ) else "blocked",
            extra={"verdict": review.get("verdict"), "next_action": review.get("next_action")},
        )
        self._save(song_dir, manifest)
        return review

    def _measure(
        self, *, audio: Path, lyrics: str, bpm: int, duration: float,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        state = AgentState(
            intent="",
            artifacts={"lyrics": lyrics, "audio_path": str(audio)},
        )
        # stems —— 只有明确要分轨时才做：demucs 在这台机器上 0.17x 实时，
        # 一次要几分钟到二十分钟，不能挂在默认的 review 里。
        stems_metrics: dict[str, Any]
        if not bool(params.get("stems")):
            stems_metrics = {"available": False, "skipped": True, "reason": "未要求分轨"}
            vocal_path = None
        else:
            stem_dir = audio.parent / f"{audio.stem}_stems"
            try:
                stem_out = self._stems.execute(state, {"output_dir": str(stem_dir), "_cancel": self.cancel_event}, EventLog())
            except (AgentError, OSError) as exc:
                stem_out = {"_unavailable": True, "_reason": str(exc)[:400]}
            if stem_out.get("_cancelled"):
                raise JobCancelled("用户中断")
            if stem_out.get("_unavailable"):
                stems_metrics = {"available": False, "error": str(stem_out.get("_reason") or "分轨不可用")}
                vocal_path = None
            else:
                vocal_path = str(stem_out.get("vocal_path") or "")
                stems_metrics = {
                    "available": True,
                    **check_stems(audio, vocal_path, str(stem_out.get("accompaniment_path") or "")),
                }
        # ASR
        try:
            asr_out = self._asr.execute(state, {"audio_path": str(audio), "lyrics": lyrics}, EventLog())
            asr_metrics = {
                "available": True,
                "similarity": float(asr_out.get("lyric_clarity") or 0.0),
                "report": asr_out.get("lyric_report") or {},
            }
        except (AgentError, OSError, ValueError) as exc:
            asr_metrics = {"available": False, "error": str(exc)[:400]}
        # delivery
        try:
            delivery_out = self._delivery.execute(state, {"audio_path": str(audio)}, EventLog())
            raw = delivery_out.get("delivery_report") or {}
            if delivery_out.get("_unavailable") or not raw:
                delivery_metrics = {
                    "available": False,
                    "error": str(delivery_out.get("_reason") or "交付指标不可测"),
                }
            else:
                delivery_metrics = {"available": True, **raw, "measurable": bool(raw.get("measurable"))}
        except (AgentError, OSError, ValueError) as exc:
            delivery_metrics = {"available": False, "error": str(exc)[:400]}
        # spectral
        try:
            from .probes.spectral_probe import analyze_spectrum
            spectral_metrics = {"available": True, **analyze_spectrum(str(vocal_path or audio))}
        except (AgentError, OSError, ValueError) as exc:
            spectral_metrics = {"available": False, "error": str(exc)[:400]}
        return {
            "selfcheck": {
                "status": "not_applicable",
                "reason": "ACE-Step 是 text2music，没有谱面/逐字音高通道",
            },
            "audio": check_audio(audio, expected_seconds=duration),
            "asr": asr_metrics,
            "pitch": {
                "available": False,
                "not_applicable": True,
                "reason": "ACE 没有逐字 F0 通道；不拿谱面音高判它跑调",
            },
            "delivery": delivery_metrics,
            "stems": stems_metrics,
            "spectral": spectral_metrics,
            "target_voice": {"requested": "", "required": False, "available": False},
        }

    # ── master ─────────────────────────────────────────────────
    def _run_master(
        self, *, song_dir: Path, manifest: dict[str, Any], brief: dict[str, Any],
        render_report: dict[str, Any], params: dict[str, Any], force: bool = False,
    ) -> dict[str, Any]:
        master_params = {**DEFAULT_PARAMS["master"], **params}
        master_params["target_lufs"] = round(
            _clean_number(master_params.get("target_lufs"), -14.0, -24.0, -8.0), 2
        )
        render_hash = manifest["nodes"]["render"]["input_hash"]
        input_hash = _sha("master", render_hash, master_params)
        master_dir = song_dir / "master" / input_hash
        mix = master_dir / "mix.wav"
        report_path = master_dir / "master.json"
        old = manifest["nodes"].get("master") or {}
        if (
            not force and mix.is_file() and report_path.is_file()
            and old.get("input_hash") == input_hash
            and old.get("status") in {"approved", "cached"}
        ):
            report = _read_json(report_path)
            report["_cache_hit"] = True
            self._set_node(
                manifest, "master", params=master_params, input_hash=input_hash,
                output=str(mix), status="cached",
            )
            self._save(song_dir, manifest)
            return report

        self._check_cancel()
        self._notify("master")
        source = Path(str(render_report["audio"]))
        if not source.is_file():
            raise AgentError("master 需要真实 render 音频。")
        master_eq = self._master_eq.execute(
            AgentState(intent="", artifacts={"audio_path": str(source)}),
            {"target_lufs": float(master_params["target_lufs"])}, EventLog(),
        )
        self._check_cancel()
        _as_wav(master_eq.get("audio") or source, mix)
        # 标题/作者/歌词要跟着文件走：拷走母带的人不该只能看到一个 wav。
        tags = tag_audio(
            mix,
            title=str(brief.get("title") or brief.get("intent") or ""),
            lyrics=str(brief.get("lyrics") or ""),
            artist="AudioFlow",
            album=str(brief.get("intent") or ""),
            comment="ACE-Step 1.5 · XL SFT BF16",
        )
        stem_report: dict[str, Any] = {"available": False, "reason": "关闭"}
        if bool(master_params.get("stems", False)):
            # 分轨不再卡在母带里同步跑：demucs 在 CPU 上要几十秒、带分轨的母带
            # 会一直等到它跑完才返回，人看到的就是"母带卡了十分钟"。
            # 先把母带领走，分轨挂后台，跑完回写 report。
            stem_report = {"available": False, "status": "running", "reason": "后台分轨中"}
            self._stems_async(song_dir, mix, master_dir, report_path)
        report = {
            "provider": "ace-step-1.5",
            "mix": str(mix),
            "audio": str(mix),
            "source": str(source),
            "render_hash": render_hash,
            "master_eq": master_eq.get("master_report") or {},
            "stems": stem_report,
            "tags": tags,
            "duration_s": round(float(sf.info(str(mix)).frames / sf.info(str(mix)).samplerate), 2),
            "input_hash": input_hash,
            "params": master_params,
        }
        _write_json(report_path, report)
        self._set_node(
            manifest, "master", params=master_params, input_hash=input_hash,
            output=str(mix), status="approved",
            extra={"report": str(report_path), "stems": stem_report.get("status", "unavailable")},
        )
        self._save(song_dir, manifest)
        return report

    def _stems_async(
        self, song_dir: Path, mix: Path, master_dir: Path, report_path: Path,
    ) -> None:
        """后台分轨：母带先交付，stem 跑完把结果补进 report 和节点记录。"""

        def job() -> None:
            try:
                stem_out = self._stems.execute(
                    AgentState(intent="", artifacts={"audio_path": str(mix)}),
                    {"output_dir": str(master_dir / "stems")}, EventLog(),
                )
            except (AgentError, OSError) as exc:  # noqa: BLE001 - 后台线程不能抛出去
                stem_out = {"_unavailable": True, "_reason": str(exc)[:400]}
            if stem_out.get("_unavailable"):
                result: dict[str, Any] = {
                    "available": False, "status": "unavailable",
                    "error": str(stem_out.get("_reason") or "分轨不可用"),
                }
            else:
                vocal = master_dir / "vocal.wav"
                accompaniment = master_dir / "accompaniment.wav"
                try:
                    shutil.copy2(stem_out["vocal_path"], vocal)
                    shutil.copy2(stem_out["accompaniment_path"], accompaniment)
                    result = {
                        "available": True,
                        **check_stems(mix, vocal, accompaniment),
                        "vocal": str(vocal), "accompaniment": str(accompaniment),
                    }
                except OSError as exc:  # noqa: BLE001
                    result = {"available": False, "status": "unavailable", "error": str(exc)[:300]}
            try:
                report = _read_json(report_path) or {}
                report["stems"] = result
                _write_json(report_path, report)
            except OSError:
                pass
            try:
                manifest = self._nodes(song_dir)
                node = (manifest.get("nodes") or {}).get("master") or {}
                node["stems"] = result.get("status", "unavailable")
                node.setdefault("extra", {})["stems"] = result.get("status", "unavailable")
                manifest.setdefault("nodes", {})["master"] = node
                self._save(song_dir, manifest)
            except OSError:
                pass

        threading.Thread(target=job, daemon=True, name="af-stems").start()

    # ── public operations ──────────────────────────────────────
    def run(
        self, *, intent: str, lyrics: str,
        stop_after: str = "review", approved: Iterable[str] = (),
        style: str = "", bpm: int = 96, seed: int = 20261128,
        duration: float | None = None, target_voice: str = "",
        target_voice_required: bool = False, title: str = "", **_: Any,
    ) -> WorkflowResult:
        if stop_after not in NODES:
            raise AgentError(f"未知 stop_after={stop_after}；可选 {', '.join(NODES)}")
        song_dir = self.song_dir(intent, lyrics)
        song_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._nodes(song_dir)
        brief_params = self._params(manifest, "brief")
        render_params = self._params(manifest, "render")
        has_brief = bool((manifest["nodes"].get("brief") or {}).get("input_hash"))
        has_render = bool((manifest["nodes"].get("render") or {}).get("input_hash"))
        # `run` is also used to resume after a tune. Only seed the brief from
        # the call arguments on first creation; otherwise a later status/produce
        # call with default bpm=96 would silently undo a tuned bpm=100.
        if not has_brief:
            brief_params.update({
                "style": style or brief_params.get("style") or DEFAULT_STYLE,
                "bpm": int(bpm or brief_params.get("bpm") or 96),
                "duration": duration if duration is not None else brief_params.get("duration"),
                "target_voice": target_voice,
                "title": title or brief_params.get("title") or intent,
            })
        if not has_render:
            render_params["seed"] = int(seed)

        brief = self._run_brief(
            song_dir=song_dir, manifest=manifest, intent=intent,
            lyrics=lyrics, params=brief_params,
        )
        if stop_after == "brief":
            return WorkflowResult("brief", None, {"brief": str(song_dir / "brief.json")}, brief)

        codes = self._run_codes(
            song_dir=song_dir, manifest=manifest, brief=brief,
            params=self._params(manifest, "codes"),
        )
        if stop_after == "codes":
            return WorkflowResult("codes", None, {"codes": str(song_dir / "codes")}, codes)

        render = self._adopt_orphan_render(
            song_dir=song_dir, manifest=manifest, brief=brief,
        ) or self._run_render(
            song_dir=song_dir, manifest=manifest, brief=brief,
            codes_payload=codes, params=render_params,
        )
        if stop_after == "render":
            return WorkflowResult(
                "render", str(render.get("audio") or ""),
                {"render": str(song_dir / "render")}, render,
            )

        review = self._run_review(
            song_dir=song_dir, manifest=manifest, brief=brief,
            render_report=render, params=self._params(manifest, "review"),
        )
        if stop_after == "review":
            return WorkflowResult(
                "review", str(review.get("candidate") or render.get("audio") or ""),
                {"review": str(song_dir / "review")}, review,
            )
        return WorkflowResult(
            "review", str(review.get("candidate") or render.get("audio") or ""),
            {"review": str(song_dir / "review")}, review,
        )

    def tune(
        self, *, intent: str, lyrics: str, node: str, params: dict[str, Any],
        rerun_downstream: bool = True, force: bool = False,
        style: str = "", bpm: int = 96,
        seed: int = 20261128, duration: float | None = None,
        target_voice: str = "", events: EventLog | None = None,
    ) -> dict[str, Any]:
        node = str(node or "").strip()
        if node not in NODES:
            raise AgentError(f"未知节点 {node!r}；可选 {', '.join(NODES)}")
        if not isinstance(params, dict):
            raise AgentError("tune 的 params 必须是对象")
        song_dir = self.song_dir(intent, lyrics)
        if not (song_dir / "brief.json").is_file():
            raise AgentError("还没有 brief；先 start。")
        manifest = self._nodes(song_dir)
        brief = _read_json(song_dir / "brief.json")
        normalized = {}
        for key, value in params.items():
            normalized[PARAM_ALIASES.get(str(key), str(key))] = value
        params = {**self._params(manifest, node), **normalized}
        old_hash = (manifest["nodes"].get(node) or {}).get("input_hash")
        # Persist the new params first. Even if the engine fails, the node
        # panel shows what was attempted instead of pretending nothing moved.
        manifest["nodes"].setdefault(node, {})["params"] = params
        self._stale_after(manifest, node) if rerun_downstream else None
        self._save(song_dir, manifest)

        if node == "brief":
            brief = self._run_brief(
                song_dir=song_dir, manifest=manifest, intent=intent,
                lyrics=str(params.get("lyrics") or lyrics), params=params,
            )
            if not rerun_downstream:
                return {"node": node, "status": "approved", "brief": brief}
            codes = self._run_codes(
                song_dir=song_dir, manifest=manifest, brief=brief,
                params=self._params(manifest, "codes"), force=force,
            )
            render = self._run_render(
                song_dir=song_dir, manifest=manifest, brief=brief,
                codes_payload=codes, params=self._params(manifest, "render"), force=force,
            )
            review = self._run_review(
                song_dir=song_dir, manifest=manifest, brief=brief,
                render_report=render, params=self._params(manifest, "review"), force=force,
            )
            return {
                "node": node, "status": "approved", "audio": render.get("audio"),
                "review": review, "nodes": self.node_rows(song_dir),
            }

        if node == "codes":
            codes = self._run_codes(
                song_dir=song_dir, manifest=manifest, brief=brief,
                params=params, force=force,
            )
            if not rerun_downstream:
                return {"node": node, "status": "approved", "codes": str(song_dir / "codes"), "cache_hit": bool(codes.get("_cache_hit"))}
            render = self._run_render(
                song_dir=song_dir, manifest=manifest, brief=brief,
                codes_payload=codes, params=self._params(manifest, "render"), force=force,
            )
            review = self._run_review(
                song_dir=song_dir, manifest=manifest, brief=brief,
                render_report=render, params=self._params(manifest, "review"), force=force,
            )
            return {
                "node": node, "status": "approved", "audio": render.get("audio"),
                "review": review, "nodes": self.node_rows(song_dir),
            }

        if node == "render":
            codes_path = (manifest["nodes"].get("codes") or {}).get("output")
            if not codes_path or not Path(codes_path).is_file():
                raise AgentError("codes 节点没有产物；先跑 codes 或 tune codes。")
            codes = _read_json(Path(codes_path))
            render = self._run_render(
                song_dir=song_dir, manifest=manifest, brief=brief,
                codes_payload=codes, params=params, force=force,
            )
            if not rerun_downstream:
                return {"node": node, "status": "approved", "audio": render.get("audio"), "cache_hit": bool(render.get("_cache_hit"))}
            review = self._run_review(
                song_dir=song_dir, manifest=manifest, brief=brief,
                render_report=render, params=self._params(manifest, "review"), force=force,
            )
            return {
                "node": node, "status": "approved", "audio": render.get("audio"),
                "review": review, "nodes": self.node_rows(song_dir),
            }

        if node == "review":
            render_path = (manifest["nodes"].get("render") or {}).get("output")
            if not render_path or not Path(render_path).is_file():
                raise AgentError("render 节点没有产物；先跑 render。")
            render = _read_json((manifest["nodes"].get("render") or {}).get("report") or Path(render_path).with_suffix(".json"))
            render.setdefault("audio", render_path)
            review = self._run_review(
                song_dir=song_dir, manifest=manifest, brief=brief,
                render_report=render, params=params, force=force,
            )
            return {"node": node, "status": "approved", "review": review, "nodes": self.node_rows(song_dir)}

        # master
        render_path = (manifest["nodes"].get("render") or {}).get("output")
        if not render_path or not Path(render_path).is_file():
            raise AgentError("render 节点没有产物；先跑 render。")
        render = _read_json((manifest["nodes"].get("render") or {}).get("report") or Path(render_path).with_suffix(".json"))
        render.setdefault("audio", render_path)
        master = self._run_master(
            song_dir=song_dir, manifest=manifest, brief=brief,
            render_report=render, params=params, force=force,
        )
        return {"node": node, "status": "approved", "audio": master.get("mix"), "master": master, "nodes": self.node_rows(song_dir)}

    def produce(self, *, intent: str, lyrics: str,
                style: str = "", bpm: int = 96, seed: int = 20261128,
                branch: str = "reroll", events: EventLog | None = None,
                **_: Any) -> dict[str, Any]:
        song_dir = self.song_dir(intent, lyrics)
        manifest = self._nodes(song_dir)
        current = int(self._params(manifest, "render")["seed"])
        new_seed = int(seed) if int(seed) != current else current + 1
        result = self.tune(
            intent=intent, lyrics=lyrics, node="render",
            params={"seed": new_seed}, rerun_downstream=True,
            style=style, bpm=bpm, seed=new_seed, events=events,
        )
        result["branch"] = "reroll"
        result["seed"] = new_seed
        manifest = self._nodes(song_dir)
        manifest.setdefault("nodes", {}).setdefault("produce", {})["status"] = "approved"
        self._save(song_dir, manifest)
        return result

    def node_rows(self, song_dir: Path) -> list[dict[str, Any]]:
        manifest = self._nodes(song_dir)
        rows: list[dict[str, Any]] = []
        for name in NODES:
            item = manifest["nodes"].get(name) or {}
            rows.append({
                "name": name, "label": NODE_LABELS[name],
                "status": item.get("status") or "pending",
                "params": item.get("params") or self._params(manifest, name),
                "input_hash": item.get("input_hash") or "",
                "output": item.get("output") or "",
            })
        return rows

    def snapshot(self, song_dir: Path) -> dict[str, Any]:
        manifest = self._nodes(song_dir)
        brief = _read_json(song_dir / "brief.json")
        renders = self._candidate_rows(song_dir)
        review_path = (manifest["nodes"].get("review") or {}).get("output")
        review = _read_json(Path(review_path)) if review_path else {}
        master_path = (manifest["nodes"].get("master") or {}).get("output")
        master_report_path = (manifest["nodes"].get("master") or {}).get("report")
        select = _read_json(song_dir / "select.json")
        audio = master_path if master_path and Path(master_path).is_file() else (
            (manifest["nodes"].get("render") or {}).get("output") or ""
        )
        if not audio and renders:
            audio = renders[-1].get("audio") or ""
        stage = "master" if master_path else ("review" if review else "render")
        if not (manifest["nodes"].get("render") or {}).get("input_hash"):
            stage = "codes" if (manifest["nodes"].get("codes") or {}).get("input_hash") else "brief"
        return {
            "ok": True,
            "song_id": song_dir.name,
            "intent": brief.get("intent") or manifest.get("intent") or "",
            "lyrics_preview": str(brief.get("lyrics") or "")[:80],
            "lyrics": str(brief.get("lyrics") or ""),
            "status": "done" if master_path else "paused",
            "stage": stage,
            "audio": audio,
            "candidates": renders,
            "review": {
                "verdict": review.get("verdict"),
                "next_action": review.get("next_action"),
                "issues": (review.get("issues") or [])[:6],
            },
            "selected": select.get("selected") or None,
            "master": _read_json(Path(master_report_path)) if master_report_path else None,
            "nodes": self.node_rows(song_dir),
            "route": ROUTE,
            "stages": {
                "brief": (manifest["nodes"].get("brief") or {}).get("status", "pending"),
                "codes": (manifest["nodes"].get("codes") or {}).get("status", "pending"),
                "render": (manifest["nodes"].get("render") or {}).get("status", "pending"),
                "review": (manifest["nodes"].get("review") or {}).get("status", "pending"),
                "master": (manifest["nodes"].get("master") or {}).get("status", "pending"),
            },
            "message": (
                "ACE 节点链路已就绪；可 tune 单个节点，不必整首重开。"
                if renders else "还没有 render 候选。"
            ),
        }

    def _candidate_rows(self, song_dir: Path) -> list[dict[str, Any]]:
        manifest = self._nodes(song_dir)
        rows: list[dict[str, Any]] = []
        takes = sorted(manifest.get("takes") or [], key=lambda item: float(item.get("created_at") or 0))
        for index, take in enumerate(takes):
            audio = take.get("audio")
            if not audio or not Path(str(audio)).is_file():
                continue
            rows.append({
                "label": chr(ord("A") + index) if index < 3 else f"T{index + 1}",
                "provider": "ace-step-1.5",
                "role": f"ACE 候选 · seed {take.get('seed')}",
                "audio": str(audio),
                "metrics": {},
                "source": "render",
                "render_hash": take.get("render_hash"),
                "seed": take.get("seed"),
            })
        return rows

    def select(self, *, intent: str, lyrics: str, keep: str | None) -> dict[str, Any]:
        song_dir = self.song_dir(intent, lyrics)
        manifest = self._nodes(song_dir)
        rows = self._candidate_rows(song_dir)
        if not rows:
            raise AgentError("没有可选择的候选；先跑 render。")
        store = self._version_store or VersionStore(song_dir / "versions")
        records = []
        for row in rows:
            version = store.record(
                row["audio"], capability=row["provider"],
                reason=row["role"], kind="candidate",
                meta={"label": row["label"], "source": row["source"]},
            )
            records.append({**row, "version_id": version.version_id, "status": version.status})
        chosen = None
        if keep:
            wanted = str(keep).strip().upper()
            chosen = next((r for r in records if r["label"] == wanted), None)
            if chosen is None:
                raise AgentError(
                    f"没有候选 {keep!r}；当前只有 "
                    + ", ".join(f"{r['label']}={r['provider']}" for r in records)
                )
            store.mark(chosen["version_id"], "kept", reason="人工盲选")
        payload = {
            "candidates": records,
            "selected": chosen,
            "blind_note": "A/B/C 是盲听标签；provider 只写给机器审计。",
        }
        _write_json(song_dir / "select.json", payload)
        manifest.setdefault("nodes", {}).setdefault("select", {})["status"] = "approved" if chosen else "draft"
        manifest["nodes"]["select"]["selected"] = chosen["label"] if chosen else None
        self._save(song_dir, manifest)
        return payload

    def master(
        self, *, intent: str, lyrics: str,
        style: str = "", bpm: int = 96, seed: int = 20261128,
        target_voice: str = "", target_voice_required: bool = False,
        waive: bool = False, events: EventLog | None = None, **_: Any,
    ) -> dict[str, Any]:
        song_dir = self.song_dir(intent, lyrics)
        select = _read_json(song_dir / "select.json")
        chosen = select.get("selected") or {}
        audio = chosen.get("audio") if isinstance(chosen, dict) else None
        if not audio or not Path(str(audio)).is_file():
            raise AgentError("master 需要先由人 keep 一版候选（A/B/C）；代码不替人选。")
        manifest = self._nodes(song_dir)
        # A selected take may not be the current render; rebind review/master
        # to that take through a small manifest overlay.
        render_hash = chosen.get("render_hash") or _sha("selected", audio)
        manifest["nodes"]["render"] = {
            **(manifest["nodes"].get("render") or {}),
            "input_hash": render_hash, "output": str(audio), "status": "approved",
        }
        report = _read_json(Path(str(audio)).with_suffix(".json"))
        report.setdefault("audio", str(audio))
        brief = _read_json(song_dir / "brief.json")
        # Do not master a take whose review says repair/blocking. A human can
        # waive explicitly, but the default path must not launder a failed take
        # into a finished master.
        review = {}
        for path in sorted((song_dir / "review").glob("*.json")):
            row = _read_json(path)
            if row.get("render_hash") == render_hash:
                review = row
                break
        # 「测不出来」和「测出来不行」是两件事：
        # - repair/blocking：真的有问题，必须由人 waive 才能硬出母带；
        # - incomplete：只是 ASR / 分轨脚本在这台机器上不存在，指标没测全，
        #   音频本身没被判为不合格。这一条不该把人永久挡在门外——
        #   否则每次出成品都停在“评审没过”，人听到的就是“引擎出错、出不来”。
        verdict = str(review.get("verdict") or "")
        blocking = bool(review.get("blocking"))
        if not waive and (verdict == "repair" or blocking):
            raise AgentError(
                "这一版评审没过（verdict="
                f"{verdict or 'missing'}）；要母带必须由人明确 waive。"
            )
        master = self._run_master(
            song_dir=song_dir, manifest=manifest, brief=brief,
            render_report=report, params=self._params(manifest, "master"),
        )
        self._save(song_dir, manifest)
        # 走到最后一步才定版：母带成品进迭代版本并吃一个递增的 vN。
        try:
            store = self._version_store or VersionStore(song_dir / "versions")
            version = store.record(
                master.get("audio") or master.get("mix"),
                capability="ace-step-1.5",
                kind="iteration",
                # 出成品 ≠ 定稿：先挂成待确认，人点头（/api/song/confirm）才进作品库。
                status="candidate",
                seed=int(seed) if seed is not None else None,
                reason=f"母带完成 · 待确认 · {int(bpm)} BPM · seed {seed}",
                meta={
                    "brief": {
                        key: brief.get(key)
                        for key in ("style", "bpm", "duration", "target_voice")
                    },
                    "render_hash": render_hash,
                    "master": dict(master.get("params") or {}),
                    "lufs": (master.get("master_eq") or {}).get("integrated_lufs"),
                },
            )
            master["version"] = {
                "id": version.version_id,
                "seq": version.seq,
                "label": version.label,
            }
        except (VersionStoreError, OSError) as exc:  # 定版失败不能吃掉成品
            master["version_error"] = str(exc)[:200]
        return master


# ── ACE review ─────────────────────────────────────────────────
def build_ace_review(metrics: dict[str, Any], *, thresholds: dict[str, Any] | None = None) -> dict[str, Any]:
    """ACE-specific verdict. No score / no pitch; do not fake either."""
    limits = {
        "asr_min": 0.55,
        "spectral_mud_max": 0.40,
        "spectral_air_min": 0.02,
        **(thresholds or {}),
    }
    issues: list[dict[str, Any]] = []
    audio = metrics.get("audio") or {}
    if str(audio.get("status") or "") == "fail":
        issues.append({
            "area": "delivery", "owner": "ace", "action": "review",
            "severity": "blocking", "evidence": "成品音频缺失、为空或不可读",
            "detail": {"audio": audio},
        })
    elif audio.get("duration_ok") is False:
        issues.append({
            "area": "composition", "owner": "ace", "action": "tune",
            "severity": "blocking",
            "evidence": f"成品时长 {audio.get('seconds')}s 没达到目标；先 tune brief.duration 或补词",
            "detail": {"audio": audio},
        })
    asr = metrics.get("asr") or {}
    if not asr.get("available"):
        issues.append({
            "area": "vocal", "owner": "ace", "action": "review",
            "severity": "warning",
            "evidence": "咬字未测量：" + str(asr.get("error") or "ASR 不可用"),
        })
    elif isinstance(asr.get("similarity"), (int, float)) and float(asr["similarity"]) < float(limits["asr_min"]):
        issues.append({
            "area": "vocal", "owner": "ace", "action": "tune",
            "severity": "blocking",
            "evidence": (
                f"咬字相似度 {float(asr['similarity']):.3f} < {float(limits['asr_min']):.3f}；"
                "先 tune render.seed / codes.temperature，整曲重渲染，不拼接"
            ),
            "detail": {"similarity": float(asr["similarity"])},
        })
    spectral = metrics.get("spectral") or {}
    if spectral.get("available"):
        mud = (spectral.get("bands_pct") or {}).get("mud")
        air = (spectral.get("bands_pct") or {}).get("air")
        if isinstance(mud, (int, float)) and float(mud) > float(limits["spectral_mud_max"]):
            issues.append({
                "area": "arrangement", "owner": "master", "action": "master",
                "severity": "warning", "evidence": f"250–500Hz 占比 {float(mud):.3f} 偏高",
                "detail": {"mud": float(mud), "air": air},
            })
        if isinstance(air, (int, float)) and float(air) < float(limits["spectral_air_min"]):
            issues.append({
                "area": "arrangement", "owner": "master", "action": "master",
                "severity": "warning", "evidence": f"6kHz 以上占比 {float(air):.3f} 偏低",
                "detail": {"mud": mud, "air": float(air)},
            })
    delivery = metrics.get("delivery") or {}
    if not delivery.get("available"):
        issues.append({
            "area": "delivery", "owner": "master", "action": "master",
            "severity": "warning", "evidence": "交付指标未测量：" + str(delivery.get("error") or "未测量"),
        })
    elif delivery.get("measurable"):
        peak = delivery.get("true_peak_dbtp")
        clips = delivery.get("clip_samples")
        if delivery.get("silent"):
            issues.append({
                "area": "delivery", "owner": "master", "action": "master",
                "severity": "blocking", "evidence": "成品是数字静音",
            })
        elif (isinstance(peak, (int, float)) and float(peak) > 0.0) or (
            isinstance(clips, (int, float)) and float(clips) > 0
        ):
            issues.append({
                "area": "delivery", "owner": "master", "action": "master",
                "severity": "blocking",
                "evidence": f"交付峰值/削波不合格：true_peak={peak}，clip={clips}",
            })
    stems = metrics.get("stems") or {}
    if stems.get("skipped"):
        # 分轨是"要了才做"的活，没要就不算没测过。
        pass
    elif not stems.get("available"):
        issues.append({
            "area": "sync", "owner": "master", "action": "master",
            "severity": "warning", "evidence": "分轨不可用：" + str(stems.get("error") or "未测量"),
        })
    elif str(stems.get("status") or "") == "fail":
        issues.append({
            "area": "sync", "owner": "master", "action": "master",
            "severity": "blocking", "evidence": "人声/伴奏分轨缺失或时长不一致",
            "detail": {"stems": stems},
        })
    blocking = [item for item in issues if item["severity"] == "blocking"]
    warnings = [item for item in issues if item["severity"] == "warning"]
    next_action = None
    for item in blocking:
        if item["action"] in {"tune", "master"}:
            next_action = {
                "action": item["action"], "owner": item["owner"],
                "reason": item["evidence"], "severity": item["severity"],
            }
            break
    measured = {
        "asr": bool(asr.get("available")),
        "pitch": False,
        "delivery": bool(delivery.get("available")),
        "stems": bool(stems.get("available")) or bool(stems.get("skipped")),
    }
    verdict = "repair" if blocking else (
        "incomplete" if not all([measured["asr"], measured["delivery"], measured["stems"]]) else "pass"
    )
    return {
        "schema": "audioflow.ace-review.v1",
        "engine": "ace-step-1.5",
        "verdict": verdict,
        "thresholds": limits,
        "issues": issues,
        "blocking": blocking,
        "warnings": warnings,
        "next_action": next_action,
        "measured": measured,
        "measurements": metrics,
    }

