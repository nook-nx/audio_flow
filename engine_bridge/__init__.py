"""引擎桥：只负责把一次 Job 变成一次 ACE 调用。

不读“当前是哪首”，只认 job 里快照下来的 song_id / params；
引擎写哪个目录由内核分配（AceWorkflow 的 song_override）。
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Callable

from audio_agent.ace_workflow import AceWorkflow

Report = Callable[..., None]


class EngineBridge:
    def __init__(self, songs_root: str | Path) -> None:
        self.root = Path(songs_root)
        self._workflow: AceWorkflow | None = None

    def workflow(self) -> AceWorkflow:
        # 模型加载很贵，进程内只起一次；队列本来就是单通道，不存在并发调用。
        if self._workflow is None:
            self._workflow = AceWorkflow(self.root)
        return self._workflow

    def shutdown(self) -> None:
        if self._workflow is not None:
            try:
                self._workflow.shutdown()
            finally:
                self._workflow = None

    @contextlib.contextmanager
    def _pinned(self, song_id: str, report: Report, cancel: Any | None = None):
        """把这次任务钉死在某首歌的目录上，并把节点变化转成进度。"""
        workflow = self.workflow()
        workflow._song_override = song_id
        workflow.cancel_event = cancel
        workflow.on_node = lambda node: report(str(node))
        # 节点内部的引擎进度（0~1 + 阶段文案）也走同一条 report：
        # report(stage, progress=..., detail=...) 由队列写进 job，界面实时显示。
        workflow.on_progress = (
            lambda node, progress, detail: report(
                str(node), progress=progress, detail=detail
            )
        )
        try:
            yield workflow
        finally:
            workflow._song_override = ""
            workflow.cancel_event = None
            workflow.on_node = None
            workflow.on_progress = None

    def _song_inputs(self, song_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        folder = self.root / song_id
        key = json.loads((folder / "dirkey.json").read_text(encoding="utf-8"))
        brief = json.loads((folder / "brief.json").read_text(encoding="utf-8"))
        return key, brief

    def execute(self, job, report: Report) -> dict[str, Any]:
        action = job.action
        params = dict(job.params or {})

        if action == "start":
            lyrics = str(params.get("lyrics") or "").strip()
            if not lyrics:
                raise RuntimeError("新歌没有词：先让用户给一段词或让文案节点写一版")
            with self._pinned(job.song_id, report, getattr(job, "cancel_event", None)) as workflow:
                report("brief")
                result = workflow.run(
                    intent=str(params.get("intent") or params.get("style") or "民谣"),
                    lyrics=lyrics,
                    stop_after=str(params.get("stop_after") or "review"),
                    style=str(params.get("style") or ""),
                    bpm=int(params.get("bpm") or 96),
                    seed=int(params.get("seed") or 20261128),
                    duration=float(params.get("duration") or 0) or None,
                    target_voice=str(params.get("target_voice") or ""),
                    title=str(params.get("title") or ""),
                )
            return {
                "audio": str(getattr(result, "audio", "") or ""),
                "node": str(getattr(result, "stop_after", "") or ""),
            }

        if action in {"tune", "master"}:
            key, brief = self._song_inputs(job.song_id)
            node = str(params.get("node") or ("master" if action == "master" else "brief"))
            node_params = dict(params.get("params") or {})
            # 任务入队时快照的参数优先于磁盘 brief：连排两条不同 bpm 的 tune，
            # 各吃各的参数，不被上一条写回的 brief 冲掉。
            def _pick(name: str, default: Any) -> Any:
                if name in node_params and node_params[name] not in (None, ""):
                    return node_params[name]
                return default
            with self._pinned(job.song_id, report, getattr(job, "cancel_event", None)) as workflow:
                report(f"tune:{node}")
                result = workflow.tune(
                    intent=key["intent"], lyrics=key["lyrics"], node=node,
                    params=node_params,
                    rerun_downstream=bool(params.get("rerun_downstream", True)),
                    force=bool(params.get("force", False)),
                    style=str(_pick("style", brief.get("style") or "")),
                    bpm=int(_pick("bpm", brief.get("bpm") or 82)),
                    seed=int(_pick("seed", brief.get("seed") or 20261128)),
                    duration=float(_pick("duration", brief.get("duration") or 0) or 0) or None,
                    target_voice=str(_pick("target_voice", brief.get("target_voice") or "")),
                )
            return {
                "node": node,
                "audio": str((result or {}).get("audio") or ""),
            }

        raise RuntimeError(f"内核不认识动作 {action!r}")
