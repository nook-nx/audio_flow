"""渲染通道：只有一条。后来的排队，不并发。

Job 入队即快照 song_id / params，执行时不再读“当前是哪首”——
这是之前「调参改错歌」「排队排到别人工程」的根治点。

persist_dir 给定时，每个 job 的状态变化落盘成 JSON；重启后恢复：
排队的继续排队，跑了一半的标记失败（不自动重跑，避免重复渲染），
已完成的留痕可查——界面不再出现「记录已失效」的空洞。
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from .domain import Job, JobCancelled, make_job
from .events import EventBus

Executor = Callable[[Job, Callable[[str], None]], dict[str, Any]]


class JobQueue:
    def __init__(self, events: EventBus, executor: Executor | None = None,
                 keep: int = 60, persist_dir: str | Path | None = None) -> None:
        self.events = events
        self.executor = executor
        self._cond = threading.Condition()
        self._pending: deque[Job] = deque()
        self._jobs: dict[str, Job] = {}
        self._running: str = ""
        # 正在跑的那单的中断信号：执行器（引擎子进程）轮询它，见到置位就 kill 子进程收工。
        # 挂到 job.cancel_event 上交给执行器，不落盘（重启时 running 一律按中断处理）。
        self._cancel_events: dict[str, threading.Event] = {}
        self._save_lock = threading.Lock()
        self._notes: list[dict[str, Any]] = []
        self._keep = keep
        self._persist = Path(persist_dir) if persist_dir else None
        if self._persist:
            self._persist.mkdir(parents=True, exist_ok=True)
            self._load()
        self._worker = threading.Thread(target=self._loop, name="job-lane", daemon=True)
        self._worker.start()

    # ── 持久化 ────────────────────────────────────────────
    def _path(self, job_id: str) -> Path:
        assert self._persist is not None
        return self._persist / f"{job_id}.json"

    def _save(self, job: Job) -> None:
        if not self._persist:
            return
        try:
            with self._save_lock:
                tmp = self._persist / f"{job.id}.tmp-{threading.get_ident()}"
                tmp.write_text(json.dumps(job.to_dict(), ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, self._path(job.id))
        except OSError:
            pass

    def _load(self) -> None:
        assert self._persist is not None
        queued: list[Job] = []
        for path in self._persist.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict) or not raw.get("id"):
                continue
            job = Job(
                id=str(raw["id"]),
                action=str(raw.get("action") or ""),
                song_id=str(raw.get("song_id") or ""),
                project_id=str(raw.get("project_id") or ""),
                params=dict(raw.get("params") or {}),
                status=str(raw.get("status") or "queued"),
                cancel_requested=bool(raw.get("cancel_requested")),
                stage=str(raw.get("stage") or ""),
                progress=(
                    float(raw["progress"]) if raw.get("progress") is not None else None
                ),
                detail=str(raw.get("detail") or ""),
                stage_log=[
                    item for item in (raw.get("stage_log") or [])
                    if isinstance(item, dict) and item.get("stage")
                ],
                created_at=float(raw.get("created_at") or time.time()),
                started_at=float(raw.get("started_at") or 0.0),
                finished_at=float(raw.get("finished_at") or 0.0),
                error=str(raw.get("error") or ""),
                result=dict(raw.get("result") or {}),
            )
            if job.status == "running":
                # 重启即中断：不自动重跑（避免重复渲染），标记失败留痕
                job.status = "failed"
                job.cancel_requested = False
                job.error = job.error or "应用重启，任务中断"
                job.finished_at = time.time()
            self._jobs[job.id] = job
            if job.status == "queued":
                queued.append(job)
            self._save(job)
        for job in sorted(queued, key=lambda item: item.created_at):
            self._pending.append(job)

    # ── 对外 ─────────────────────────────────────────────
    def set_executor(self, executor: Executor) -> None:
        self.executor = executor

    def submit(self, action: str, song_id: str, project_id: str,
               params: dict[str, Any] | None = None) -> Job:
        job = make_job(action, song_id, project_id, params)
        with self._cond:
            self._jobs[job.id] = job
            self._pending.append(job)
            position = len(self._pending) if self._running else 0
            self._cond.notify()
        self._save(job)
        self.events.publish("job.queued", {
            "job": job.to_dict(),
            "position": position or 1,
            "queue_len": len(self._pending),
        })
        return job

    def snapshot(self, song_id: str = "", project_id: str = "") -> dict[str, Any]:
        """任何时刻都给全量：在跑的、排队的、位次。忙不忙都一样。"""
        with self._cond:
            pending = list(self._pending)
            running = self._jobs.get(self._running)
            rows = []
            for index, job in enumerate(pending, start=1):
                rows.append({**job.to_dict(), "position": index})
            return {
                "running": running.to_dict() if running and running.status == "running" else None,
                "queue": rows,
                "queue_len": len(pending),
                "song_id": song_id,
                "project_id": project_id,
                "notes": self._notes[-3:],
                # 按结束时间排（没结束的用开始/创建时间兜底），新的在最后。
                # 不能直接拿 _jobs 的插入顺序：重启后 _load 是按文件名 glob 进来的，
                # 那个顺序是随机的，「最近」列表会乱。
                "recent": [
                    job.to_dict()
                    for job in sorted(
                        self._jobs.values(),
                        key=lambda item: item.finished_at or item.started_at or item.created_at,
                    )[-8:]
                ],
            }

    def _drop_pending(self, job: Job) -> Job:
        """从排队里摘掉一条（调用方须持 self._cond）。"""
        self._pending.remove(job)
        job.status = "cancelled"
        job.finished_at = time.time()
        self._cond.notify_all()
        self._save(job)
        self.events.publish("job.cancelled", {"job": job.to_dict()})
        return job

    def _request_interrupt(self, job: Job) -> Job:
        """给正在跑的那单置中断信号（调用方须持 self._cond）。幂等。"""
        if not job.cancel_requested:
            job.cancel_requested = True
            event = self._cancel_events.get(job.id)
            if event is not None:
                event.set()
            self._save(job)
            self.events.publish("job.cancelling", {"job": job.to_dict()})
        return job

    def cancel(self, project_id: str = "", song_id: str = "", job_id: str = "") -> Job | None:
        """撤单 / 中断。

        - 指定 job_id：排队的直接撤掉；正在跑的置中断信号——执行器会杀掉引擎子进程，
          工作线程收尾时把它落成 cancelled（之前 cancel_requested=True，界面显示「正在中断」）。
        - 不指定 job_id：优先中断正在跑且匹配的那单，并把匹配的排队项一并撤掉
          （用户说「停下/别做了」不是只想停当前一单、让下一单接着开工）。
        """
        with self._cond:
            if not job_id:
                run = self._jobs.get(self._running)
                if (run is not None and run.status == "running"
                        and (not project_id or run.project_id == project_id)
                        and (not song_id or run.song_id == song_id)):
                    interrupted = self._request_interrupt(run)
                    for job in list(self._pending):
                        if project_id and job.project_id != project_id:
                            continue
                        if song_id and job.song_id != song_id:
                            continue
                        self._drop_pending(job)
                    return interrupted
            for job in list(self._pending):
                if job_id and job.id != job_id:
                    continue
                if project_id and job.project_id != project_id:
                    continue
                if song_id and job.song_id != song_id:
                    continue
                return self._drop_pending(job)
            run = self._jobs.get(self._running)
            if (run is not None and run.status == "running"
                    and (not job_id or run.id == job_id)
                    and (not project_id or run.project_id == project_id)
                    and (not song_id or run.song_id == song_id)):
                return self._request_interrupt(run)
        return None

    def job(self, job_id: str) -> Job | None:
        with self._cond:
            return self._jobs.get(job_id)

    # ── 内部 ─────────────────────────────────────────────
    def _report(self, job: Job, stage: str, progress: float | None = None,
                detail: str = "") -> None:
        """节点事件 + 节点内进度。

        stage 只在换节点时追加进 stage_log（同一节点的开工/完工通知不重复记）；
        节点内进度（引擎报的 0~1 和阶段文案）单独更新，不动 stage_log。
        """
        norm = stage.split(":", 1)[1] if stage.startswith("tune:") else stage
        prev = job.stage.split(":", 1)[1] if job.stage.startswith("tune:") else job.stage
        if norm != prev:
            job.stage_log.append({"stage": norm, "at": round(time.time(), 3)})
            job.progress = None
            job.detail = ""
        job.stage = stage
        if progress is not None:
            try:
                job.progress = round(max(0.0, min(1.0, float(progress))), 4)
            except (TypeError, ValueError):
                pass
        if detail:
            job.detail = str(detail)[:160]
        self._save(job)
        self.events.publish("job.stage", {"job": job.to_dict(), "elapsed_s": job.elapsed})

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending:
                    self._cond.wait()
                job = self._pending.popleft()
                job.status = "running"
                job.started_at = time.time()
                job.cancel_requested = False
                self._running = job.id
                cancel_event = threading.Event()
                self._cancel_events[job.id] = cancel_event
                # 执行器（引擎桥）从这里拿中断信号；动态属性，不进 to_dict/落盘。
                job.cancel_event = cancel_event
            self._save(job)
            self.events.publish("job.running", {"job": job.to_dict()})

            try:
                if self.executor is None:
                    raise RuntimeError("没有配置执行器")
                result = self.executor(
                    job,
                    lambda stage, progress=None, detail="": self._report(
                        job, stage, progress=progress, detail=detail
                    ),
                ) or {}
                with self._cond:
                    # 中断信号到达后执行器仍然返回了：按中断处理，别把半成品当成功交付
                    cancel_hit = job.cancel_requested or cancel_event.is_set()
                    if not cancel_hit:
                        job.result = result
                        job.status = "done"
                        job.finished_at = time.time()
                if cancel_hit:
                    raise JobCancelled("用户中断")
                self._save(job)
                self.events.publish("job.done", {"job": job.to_dict(), "result": result})
            except JobCancelled:
                # 用户中断：不是失败，不留错误原因；回执层靠 interrupted=True 认这条
                job.status = "cancelled"
                job.finished_at = time.time()
                job.error = ""
                self._save(job)
                self.events.publish("job.cancelled", {"job": job.to_dict(), "interrupted": True})
            except Exception as exc:  # 失败必须留痕，不能只让界面卡着
                if job.cancel_requested:
                    # 中断引起的衍生异常（子进程被杀 / 连接被掐）— 账记在「已中断」上，不算失败
                    job.status = "cancelled"
                    job.finished_at = time.time()
                    job.error = ""
                    self._save(job)
                    self.events.publish("job.cancelled", {"job": job.to_dict(), "interrupted": True})
                    continue
                job.status = "failed"
                job.finished_at = time.time()
                job.error = f"{type(exc).__name__}: {exc}"
                self._notes.append({"job": job.id, "song_id": job.song_id,
                                    "action": job.action, "reason": job.error,
                                    "at": time.time()})
                del self._notes[:-8]
                self._save(job)
                self.events.publish("job.failed", {"job": job.to_dict(), "error": job.error})
            finally:
                with self._cond:
                    self._cancel_events.pop(job.id, None)
                    try:
                        delattr(job, "cancel_event")
                    except AttributeError:
                        pass
                    self._running = ""
                    self._trim()

    def _trim(self) -> None:
        if len(self._jobs) <= self._keep:
            return
        for job_id in list(self._jobs.keys())[: len(self._jobs) - self._keep]:
            job = self._jobs[job_id]
            if job.status in {"done", "failed", "cancelled"}:
                del self._jobs[job_id]
                # 内存淘汰了盘上也得删：否则重启时全被 _load 捞回来，
                # job 文件和重启恢复的列表一起无限长。
                if self._persist:
                    try:
                        self._path(job_id).unlink(missing_ok=True)
                    except OSError:
                        pass
