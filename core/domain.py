"""数据结构：Project 装着歌，Song 装着版本，Job 是一次实际动作。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class JobCancelled(Exception):
    """任务被用户中断：队列见到它把 job 落成 cancelled，不记成失败，也不产出回执音频。"""


@dataclass
class Song:
    id: str
    project_id: str
    title: str = ""
    created_at: float = field(default_factory=time.time)
    current_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Song":
        return cls(
            id=str(row.get("id") or ""),
            project_id=str(row.get("project_id") or ""),
            title=str(row.get("title") or ""),
            created_at=float(row.get("created_at") or 0),
            current_version=str(row.get("current_version") or ""),
        )


@dataclass
class Project:
    id: str
    title: str
    created_at: float = field(default_factory=time.time)
    songs: list[str] = field(default_factory=list)
    current_song: str = ""
    focus_song: str = ""
    # 会话记忆：等着用户回答的那个问题、上一次派活的参数
    pending: dict[str, Any] = field(default_factory=dict)
    pending_at: float = 0.0
    last_action: str = ""
    last_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Project":
        return cls(
            id=str(row.get("id") or ""),
            title=str(row.get("title") or ""),
            created_at=float(row.get("created_at") or 0),
            songs=[str(item) for item in (row.get("songs") or [])],
            current_song=str(row.get("current_song") or ""),
            focus_song=str(row.get("focus_song") or ""),
            pending=dict(row.get("pending") or {}),
            pending_at=float(row.get("pending_at") or 0),
            last_action=str(row.get("last_action") or ""),
            last_params=dict(row.get("last_params") or {}),
        )


@dataclass
class Job:
    """一次动作。入队即快照，执行时不再看“当前是哪首”。"""
    id: str
    action: str                 # start / tune / produce / master
    song_id: str
    project_id: str
    params: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"      # queued / running / done / failed / cancelled
    # 用户已要求中断这单（在跑的）：前端据此显示「正在中断…」，等工作线程收尾置 cancelled
    cancel_requested: bool = False
    stage: str = ""
    # 当前节点里引擎自报的进度（0~1）；None = 这一步没有可报的百分比（例如加载模型）。
    progress: float | None = None
    # 当前节点正在干什么（引擎阶段文案，如 "Generating music..."），前端翻译展示。
    detail: str = ""
    # 节点切换时间戳：[{stage: "brief", at: 1766...}]，用来算每个节点真实耗时。
    stage_log: list[dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["elapsed"] = self.elapsed
        return row

    @property
    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return round(end - self.started_at, 1)


def make_job(action: str, song_id: str, project_id: str, params: dict[str, Any] | None = None) -> Job:
    return Job(
        id=new_id("j"),
        action=action,
        song_id=song_id,
        project_id=project_id,
        params=dict(params or {}),
    )
