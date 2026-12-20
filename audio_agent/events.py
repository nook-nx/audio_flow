"""思考过程事件流：智能体的每一步决策都落事件，前端可见。

事件名对应蓝图 §9.3。事件是决策的真实投影，不是装饰性的日志。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from threading import Lock
from typing import Any


@dataclass
class AgentEvent:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
    # 发生时刻（epoch 秒）。界面上"这次已经渲染多久了"只能从这里算：后台线程
    # 一跑几分钟，没有时间戳，界面上就只剩一条静止的"引擎开工"，看着像没反应。
    # 旧档案里的事件没有这个字段，读回来是 0——那时界面上显示"—"，不编一个时长。
    ts: float = 0.0


class EventLog:
    """内存事件流。持久化由接口层负责（P5），核心不依赖存储。"""

    def __init__(self) -> None:
        self._events: list[AgentEvent] = []
        # P5：事件由后台线程写入、SSE 线程读取，显式加锁而非依赖 GIL 直觉。
        self._lock = Lock()

    def emit(self, event_type: str, iteration: int = 0, **payload: Any) -> AgentEvent:
        event = AgentEvent(type=event_type, payload=payload, iteration=iteration,
                           ts=time.time())
        with self._lock:
            self._events.append(event)
        return event

    def extend(self, events: list[dict[str, Any]]) -> None:
        """从档案回灌历史事件（重启后接着续跑，SSE 的游标要连贯）。"""
        with self._lock:
            for raw in events:
                self._events.append(AgentEvent(
                    type=str(raw.get("type") or "unknown"),
                    payload=dict(raw.get("payload") or {}),
                    iteration=int(raw.get("iteration") or 0),
                    ts=float(raw.get("ts") or 0.0),
                ))

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self._events]

    def since(self, index: int) -> list[dict[str, Any]]:
        """返回从 index 起的事件（SSE 增量推送用）。"""
        with self._lock:
            return [asdict(e) for e in self._events[index:]]

    def count(self) -> int:
        with self._lock:
            return len(self._events)

    def summary(self) -> list[str]:
        return [
            f"[{e['iteration']}] {e['type']}: {_brief(e['payload'])}"
            for e in self.all()
        ]


def _brief(payload: dict[str, Any]) -> str:
    keep = ("name", "reason", "type", "question", "score", "call", "capability")
    parts = [f"{k}={payload[k]}" for k in keep if k in payload]
    return ", ".join(parts) if parts else str(payload)[:80]
