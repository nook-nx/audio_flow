"""事件流：所有“在跑/排队/出完了”的事实都从这里出去。

前端只要一条 SSE 连接，切页面不断；不再靠各页面自己去轮询某一首。
"""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from typing import Any


class EventBus:
    def __init__(self, keep: int = 400) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._buffer: deque[dict[str, Any]] = deque(maxlen=keep)
        self._subs: list[queue.Queue] = []

    def publish(self, kind: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, "type": kind, "at": time.time(), **(payload or {})}
            self._buffer.append(event)
            subs = list(self._subs)
        for sub in subs:
            try:
                sub.put_nowait(event)
            except Exception:
                pass
        return event

    def since(self, seq: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [item for item in self._buffer if item["seq"] > seq]

    def subscribe(self) -> queue.Queue:
        sub: queue.Queue = queue.Queue(maxsize=200)
        with self._lock:
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: queue.Queue) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    def tail(self, count: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._buffer)[-count:]

    def next_seq(self) -> int:
        with self._lock:
            return self._seq


def format_sse(event: dict[str, Any]) -> str:
    return f"id: {event.get('seq', 0)}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
