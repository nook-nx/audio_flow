"""消息落库：SQLite 一张 messages 表，不再写 chat.json。

消息和产物是两回事——产物是磁盘上的 wav/分轨，消息只是对话记录。
以前每个工程一份 chat.json，删工程顺手把对话带走了，也容易被当成
“文件”一起清。现在只有这一张表，谁也别想用清文件的逻辑碰它。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

MAX_KEPT = 400


class ChatDB:
    """一个库、一张表。payload 存整行 JSON，列只留能查的字段。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    at REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_project ON messages(project_id, id)"
            )
            self._conn.commit()

    def messages(self, project_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM messages WHERE project_id = ? ORDER BY id",
                (project_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for (payload,) in rows:
            try:
                row = json.loads(payload)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
        return out

    def append(self, project_id: str, row: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(project_id, at, payload) VALUES(?, ?, ?)",
                (project_id, float(row.get("at") or 0), json.dumps(row, ensure_ascii=False)),
            )
            # 每个工程只留最近 MAX_KEPT 条，老的一起删，不留隐形垃圾。
            self._conn.execute(
                """
                DELETE FROM messages
                WHERE project_id = ?
                  AND id NOT IN (
                    SELECT id FROM messages WHERE project_id = ? ORDER BY id DESC LIMIT ?
                  )
                """,
                (project_id, project_id, MAX_KEPT),
            )
            self._conn.commit()

    def insert_many(self, project_id: str, rows: list[dict[str, Any]]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT INTO messages(project_id, at, payload) VALUES(?, ?, ?)",
                [
                    (project_id, float(row.get("at") or 0), json.dumps(row, ensure_ascii=False))
                    for row in rows
                ],
            )
            self._conn.commit()

    def clear(self, project_id: str) -> int:
        with self._lock:
            count = self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE project_id = ?", (project_id,)
            ).fetchone()[0]
            self._conn.execute("DELETE FROM messages WHERE project_id = ?", (project_id,))
            self._conn.commit()
        return int(count)

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT project_id, COUNT(*) FROM messages GROUP BY project_id"
            ).fetchall()
        return {str(pid): int(count) for pid, count in rows}
