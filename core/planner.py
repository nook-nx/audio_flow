"""一句话 → plan。真正的规则都在 core/dialog.py，这里只留调用口。"""
from __future__ import annotations

from typing import Any

from . import dialog


def plan_text(text: str, store, project_id: str = "", song_id: str = "") -> dict[str, Any]:
    return dialog.parse(text, store, project_id, song_id)
