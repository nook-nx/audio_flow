"""对话层：模型只出结构化 plan，话由结果来说。

这是“没跑却说在跑”的根治点——气泡里的“开工了/出完了”只能来自 job。
具体规则与话术都在 core/dialog.py，本文件保留模型那条解析通道。
"""
from __future__ import annotations

import json
import re
from typing import Any

from . import dialog

INTENTS = dialog.INTENTS

# 参数白名单：模型不许往 brief 里塞任意字段。
BRIEF_FIELDS = {
    "bpm", "key", "style", "instrument", "mood", "vocal", "duration",
    "target_voice", "title", "lyrics",
}
TUNE_NODES = {"brief", "codes", "render", "review", "master"}

# 没有 job 兜底时不允许出现的断言。
CLAIMS = re.compile(r"(从头开始|已开工|开工了|词改好了|整版重唱|出完放这条下面|母带在跑|已经排到第)")


def parse_plan(raw: str, store, project_id: str = "", song_id: str = "") -> dict[str, Any]:
    """把模型输出解析成可执行 plan。不合法就退回 chat，绝不放行半截命令。"""
    data: dict[str, Any] = {}
    text = (raw or "").strip()
    if text:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                data = {}

    intent = str(data.get("intent") or "").strip()
    if intent not in INTENTS:
        return {"intent": "chat", "reason": "plan 不是合法 JSON 或 intent 不认识", "raw": text}

    plan: dict[str, Any] = {
        "intent": intent,
        "project_id": str(data.get("project_id") or project_id or ""),
        "song_id": str(data.get("song_id") or song_id or ""),
        "params": {},
        "ask": "",
        "options": [],
        "blocked": "",
        "note": "",
    }

    if plan["project_id"] and not store.get_project(plan["project_id"]):
        plan["project_id"] = project_id
    project = store.get_project(plan["project_id"]) if plan["project_id"] else None
    if project and not plan["song_id"]:
        plan["song_id"] = project.current_song

    if intent == "create_song":
        params = data.get("params") or {}
        plan["params"] = {k: v for k, v in params.items() if k in BRIEF_FIELDS}
        if not plan["project_id"]:
            plan["intent"] = "chat"
            plan["note"] = "没有工程可落，先建工程"
    elif intent == "tune":
        params = data.get("params") or {}
        node = str(params.get("node") or "brief")
        if node not in TUNE_NODES:
            node = "brief"
        plan["params"] = {
            "node": node,
            "params": {k: v for k, v in (params.get("params") or params).items()
                       if k in BRIEF_FIELDS or k in {"target_lufs", "stems",
                                                      "deess_db", "deess_hz"}},
            "force": bool(params.get("force", False)),
        }
        if not plan["song_id"]:
            plan["intent"] = "chat"
            plan["note"] = "没有歌可以改，先写一首"
    elif intent == "master":
        plan["params"] = {"node": "master"}
    return plan


def strip_claims(text: str) -> str:
    """模型爱写的“已开工/出完了”没有 job 支撑，按句剥掉。

    只删有问题的句子，**其余原样保留**——原来的实现把整段按句号和换行拆开再用「。」拼回去，
    歌词的换行、空行、[Verse]/[Chorus] 段落标签全被压成一坨（回复里看起来就没有结构了）。
    """
    if not text:
        return ""
    parts = re.split(r"([。！？\n]+)", text)
    kept: list[str] = []
    has_text = False
    for index in range(0, len(parts), 2):
        sentence = parts[index] or ""
        sep = parts[index + 1] if index + 1 < len(parts) else ""
        if sentence.strip() and CLAIMS.search(sentence):
            # 整句删掉（连同它后面那个句号/问号），不重新拼句读
            continue
        kept.append(sentence)
        kept.append(sep)
        if sentence.strip():
            has_text = True
    result = "".join(kept)
    result = re.sub(r"[ \t]+\n", "\n", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = re.sub(r"^[。！？\s]+", "", result).strip()
    if not has_text or not result:
        return "我在听。"
    return result


def render_reply(plan: dict[str, Any], job: Any = None, store=None,
                 snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """气泡里的话 + 这条回复挂什么，全由 job 与实况决定。"""
    return dialog.render(plan, job, store, snapshot)
