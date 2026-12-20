"""纯聊天：只说话，不动机器。

聊天不该被协议挤成一句「没派活」。这里用对话模型回一句像人说的话，
但结构上不给它工具——它想开工也没地方开。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from audio_agent import guard
from audio_agent.config import deepseek_config
from audio_agent.errors import AgentError

PROMPT = Path(__file__).with_name("prompts") / "chat.md"

# 自证清白的句子：无论模型怎么写，说出去都像在跟人划清责任。
SELF_EVIDENT = re.compile(r"没[有]?派活|只是(?:在)?聊|没有任务|没[有]?安排任务|不需要干活|不是任务")

HISTORY_ROWS = 8


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise AgentError("会话层需要 requests") from exc
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except Exception as exc:
        raise AgentError(f"连不上对话模型：{type(exc).__name__}") from exc
    if response.status_code != 200:
        raise AgentError(f"对话模型返回 HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise AgentError("对话模型返回体不是合法 JSON") from None


def _context(store, project, song_id: str = "") -> str:
    """背景只给事实：几首、每首几版、什么速度、有没有词。不替模型判断好坏。"""
    if project is None:
        return ""
    rows = []
    for sid in project.songs:
        state = store.song_state(sid)
        brief = store.read_json(store.song_dir(sid) / "brief.json", {}) or {}
        bits = [f"《{state['title']}》"]
        if state["versions"]:
            bits.append(f"{state['versions']} 版")
        if brief.get("bpm"):
            bits.append(f"{brief['bpm']} 拍")
        if brief.get("style"):
            bits.append(str(brief["style"])[:20])
        if not str(brief.get("lyrics") or "").strip():
            # 判据只能是 brief.lyrics：dirkey.json 建歌时就写了，
            # 拿它的存在与否当"有没有词"，会让每首歌都显示成已经有了。
            bits.append("还没有词")
        rows.append("，".join(bits))
    head = f"工程《{project.title}》里："
    current = ""
    if song_id:
        for sid in project.songs:
            if sid == song_id:
                current = f"人现在看着《{store.song_state(sid)['title']}》。"
    return head + "；".join(rows) + "。" + current


def _clean(text: str) -> str:
    """按句剔掉自证清白 / 推诿 / 评价用户 / 空答应的半句；留不下就退回一句短的。"""
    pieces = [piece.strip() for piece in re.split(r"[。！？\n]", text or "") if piece.strip()]
    kept = [piece for piece in pieces if not SELF_EVIDENT.search(piece)]
    cleaned = "。".join(kept) + "。" if kept else "我在听。"
    return guard.redact(cleaned, fallback="我在听。")


def say(text: str, *, store, project, song_id: str = "",
        history: list[dict[str, str]] | None = None) -> str:
    """回一句人话。失败抛 AgentError，由调用方决定怎么兜。"""
    config = deepseek_config(required=True)
    assert config is not None
    system = PROMPT.read_text(encoding="utf-8").strip()
    context = _context(store, project, song_id)
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if context:
        messages.append({"role": "system", "content": f"当前工程：{context}"})
    for row in (history or [])[-HISTORY_ROWS:]:
        role = str(row.get("role") or "")
        content = str(row.get("text") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": text})

    data = _post(
        config.base_url.rstrip("/") + "/chat/completions",
        {
            "model": config.model,
            "messages": messages,
            "temperature": 0.85,
            "max_tokens": 500,
        },
        {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
        config.timeout,
    )
    choices = data.get("choices") or []
    if not choices:
        raise AgentError("对话模型返回 choices 为空")
    said = str(((choices[0] or {}).get("message") or {}).get("content") or "").strip()
    if not said:
        raise AgentError("聊天模型没有给出回复")
    return _clean(said)
