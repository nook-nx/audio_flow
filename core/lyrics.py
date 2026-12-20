"""写词节点：把一句诉求变成一版能唱的词，落进这首歌的 brief 与目录键。

它是真的活：走一条 job，进度会出现在气泡里；写完 brief.json 变了，
下游节点统一标 stale，界面上不会拿旧音轨冒充新词。
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from audio_agent.config import deepseek_config
from audio_agent.errors import AgentError

from .domain import JobCancelled

PROMPT = Path(__file__).with_name("prompts") / "lyrics.md"
MAX_CHARS = 1500
# 段落标签行：[Verse 1] / [Chorus] / 【副歌】 / Pre-Chorus 2 …（整行只有标签才算）
SECTION = re.compile(
    r"^[\[【(（]?\s*(intro|verse|pre[- ]?chorus|chorus|post[- ]?chorus|bridge|outro|hook|interlude"
    r"|前奏|主歌|预副歌|副歌|桥段|间奏|尾奏)\s*([0-9０-９一二三四五六七八九十]*)\s*[\]】)）]?\s*[：:]?\s*$",
    re.I,
)
_SECTION_NAMES = {
    "intro": "Intro", "verse": "Verse", "prechorus": "Pre-Chorus", "pre-chorus": "Pre-Chorus",
    "pre chorus": "Pre-Chorus", "chorus": "Chorus", "postchorus": "Post-Chorus",
    "post-chorus": "Post-Chorus", "bridge": "Bridge", "outro": "Outro", "hook": "Hook",
    "interlude": "Interlude", "前奏": "Intro", "主歌": "Verse", "预副歌": "Pre-Chorus",
    "副歌": "Chorus", "桥段": "Bridge", "间奏": "Interlude", "尾奏": "Outro",
}
_CN_DIGITS = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6",
              "七": "7", "八": "8", "九": "9", "十": "10"}
# 标签和词挤在同一行：[Verse 1] 那天的路灯… / 【副歌】后来…
_INLINE_TAG = re.compile(r"^\s*([\[【(（][^\]】)）]{1,24}[\]】)）])\s*[：:]?\s*(.+)$")


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise AgentError("写词需要 requests") from exc
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except Exception as exc:
        raise AgentError(f"连不上写词模型：{type(exc).__name__}") from exc
    if response.status_code != 200:
        raise AgentError(f"写词模型返回 HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise AgentError("写词模型返回体不是合法 JSON") from None


def _json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw[match.start():])
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    raise AgentError("写词模型没有按格式回 JSON")


def _section_label(line: str) -> str:
    """认得出的段落标签 → 规范化成 [Verse 1] / [Chorus] / [Pre-Chorus]；不是标签返回空串。"""
    match = SECTION.match(str(line or "").strip().strip("*").strip())
    if not match:
        return ""
    raw = re.sub(r"\s+", "", match.group(1)).lower()
    name = _SECTION_NAMES.get(raw)
    if not name:
        return ""
    num = "".join(_CN_DIGITS.get(ch, ch) for ch in (match.group(2) or "").strip())
    return f"[{name}{(' ' + num) if num else ''}]"


def _clean_line(raw: str) -> str:
    line = raw.strip().strip("“”\"'").strip()
    line = line.replace("**", "").strip()
    line = re.sub(r"^\s*(?:\d+[.、)]|[-—–])\s*", "", line)
    return line.strip()


def _clean_lyrics(text: str) -> str:
    """整理成能唱、带结构的词：一行一句；段落标签（[Verse 1]/[Chorus]…）保留并规范化、
    一行一个；去掉序号和解释句（句尾带冒号的）。结构是作品的一部分，不能吃。"""
    rows: list[str] = []
    for raw in str(text or "").replace("\\n", "\n").splitlines():
        line = raw.strip().strip("“”\"'")
        if not line.strip():
            continue
        tag = _section_label(line)
        if tag:
            if not rows or rows[-1] != tag:
                rows.append(tag)
            continue
        inline = _INLINE_TAG.match(line)
        if inline:
            tag = _section_label(inline.group(1))
            if tag:
                if not rows or rows[-1] != tag:
                    rows.append(tag)
                rest = _clean_line(inline.group(2))
                if rest and not rest.endswith(("：", ":")):
                    rows.append(rest)
                continue
        line = _clean_line(line)
        if not line or line.endswith(("：", ":")):
            continue
        rows.append(line)
    # 按行截断：宁可少收一段，也别把一行/一个标签切一半
    out: list[str] = []
    total = 0
    for row in rows:
        if out and total + len(row) + 1 > MAX_CHARS:
            break
        out.append(row)
        total += len(row) + 1
    return "\n".join(out)


def compose(*, prompt: str, title: str = "", style: str = "", bpm: int = 96,
            existing: str = "") -> dict[str, Any]:
    """调一次对话模型出词。返回 {"title", "lyrics"}。"""
    config = deepseek_config(required=True)
    assert config is not None
    system = PROMPT.read_text(encoding="utf-8").strip()
    ask = [f"歌名：{title or '没定，你起一个'}"]
    if style:
        ask.append(f"风格：{style}")
    if bpm:
        ask.append(f"速度：{bpm} 拍")
    if existing.strip():
        ask.append(f"现有的词：\n{existing.strip()}")
        ask.append(f"要改的地方：{prompt or '整首收紧一遍'}")
    else:
        ask.append(f"要写的东西：{prompt or '写一首能唱的短歌'}")
    payload: dict[str, Any] | None = None
    last: AgentError | None = None
    for attempt in range(2):
        try:
            data = _post(
                config.base_url.rstrip("/") + "/chat/completions",
                {
                    "model": config.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": "\n".join(ask)},
                    ],
                    "temperature": 0.9,
                    "max_tokens": 1200,
                    "thinking": {"type": "disabled"},
                    "response_format": {"type": "json_object"},
                },
                {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
                config.timeout,
            )
            choices = data.get("choices") or []
            if not choices:
                raise AgentError("写词模型返回 choices 为空")
            payload = None
            content = str(((choices[0] or {}).get("message") or {}).get("content") or "")
            try:
                payload = _json_object(content)
            except AgentError:
                # 有的供应商会忽略 json_object，直接给词。三行以上就当词收下。
                if len(_clean_lyrics(content).splitlines()) >= 3:
                    payload = {"lyrics": content}
                else:
                    raise
            break
        except AgentError as exc:
            last = exc
            if attempt == 0:
                continue
    if payload is None:
        raise last or AgentError("写词模型没有给出结果")
    lyrics = _clean_lyrics(str(payload.get("lyrics") or ""))
    if not lyrics.strip():
        raise AgentError("写词模型给了一版空词")
    return {"title": str(payload.get("title") or title or "").strip()[:16], "lyrics": lyrics}


def _estimate(lyrics: str, bpm: int) -> float:
    """跟引擎同一口径的粗估：96 拍下每秒约 1.27 个字，只用来占位。"""
    chars = len(re.sub(r"\s+", "", lyrics or ""))
    return round(chars * 1.27 * 60.0 / max(1, int(bpm)), 1) if chars else 0.0


def _stale_downstream(folder: Path, store) -> None:
    path = folder / "nodes.json"
    row = store.read_json(path, {}) or {}
    nodes = row.get("nodes") or {}
    moved = False
    for name in ("codes", "render", "review", "master"):
        item = nodes.get(name)
        if isinstance(item, dict) and item.get("status") not in {None, "", "pending", "stale"}:
            item["status"] = "stale"
            moved = True
    if moved:
        store.write_json(path, row)


def save(folder: Path, *, title: str, lyrics: str, style: str, bpm: int,
         store, intent: str = "", target_voice: str = "") -> dict[str, Any]:
    """把词落进 brief.json 与 dirkey.json；老 brief 的其它字段原样保留。"""
    brief = store.read_json(folder / "brief.json", {}) or {}
    singable = lyrics.strip()
    payload = {
        **brief,
        "intent": brief.get("intent") or intent or title or "民谣",
        "title": title or brief.get("title") or "新歌",
        "lyrics": lyrics,
        "singable": singable,
        "sections": brief.get("sections") or [],
        "style": str(style or brief.get("style") or "").strip(),
        "bpm": int(bpm or brief.get("bpm") or 96),
        "duration": brief.get("duration") or _estimate(singable, int(bpm or 96)),
        "target_voice": str(target_voice or brief.get("target_voice") or ""),
        "engine": brief.get("engine") or "ace-step-1.5",
    }
    store.write_json(folder / "brief.json", payload)
    store.write_json(folder / "dirkey.json", {
        "intent": payload["intent"], "lyrics": lyrics,
    })
    _stale_downstream(folder, store)
    return payload


def run(job, store, report) -> dict[str, Any]:
    """队列里的一条写词任务。report 只报阶段名，话由结果来说。"""
    folder = store.song_dir(job.song_id)
    brief = store.read_json(folder / "brief.json", {}) or {}
    song = store.get_song(job.song_id)
    title = (song.title if song and song.title else brief.get("title") or "").strip()
    params = dict(job.params or {})
    report("lyrics")
    cancel = getattr(job, "cancel_event", None)
    if cancel is not None and cancel.is_set():
        raise JobCancelled("用户中断")

    # 文案模型是一次阻塞的 HTTP 调用（几十秒），把它放旁路线程等；
    # 用户按「中断」就立刻抛 JobCancelled 收工，不等那次请求自己回来（结果作废，不落盘）。
    box: dict[str, Any] = {}

    def _work() -> None:
        try:
            box["out"] = compose(
                prompt=str(params.get("prompt") or ""),
                title=title,
                style=str(brief.get("style") or params.get("style") or ""),
                bpm=int(brief.get("bpm") or params.get("bpm") or 96),
                existing=str(brief.get("lyrics") or params.get("existing") or ""),
            )
        except BaseException as exc:  # noqa: BLE001 - 旁路线程的异常要带回主线程
            box["err"] = exc

    worker = threading.Thread(target=_work, name="af-lyrics-write", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(timeout=0.2)
        if cancel is not None and cancel.is_set():
            raise JobCancelled("用户中断")
    if cancel is not None and cancel.is_set():
        raise JobCancelled("用户中断")  # 刚写完就被中断：不落盘
    if "err" in box:
        raise box["err"]
    out = box["out"]
    final_title = out["title"] or title or "新歌"
    save(folder, title=final_title, lyrics=out["lyrics"],
         style=str(brief.get("style") or params.get("style") or ""),
         bpm=int(brief.get("bpm") or params.get("bpm") or 96),
         store=store, intent=str(brief.get("intent") or final_title),
         target_voice=str(brief.get("target_voice") or ""))
    if song is not None and final_title and song.title != final_title:
        song.title = final_title
        store.save_song(song)
    lines = [row for row in out["lyrics"].splitlines() if row.strip()]
    return {"title": final_title, "lyrics": out["lyrics"], "lines": len(lines)}

