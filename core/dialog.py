"""对话协议：一句话怎么变成一次动作，回复怎么只说真事。

四条硬规矩（其余都是细节）：
1. 一句话只派一个 job，多说的那半句要明确告诉用户“没派”。
2. 派活前先过槽位：缺什么只问一个最关键的问题，不猜、不默认开工。
3. 回复里每个“在跑 / 排在第几 / 出来了 / 没跑成”都必须能对上 job 或文件。
4. 指代（这首 / 它 / 刚才那版）按会话焦点解析；焦点不唯一就问是哪首。

动作集：写一首、写词、改一版、出整版、出母带、问状态、问队列、撤掉、重试。
其它一律算聊——聊就好好聊，不许回一句「没派活」。
"""
from __future__ import annotations

import re
import time
from typing import Any

INTENTS = {"create_song", "write_lyrics", "tune", "master", "start",
           "status", "queue", "cancel", "lyrics", "ack", "retry", "requeue", "chat"}

# ── 词表 ────────────────────────────────────────────────
NEW_SONG = re.compile(r"(写|做|来|整)\s*一?\s*首|再来一首|另一首|换个题目")
WRITE_LYRICS = re.compile(
    r"写.{0,4}词|出.{0,2}歌词|出.{0,2}个词|来.{0,2}段词|来.{0,2}个词|写一版词|"
    r"重写.{0,4}词|换一版词|改.{0,2}词|词改|作词|润色.{0,4}词|"
    # 「歌词再改一版 / 歌词重写一版 / 把歌词再改一版」：说的是改词，不是 tune(brief) 重出整曲
    r"歌词.{0,4}(?:改|换|重写)(?!好了)"
)
START = re.compile(r"开唱|开录|开工|出整版|做整版|跑一版|唱一版|开始做|开始唱|出这一版")
TUNE = re.compile(r"改|调|换|升|降|重出|重唱|重做|再来一版|再来一遍|快一点|慢一点")
TUNE_STRONG = TUNE
WEAK_ADD = re.compile(r"加|去掉|拿掉|减")
ELEMENT = re.compile(r"吉他|钢琴|鼓|贝斯|弦乐|和声|人声|混响|低频|高频|鼓点|前奏|尾奏|编曲")
DEMO = re.compile(r"小样|demo|试听版|短版|片段|先听一?段|来一?段|出.{0,3}旋律|先.{0,3}旋律")
ACCOMP = re.compile(r"伴奏|去掉人声|不要人声|纯音乐|instrumental|卡拉")
DURATION = re.compile(r"(\d{1,3})\s*(?:秒|s\b|sec)|半分钟|一分钟|1\s*分钟|两分钟|2\s*分钟")
MASTER = re.compile(r"母带|导出|成品拿来")
STATUS = re.compile(r"到哪|进度|在跑|跑到|跑完|多久|卡住|卡了|死了|怎么样|什么情况|好了没|出来没")
QUEUE = re.compile(r"排队|队列|排着?|几首|第几位|排第")
CANCEL = re.compile(r"算了|取消|别跑|别做了|别弄了|停下|不做了|撤销|撤了|先不")
# 取消词后面直接跟的任务指代：只有这种情况才算“撤掉某一条”。
CANCEL_REF = re.compile(
    r"刚才那?(条|首|版)|之前那?(条|首|版)|那条|那首|这一版|这版|这一首|这首|"
    r"上一首|刚才那版|它|当前这首|队列里那?首|排队那条"
)
ACK = re.compile(r"^(发一段词|我发词|我发你|我贴你|等着|等下|稍等|好|行|可以)[。！!]?$")
RETRY = re.compile(r"再试一次|重试|重跑一次|再跑一次")
REQUEUE = re.compile(r"排到后面|排上|加上|加进去")
LYRICS_CMD = re.compile(r"词|歌词")

# 承接上一个动作的短命令：人一句「出吧 / 你来 / 继续」就是让上一件事接着跑。
CONTINUE = re.compile(
    r"出吧|出来吧|你来|做吧|干吧|开始吧|直接来|继续|接着来|接着出|接着干|"
    r"跑吧|上吧|开吧|走起|出一版吧|跑一版吧|来吧"
)
# 评价用户 / 催促的元话语：回执只讲事实，这些半句不进回复。
META_NOISE = re.compile(
    r"你话真多|话真多|你话多|话这么多|话痨|别催|催什么|催得|啰嗦|"
    r"你先别催|急什么"
)
# 齿音类微调：没给数值时取默认，不反问。
DEESS = re.compile(r"齿音|嘶音|刺耳")
# 推诿 / 评价用户 / 空答应类禁语的识别与裁剪统一在 audio_agent.guard.redact 里。

# 上一次动作名 → 内核 intent。
_LAST_TO_INTENT = {
    "start": "start", "demo": "demo", "stems": "stems",
    "master": "master", "tune": "tune",
    "lyrics": "write_lyrics", "write_lyrics": "write_lyrics",
}

STYLE_WORDS = {
    "民谣": "民谣", "钢琴": "钢琴", "吉他": "木吉他", "城市": "城市民谣",
    "轻快": "轻快", "温暖": "温暖", "摇滚": "摇滚", "电子": "电子", "爵士": "爵士",
    "女声": "女声", "男声": "男声", "气声": "气声", "低语": "低语",
}
BPM = re.compile(r"(?:bpm|速度|拍)[^\d]{0,6}(\d{2,3})|(\d{2,3})\s*(?:bpm|拍)", re.I)
FOCUS = re.compile(r"这首|这一首|它|刚才那?首|上一首|这版|刚才那?版|当前这首")

STAGE = {"brief": "写旋律", "codes": "出旋律", "render": "演唱渲染",
         "review": "试听评审", "master": "母带", "produce": "换一版",
         "lyrics": "写词", "start": "出整版", "demo": "出小样", "stems": "拆伴奏"}
ACTION = {"start": "出整版", "tune": "重出一版", "master": "出母带",
          "produce": "换一版", "lyrics": "写词", "demo": "出小样", "stems": "出伴奏"}


def action_name(raw: str) -> str:
    key = str(raw or "")
    return ACTION.get(key) or STAGE.get(key) or key or "这件事"


def stage_name(raw: str) -> str:
    key = str(raw or "")
    if key.startswith("tune:"):
        return f"重出 · {STAGE.get(key[5:], '这一版')}"
    return STAGE.get(key, key or "排队中")


def _deess_label(job_params: dict) -> str:
    """从 tune job 的实参里还原齿音默认档文案；watcher 补消息时 plan 不带 defaults。"""
    inner = job_params.get("params") if isinstance(job_params, dict) else None
    if not isinstance(inner, dict):
        return ""
    db, hz = inner.get("deess_db"), inner.get("deess_hz")
    if db is None or hz is None:
        return ""
    try:
        hz_i, db_f = int(hz), abs(float(db))
        return f"齿音按 {hz_i // 1000}.{hz_i % 1000 // 100} kHz 削减 {db_f:g} dB"
    except (TypeError, ValueError):
        return ""


def _bpm(text: str) -> int | None:
    match = BPM.search(text)
    if not match:
        return None
    try:
        number = int(match.group(1) or match.group(2))
    except Exception:
        return None
    return number if 50 <= number <= 200 else None


def _seconds(raw: str) -> int:
    """一句里的时长：30 秒 / 半分钟 / 一分钟。没有就 0，由调用方决定默认值。"""
    match = DURATION.search(raw)
    if not match:
        return 0
    word = match.group(0).replace(" ", "")
    if "半分钟" in word:
        return 30
    # 只有"分钟"才走词首数字的特例；"20 秒 / 2 秒"这类必须按实数取，
    # 否则 20 秒会被当成"两分钟"。
    if "分钟" in word:
        if word.startswith("两") or word.startswith("2"):
            return 120
        if word.startswith("一") or word.startswith("1"):
            return 60
    try:
        return max(10, min(300, int(match.group(1))))
    except (TypeError, ValueError):
        return 0


def opt(label: str, say: str = "") -> dict[str, str]:
    """一个可点的回答：label 是按钮，say 是点下去实际发出的那句话。"""
    return {"label": label, "say": say or label}


def _norm_options(rows: list[Any] | None) -> list[dict[str, str]]:
    out_rows = []
    for row in rows or []:
        out_rows.append(row if isinstance(row, dict) else opt(str(row)))
    return out_rows


def _songs(project, store) -> list[dict[str, str]]:
    rows = []
    for sid in (project.songs if project else []):
        meta = store.get_song(sid)
        title = (meta.title if meta and meta.title else store.song_title(sid)) or "未命名"
        rows.append({"id": sid, "title": title})
    return rows


def _match_by_name(text: str, project, store) -> str:
    """用户点了歌名，就按歌名走；《》里的名字优先精确匹配。"""
    rows = _songs(project, store)
    for name in re.findall(r"《([^》]{1,20})》", text):
        for row in rows:
            if row["title"] == name:
                return row["id"]
    hits = []
    for row in rows:
        title = row["title"].strip()
        if len(title) >= 2 and title in text:
            hits.append((len(title), row["id"]))
        elif len(text) >= 2 and text.strip("，。 ") == title:
            hits.append((len(title), row["id"]))
    if not hits:
        return ""
    hits.sort()
    return hits[-1][1]


def resolve_song(text: str, project, store, selected: str = "") -> tuple[str, str]:
    """返回 (song_id, 需要追问时的候选列表说明)。

    优先级：点名 > 页面上选中的 > 焦点 > 工程只有一首。
    指代不清就返回空，让上层问一句——绝不默认拿“当前那首”顶包。
    """
    if project is None:
        return "", ""
    named = _match_by_name(text, project, store)
    if named:
        return named, ""
    if selected and selected in project.songs:
        return selected, ""
    # 没有点名也没选中：会话焦点接住“这首/它/再来一版”，不需要用户每次重复歌名
    focus = getattr(project, "focus_song", "")
    if focus and focus in project.songs:
        return focus, ""
    titles = _songs(project, store)
    if len(titles) == 1:
        return titles[0]["id"], ""
    return "", "、".join(f"《{row['title']}》" for row in titles[:3])


ORDINAL = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
           "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10": 10}


def _explicit_target(raw: str, project, store) -> str:
    """只认用户明确点到的：书名号里的名字，或“第二首”。"""
    named = _match_by_name(raw, project, store)
    if named:
        return named
    match = re.search(r"第\s*([一二三四五六七八九十\d]{1,2})\s*首", raw)
    if match:
        index = ORDINAL.get(match.group(1), 0)
        if index and index <= len(project.songs):
            return project.songs[index - 1]
    return ""


_ID_FRAGMENT = re.compile(r"^[0-9a-f]{6,24}$")


def _title_of(sid: str, store) -> str:
    """真实标题：song.json → brief.json → song_title；取不到返回空，绝不给 id 片段。"""
    if not sid:
        return ""
    meta = store.get_song(sid)
    brief = store.read_json(store.song_dir(sid) / "brief.json", {}) or {}
    candidates: list[str] = []
    if meta and meta.title:
        candidates.append(str(meta.title))
    if brief.get("title"):
        candidates.append(str(brief["title"]))
    candidates.append(store.song_title(sid))
    for title in candidates:
        title = title.strip()
        if not title:
            continue
        if _ID_FRAGMENT.match(title):
            continue
        if title == sid or title.startswith(sid[:8]):
            continue
        return title
    return ""


def _has_work(sid: str, store) -> bool:
    return bool(sid) and (store.song_dir(sid) / "dirkey.json").exists()


def _second_act(raw: str) -> str:
    """一句话里带了第二件事：协议只执行第一件，剩下那件必须回一句“没派”。"""
    parts = re.split(r"[，,；;]\s*(?:然后|再|顺便|同时)", raw, maxsplit=1)
    if len(parts) == 2 and (NEW_SONG.search(parts[1]) or TUNE.search(parts[1]) or MASTER.search(parts[1]) or BPM.search(parts[1])):
        return "后面那件等这一版出来再说。"
    return ""


def _is_cancel(raw: str) -> bool:
    """取消词只有两种情况算 cancel：独立成句，或后面直接跟任务指代。
    转折到别的话题、提问、请求（「算了先聊…」「算了，混响给多少」）一律落 chat。"""
    if not CANCEL.search(raw):
        return False
    if re.search(r"改成|调到", raw):
        return False
    leftover = CANCEL.sub("", raw)
    leftover = re.sub(r"[，,。！!？?：:、\s~～]", "", leftover)
    if not leftover:
        return True
    return bool(CANCEL_REF.search(raw))


# 待贴词槽位：像寒暄/打招呼的短句，不能被当成歌词收走。
LYRIC_GREETING = re.compile(
    r"^(你好|您好|嗨|哈喽|喂|在吗|在不在|大家好|怎么样|还好吗|最近怎样|你好呀|在不在吗)[？?！!。\s]*$"
)


def _looks_like_lyrics(text: str) -> bool:
    """像一段词：至少两行；或单行足够长且不是问句/感叹。"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        return True
    stripped = text.strip()
    if len(stripped) >= 20 and not stripped.endswith(("？", "?", "！", "!")):
        return True
    return False


def _strip_meta(raw: str) -> str:
    """剥掉评价 / 催促的元话语和标点，剩下真正的指令。"""
    text = META_NOISE.sub("", str(raw or ""))
    return re.sub(r"[，,。！!？?~～\s]+", "", text)


def _is_short_followup(raw: str) -> bool:
    """承接命令必须是短句：剥掉元话语后只剩命令词，不带新实体。"""
    if len(_strip_meta(raw)) > 12:
        return False
    if NEW_SONG.search(raw) or WRITE_LYRICS.search(raw) or MASTER.search(raw):
        return False
    return True


def _fallback_action(project, target: str, store, raw: str) -> tuple[str, dict[str, Any]]:
    """没有上一个动作可沿用时，按工程现状推一个合理动作：有词出整版，没词先小样。"""
    if not target:
        return "create_song", {"title": "", "lyrics": ""}
    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
    lyrics = str(brief.get("lyrics") or "")
    if lyrics.strip():
        return "start", {"lyrics": lyrics, "title": brief.get("title") or "",
                          "style": str(brief.get("style") or ""),
                          "bpm": int(brief.get("bpm") or 96),
                          "target_voice": brief.get("target_voice") or ""}
    return "demo", {"duration": 30, "prompt": _strip_meta(raw) or raw,
                    "title": brief.get("title") or "",
                    "style": str(brief.get("style") or ""),
                    "bpm": int(brief.get("bpm") or 96), "lyrics": lyrics}


def _continuation_params(intent: str, target: str, last_params: dict[str, Any],
                         store, raw: str) -> dict[str, Any]:
    """承接动作的参数：优先沿用 last_params，缺的从 brief / 预设补齐，不问用户要。"""
    clean = _strip_meta(raw) or raw
    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {} if target else {}
    if intent == "start":
        return {"lyrics": str(brief.get("lyrics") or last_params.get("lyrics") or ""),
                "title": brief.get("title") or last_params.get("title") or "",
                "style": str(brief.get("style") or last_params.get("style") or ""),
                "bpm": int(brief.get("bpm") or last_params.get("bpm") or 96),
                "target_voice": brief.get("target_voice") or ""}
    if intent == "demo":
        return {"duration": int(last_params.get("duration") or 30), "prompt": clean,
                "title": brief.get("title") or "", "style": str(brief.get("style") or ""),
                "bpm": int(brief.get("bpm") or 96), "lyrics": str(brief.get("lyrics") or "")}
    if intent == "stems":
        return {"audio": str(store.song_state(target).get("render") or "")}
    if intent == "master":
        return {"node": "master"}
    if intent == "write_lyrics":
        return {"prompt": clean, "title": "", "style": str(brief.get("style") or ""),
                "bpm": int(brief.get("bpm") or 96), "existing": str(brief.get("lyrics") or "")}
    if intent == "create_song":
        return dict(last_params) or {"title": "", "lyrics": ""}
    return dict(last_params) or {"node": "render", "params": {"seed": 20261128}, "force": False}


def _continuation_gate(intent: str, target: str, store) -> str:
    """承接动作过闸口：缺产物就换一个能做的动作，不反问、不顶包。返回替换后的 intent。"""
    if not target:
        return "create_song"
    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
    lyrics = str(brief.get("lyrics") or "").strip()
    if intent == "start" and not lyrics:
        return "write_lyrics"
    if intent == "stems" and not str(store.song_state(target).get("render") or ""):
        return "demo" if not lyrics else "start"
    if intent == "master" and store.song_nodes(target).get("render") != "approved":
        return "tune" if lyrics else "demo"
    if intent == "tune" and not _has_work(target, store):
        return "start" if lyrics else "demo"
    return intent


def parse(text: str, store, project_id: str = "", song_id: str = "") -> dict[str, Any]:
    """一句话 → plan。plan 里 ask / blocked 有值就代表这次不派活。"""
    raw = (text or "").strip()
    project = store.get_project(project_id) if project_id else None
    plan: dict[str, Any] = {
        "intent": "chat", "project_id": project_id, "song_id": "",
        "params": {}, "ask": "", "options": [], "blocked": "", "note": "",
        "pending": {}, "clear_pending": False,
    }
    if not raw:
        plan.update(ask="说一句想写什么。", options=[])
        return plan

    plan["note"] = _second_act(raw)

    # 1) 撤掉：先于一切，避免“算了”被当成调参
    if _is_cancel(raw):
        plan["intent"] = "cancel"
        return plan

    # 2) 重试 / 排到后面：给失败和被在跑的挡住的那句话两个出口
    if RETRY.search(raw):
        plan["intent"] = "retry"
        return plan
    if REQUEUE.search(raw):
        plan["intent"] = "requeue"
        return plan

    # 3) 问状态 / 问队列：不打 job，读实况回答
    if STATUS.search(raw) and not TUNE.search(raw):
        plan["intent"] = "status"
        target, _ = resolve_song(raw, project, store, song_id)
        plan["song_id"] = target
        return plan
    if QUEUE.search(raw) and not NEW_SONG.search(raw) and not TUNE.search(raw):
        plan["intent"] = "queue"
        return plan

    # 4) 接上一句：我还在等你回答（歌名 / 词）
    pending = dict(getattr(project, "pending", {}) or {}) if project is not None else {}
    if pending and (time.time() - float(getattr(project, "pending_at", 0) or 0) < 900):
        kind = str(pending.get("kind") or "")
        if kind == "target":
            target = _explicit_target(raw, project, store)
            if target:
                intent = str(pending.get("intent") or "tune")
                stored = dict(pending.get("params") or {})
                plan.update(intent=intent, song_id=target, clear_pending=True)
                if intent == "write_lyrics":
                    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
                    plan["params"] = {
                        "prompt": str(stored.get("prompt") or ""),
                        "title": "",
                        "style": str(brief.get("style") or ""),
                        "bpm": int(brief.get("bpm") or 96),
                        "existing": str(brief.get("lyrics") or ""),
                    }
                    return plan
                if intent == "start":
                    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
                    lyrics = str(brief.get("lyrics") or "")
                    if not lyrics.strip():
                        plan.update(blocked=f"《{_title_of(target, store)}》还没有词，开不了唱。",
                                    options=[opt("写一段词", "给这首写一段词")])
                    else:
                        plan["params"] = {"lyrics": lyrics, "title": brief.get("title") or "",
                                          "style": brief.get("style") or "",
                                          "bpm": int(brief.get("bpm") or 96)}
                    return plan
                if intent == "demo":
                    brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
                    plan["params"] = {
                        "duration": int(stored.get("duration") or 30),
                        "prompt": str(stored.get("prompt") or ""),
                        "title": brief.get("title") or _title_of(target, store),
                        "style": str(brief.get("style") or ""),
                        "bpm": int(brief.get("bpm") or 96),
                        "lyrics": str(brief.get("lyrics") or ""),
                    }
                    return plan
                if intent == "stems":
                    audio = str(store.song_state(target).get("render") or "")
                    if not audio:
                        plan.update(blocked=f"《{_title_of(target, store)}》还没有出过一版，拆不出伴奏。",
                                    options=[opt("出整版", "出整版")])
                    else:
                        plan["params"] = {"audio": audio}
                    return plan
                if intent == "master":
                    if store.song_nodes(target).get("render") != "approved":
                        plan.update(blocked=f"《{_title_of(target, store)}》还没渲染完，出不了母带。",
                                    options=[opt("出整版", "重出一版")])
                    else:
                        plan["params"] = {"node": "master"}
                else:
                    if not _has_work(target, store):
                        plan.update(blocked=f"《{_title_of(target, store)}》还没有词，改不了。",
                                    options=[opt("发一段词", "我发词")],
                                    pending={"kind": "lyrics", "song_id": target})
                    else:
                        plan["params"] = stored or {"node": "render", "params": {}, "force": False}
                return plan
        elif kind == "lyrics":
            if ACK.match(raw):
                plan.update(intent="ack", song_id=str(pending.get("song_id") or ""))
                return plan
            if not (NEW_SONG.search(raw) or TUNE.search(raw) or MASTER.search(raw)
                    or STATUS.search(raw) or QUEUE.search(raw) or CANCEL.search(raw)):
                if _looks_like_lyrics(raw) and not LYRIC_GREETING.match(raw):
                    plan.update(intent="lyrics", song_id=str(pending.get("song_id") or ""),
                                params={"lyrics": raw}, clear_pending=True)
                else:
                    # 寒暄/提问/短句：不当词收，待贴词槽位保留，下一条真词还能接上。
                    plan.update(intent="chat",
                                pending_hint="还在等你发这段词；直接把词贴上来就行。")
                return plan

    # 5) 承接上一个动作：「出吧 / 你来 / 继续」→ 沿用 last_action / last_params，立即派活。
    if CONTINUE.search(raw) and _is_short_followup(raw):
        target, _names = resolve_song(raw, project, store, song_id)
        last_action = str(getattr(project, "last_action", "") or "")
        last_params = dict(getattr(project, "last_params", {}) or {})
        intent = _LAST_TO_INTENT.get(last_action, "")
        if not intent:
            intent, last_params = _fallback_action(project, target, store, raw)
        gated = _continuation_gate(intent, target, store)
        if gated != intent:
            if gated == "create_song":
                intent, last_params = _fallback_action(project, target, store, raw)
            else:
                intent = gated
        plan.update(intent=intent, song_id=target, continuation=True,
                    params=_continuation_params(intent, target, last_params, store, raw),
                    clear_pending=True)
        return plan

    params: dict[str, Any] = {}
    bpm = _bpm(raw)
    if bpm:
        params["bpm"] = bpm
    styles = [value for key, value in STYLE_WORDS.items() if key in raw]
    if styles:
        if any(item in {"女声", "男声", "气声", "低语"} for item in styles):
            params["vocal"] = "、".join(dict.fromkeys(styles))
        else:
            params["style"] = "、".join(dict.fromkeys(styles))

    # 3) 写一首
    if NEW_SONG.search(raw):
        title = re.sub(r"^(先|再|帮我|请你)?\s*(写|做|来|整)\s*一?\s*首", "", raw)
        title = re.sub(r"^(一?首)", "", title)
        # 一句话里第二件事不能混进歌名
        title = re.split(r"[，,。；;]", title)[0]
        title = re.sub(r"(的)?(歌|曲子|小歌)$", "", title).strip("，。 ！!").strip()
        lyrics = raw if ("\n" in raw and len(raw) > 30) else ""
        plan.update(
            intent="create_song",
            params={**params, "title": title[:16] or "新歌", "lyrics": lyrics},
            song_id="",
        )
        return plan

    # 5) 写词 / 改词：写词本身也是一条真活，走队列，不等同于“用户贴词”
    if WRITE_LYRICS.search(raw):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="write_lyrics", song_id=target)
        if not target:
            if project is None or not project.songs:
                plan.update(blocked="这个工程还没有歌，先说写一首什么。",
                            options=[opt("写一首雨夜的歌")])
            else:
                plan.update(ask=f"给哪一首写词？{names}。",
                            pending={"kind": "target", "intent": "write_lyrics",
                                     "params": {"prompt": raw}})
            return plan
        brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
        plan["params"] = {
            "prompt": raw,
            "title": "",
            "style": str(brief.get("style") or ""),
            "bpm": int(brief.get("bpm") or 96),
            "existing": str(brief.get("lyrics") or ""),
        }
        return plan

    # 6a) 要伴奏：只有出过一版才拆得出来
    if ACCOMP.search(raw):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="stems", song_id=target)
        if not target:
            plan.update(ask=f"拆哪一首的伴奏？{names}。" if names else "这个工程还没有歌，先写一首。",
                        pending={"kind": "target", "intent": "stems", "params": {}} if names else {})
            return plan
        state = store.song_state(target)
        audio = str(state.get("render") or "")
        if not audio:
            plan.update(blocked=f"《{_title_of(target, store)}》还没有出过一版，拆不出伴奏。",
                        options=[opt("出整版", "出整版")])
            return plan
        plan["params"] = {"audio": audio}
        return plan

    # 6b) 要小样 / 要一段短的：时长是修饰，最多 5 分钟
    seconds = _seconds(raw)
    if (DEMO.search(raw) or seconds) and not TUNE_STRONG.search(raw):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="demo", song_id=target)
        if not target:
            plan.update(ask=f"先出哪一首的小样？{names}。" if names else "这个工程还没有歌，先说写一首什么。",
                        pending={"kind": "target", "intent": "demo",
                                 "params": {"duration": seconds or 30, "prompt": raw}} if names else {})
            return plan
        brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
        plan["params"] = {
            "duration": seconds or 30,
            "prompt": raw,
            "title": brief.get("title") or _title_of(target, store),
            "style": str(brief.get("style") or ""),
            "bpm": int(brief.get("bpm") or 96),
            "lyrics": str(brief.get("lyrics") or ""),
        }
        return plan

    # 6) 出整版：词已经有了，直接开跑
    if START.search(raw) and not re.search(r"重出|再来|重做", raw):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="start", song_id=target)
        if not target:
            plan.update(ask=f"出哪一首？{names}。" if names else "这个工程还没有歌，先写一首。",
                        pending={"kind": "target", "intent": "start", "params": {}} if names else {})
            return plan
        brief = store.read_json(store.song_dir(target) / "brief.json", {}) or {}
        lyrics = str(brief.get("lyrics") or "")
        if not lyrics.strip():
            plan.update(blocked=f"《{_title_of(target, store)}》还没有词，开不了唱。",
                        options=[opt("写一段词", "给这首写一段词")])
            return plan
        plan["params"] = {"lyrics": lyrics, "title": brief.get("title") or "",
                          "style": brief.get("style") or "",
                          "bpm": int(brief.get("bpm") or 96),
                          "target_voice": brief.get("target_voice") or ""}
        return plan

    # 7) 出母带 / 重出母带
    if MASTER.search(raw) and not re.search(r"重出|重做|再来", raw):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="master", song_id=target)
        if not target:
            plan.update(intent="master",
                        ask=f"出哪一首的母带？{names}。" if names else "这个工程还没有歌，先写一首。",
                        pending={"kind": "target", "intent": "master", "params": {}} if names else {})
            return plan
        nodes = store.song_nodes(target)
        if nodes.get("render") != "approved":
            plan.update(blocked=f"《{_title_of(target, store)}》还没渲染完，出不了母带。",
                        options=[opt("出整版", "重出一版")])
        elif not _has_work(target, store):
            plan.update(blocked=f"《{_title_of(target, store)}》还没有可用的版本。",
                        options=[opt("发一段词", "我发词")],
                        pending={"kind": "lyrics", "song_id": target})
        else:
            plan["params"] = {"node": "master"}
        return plan

    # 8) 改一版（只报一个参数也算："速度 90" / "换女声" / "齿音收一收"）
    if (TUNE_STRONG.search(raw) or (WEAK_ADD.search(raw) and ELEMENT.search(raw))
            or params or DEESS.search(raw)):
        target, names = resolve_song(raw, project, store, song_id)
        plan.update(intent="tune", song_id=target)
        if not target:
            plan.update(ask=f"改哪一首？{names}，还是新建一首。" if names else "这个工程还没有歌，先写一首。",
                        pending={"kind": "target", "intent": "tune",
                                 "params": {"node": "master" if "母带" in raw else ("brief" if LYRICS_CMD.search(raw) else "render"),
                                            "params": params, "force": False}} if names else {})
            return plan
        if not _has_work(target, store):
            plan.update(blocked=f"《{_title_of(target, store)}》还没有词，改不了。",
                        options=[opt("发一段词", "我发词")],
                        pending={"kind": "lyrics", "song_id": target})
            return plan
        node = "master" if "母带" in raw else ("brief" if re.search(r"词|歌词", raw) else "render")
        tune_params = dict(params)
        defaults: list[str] = []
        # 齿音没给数值：按默认档收，回执里说清是哪个参数、哪个值，不反问用户要数字。
        if DEESS.search(raw):
            node = "render"
            if "deess_db" not in tune_params:
                tune_params["deess_db"] = -2.0
                tune_params["deess_hz"] = 6500
                defaults.append("齿音按 6.5 kHz 削减 2 dB")
        # 没给任何参数：沿用上一版参数；再没有就换种子重出，不把选择推回用户。
        if not tune_params and not re.search(r"重出|重唱|重做|再来", raw):
            last_tune = dict(getattr(project, "last_params", {}) or {})
            tune_params = dict(last_tune.get("params") or {})
            if not tune_params:
                tune_params = {"seed": 20261128}
                defaults.append("换一个种子重出一版")
        plan["params"] = {"node": node, "params": tune_params, "force": False}
        if defaults:
            plan["defaults"] = defaults
        return plan

    # 9) 其它：只是聊。聊就好好聊，不许回“没派活”。
    plan["note"] = plan["note"] or raw[:60]
    return plan


# ── 回复：只描述已发生的事实 ────────────────────────────
def _get(obj: Any, key: str, default: Any = None) -> Any:
    """job / snapshot 里既可能是对象也可能是 dict，统一取。"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _short_title(sid: str, store) -> str:
    title = _title_of(sid, store)
    return f"《{title}》" if title else "这首歌"


def _friendly(error: str) -> str:
    text = str(error or "").strip()
    low = text.lower()
    if "out of memory" in low or "oom" in low:
        return "显存不够"
    if "timeout" in low:
        return "超时了"
    if ":" in text:
        text = text.split(":", 1)[1].strip()
    return text[:60] or "引擎报错"


def render(plan: dict[str, Any], job: Any = None, store=None,
           snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    intent = plan.get("intent", "chat")
    snap = snapshot or {}
    queue_len = int(snap.get("queue_len") or 0)
    running = snap.get("running") or None

    def out(text: str, options: list[str] | None = None, status: str = "chat") -> dict[str, Any]:
        note = str(plan.get("note") or "")
        if note and status not in {"chat"} and note not in text:
            text = f"{text}（{note}）"
        return {
            "text": text,
            "job_id": _get(job, "id", "") if job is not None else "",
            "song_id": plan.get("song_id", ""),
            "status": status,
            "options": _norm_options(options),
            "attachments": [],
        }

    if intent == "cancel":
        if job is not None:  # 撤成功（排队撤掉）或正在中断（在跑那单已收到中断信号）
            name = _short_title(_get(job, "song_id", ""), store)
            if _get(job, "status") == "running" or _get(job, "cancel_requested"):
                return out(f"正在中断{name}这单，引擎停下来要几秒；停了会在这儿补一条回执。", status="cancel")
            return out(f"撤了：队列里{name}那条。", status="cancel")
        if running:
            return out(f"{_short_title(_get(running, 'song_id', ''), store)}正在跑，没停成；"
                       f"点右侧工作台的「中断」再试一次，或者直接跟我说「停下」。", [opt("停下")], status="chat")
        return out("没在跑也没排队，不用撤。", status="cancel")

    if intent == "status":
        if running:
            elapsed = int(_get(running, "elapsed", 0) or 0)
            text = f"在跑{_short_title(_get(running, 'song_id', ''), store)}：{stage_name(_get(running, 'stage', ''))} {elapsed // 60}:{elapsed % 60:02d}。"
            text += f"后面还排着 {queue_len} 首。" if queue_len else "出完挂在那条下面。"
            return out(text, status="status")
        recent = [row for row in (snap.get("recent") or []) if row.get("status") in {"done", "failed"}]
        if not recent:
            sid = plan.get("song_id") or ""
            state = store.song_state(sid) if (store is not None and sid) else {}
            if state.get("audio") or state.get("versions"):
                return out(f"没在跑。{_short_title(sid, store)}上一版还在，已经 {state.get('versions', 0)} 版。",
                           status="status")
            owner = store.get_project(plan.get("project_id", "")) if (store is not None and plan.get("project_id")) else None
            if owner is not None:
                made = [store.song_state(item) for item in owner.songs]
                made = [row for row in made if row.get("audio") or row.get("versions")]
                if made:
                    latest = max(made, key=lambda row: row.get("updated_at") or 0)
                    return out(f"没在跑。最近一版是{_short_title(latest['id'], store)}"
                               f"（{latest.get('versions', 0)} 版），要接着改就说改哪。" , status="status")
            return out("没在跑，这个工程还没有出过一版。", [opt("写一首")], status="status")
        if recent:
            last = recent[-1]
            if last.get("status") == "failed":
                return out(f"没在跑。上一条{_short_title(last.get('song_id', ''), store)}没跑成：{_friendly(last.get('error', ''))}。",
                           [opt("再试一次")], status="status")
            return out(f"没在跑。{_short_title(last.get('song_id', ''), store)}上一版已经出来了。", status="status")
        return out("没在跑，也还没有出过一版。", [opt("写一首")], status="status")

    if intent == "queue":
        rows = snap.get("queue") or []
        if not rows:
            return out("队列是空的。" + (f"在跑{_short_title(_get(running, 'song_id', ''), store)}。" if running else ""), status="status")
        lines = "、".join(f"{_short_title(row.get('song_id', ''), store)}{action_name(row.get('action', ''))}" for row in rows[:3])
        return out(f"排着 {len(rows)} 首：{lines}。", status="status")

    if intent == "ack":
        return out("好，我等着。直接把词贴进来就行。", status="ask")

    if intent in {"retry", "requeue"} and job is None:
        text = "没有可重试的那一条：最近没有失败的版本。" if intent == "retry" else "没有可排的那一版。"
        return out(text, status="chat")

    # 承接动作：队列里正在跑就先报当前实况（阶段 + 已用时），不重复派活、不回空答应。
    if plan.get("continuation") and running and job is None:
        elapsed = int(_get(running, "elapsed", 0) or 0)
        text = (f"在跑{_short_title(_get(running, 'song_id', ''), store)}："
                f"{stage_name(_get(running, 'stage', ''))} {elapsed // 60}:{elapsed % 60:02d}。")
        text += f"后面还排着 {queue_len} 首。" if queue_len else "出完挂在那条下面。"
        return out(text, status="status")

    if plan.get("ask"):
        return out(plan["ask"], plan.get("options") or [], status="ask")

    if plan.get("blocked"):
        return out(plan["blocked"] + (f"（{plan['note']}）" if plan.get("note") else ""),
                   plan.get("options") or [], status="blocked")

    if job is not None:
        status = _get(job, "status", "")
        action = _get(job, "action", "")
        title_short = _short_title(_get(job, "song_id", ""), store)
        defaults_rows = list(plan.get("defaults") or [])
        if not defaults_rows and action == "tune":
            label = _deess_label(_get(job, "params", {}))
            if label:
                defaults_rows = [label]
        defaults = "，".join(str(item) for item in defaults_rows)
        defaults_head = f"{title_short}{defaults}，" if defaults else ""
        if action == "lyrics":
            title = _short_title(_get(job, "song_id", ""), store)
            if status == "running":
                elapsed = int(_get(job, "elapsed", 0) or 0)
                return out(f"正在写{title}的词，{elapsed // 60}:{elapsed % 60:02d}。", status="running")
            if status == "failed":
                return out(f"词没写出来：{_friendly(_get(job, 'error', ''))}。",
                           [opt("再试一次")], status="failed")
            if status == "done":
                result = _get(job, "result", {}) or {}
                rows = str(result.get("lyrics") or "").splitlines()
                head = f"开头是「{rows[0]}」。" if rows else ""
                return out(f"{title}的词写好了，{int(result.get('lines') or len(rows))} 句。{head}",
                           [opt("出整版", "出整版"), opt("再改一版词", "重写一版词")], status="done")
        if status == "queued":
            position = 1
            for index, row in enumerate(snap.get("queue") or [], start=1):
                if row.get("id") == _get(job, "id", ""):
                    position = int(row.get("position") or index)
                    break
            ahead = _get(running, "song_id", "") if running else ""
            action = _get(job, "action", "")
            ahead_text = f"，前面是{_short_title(ahead, store)}。" if ahead else "。"
            if action == "start":
                seconds = int((_get(job, "params", {}) or {}).get("duration") or 0)
                eta = f"，预计 {seconds} 秒" if seconds else "，预计约 2 分钟"
                text = (f"《{_title_of(_get(job, 'song_id', ''), store)}》开始出这一版{eta}，"
                        f"排在队列第 {position} 位" + ahead_text)
            elif action == "demo":
                seconds = int((_get(job, "params", {}) or {}).get("duration") or 30)
                text = (f"《{_title_of(_get(job, 'song_id', ''), store)}》的 {seconds} 秒小样排在队列第 {position} 位"
                        + ahead_text)
            else:
                title = _short_title(_get(job, "song_id", ""), store)
                defaults = "，".join(str(item) for item in (plan.get("defaults") or []))
                head = f"{title}{defaults}，" if defaults else f"{title}"
                text = (f"{head}{action_name(action)}排在队列第 {position} 位" + ahead_text)
            return out(text, status="queued")
        if status == "running":
            elapsed = int(_get(job, "elapsed", 0) or 0)
            stage = stage_name(_get(job, "stage", ""))
            if defaults_head:
                base = f"在跑：{stage} {elapsed // 60}:{elapsed % 60:02d}。"
                text = f"{defaults_head}{base}"
            else:
                text = (f"在跑{title_short}：{stage} "
                        f"{elapsed // 60}:{elapsed % 60:02d}。")
            return out(text, status="running")
        if status == "failed":
            reason = _friendly(_get(job, "error", "")).rstrip("。！! ")
            return out(f"{defaults_head}这一版没跑成：{reason}。要么再试一次，要么先改参数。",
                       [opt("再试一次")], status="failed")
        audio = (_get(job, "result", {}) or {}).get("audio") or ""
        act = _get(job, "action", "")
        seconds = int((_get(job, "params", {}) or {}).get("duration") or 30)
        if act == "demo":
            reply = out(f"{_short_title(_get(job, 'song_id', ''), store)}的 {seconds} 秒小样出来了。",
                        status="done")
        elif act == "stems":
            reply = out(f"{_short_title(_get(job, 'song_id', ''), store)}的伴奏拆出来了。", status="done")
        else:
            reply = out(f"{_short_title(_get(job, 'song_id', ''), store)}这一版出来了。", status="done")
        if audio:
            reply["attachments"] = [audio]
        return reply

    if intent in {"create_song", "write_lyrics", "start", "tune", "master", "demo", "stems"}:
        return out("这条没开跑：执行通道关着。", status="blocked")

    if intent == "lyrics":
        return out("词收到了，但执行通道关着，这一版没开跑。", status="blocked")

    if intent == "chat":
        said = str(plan.get("chat_text") or "").strip()
        hint = str(plan.get("pending_hint") or "")
        if hint and hint not in said:
            said = f"{said or '我在听，你接着说。'}（{hint}）"
        return out(said, status="chat")

    return out("这句我没接住。要开工就说：写一首……／给这首写段词／速度调到 88。", status="blocked")
