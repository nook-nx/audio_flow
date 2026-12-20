"""Agent 对话层：自主思考 → 自主调用 → 自主答复。

与规则版 core/dialog.py 的分工：
- 这一层把「想做什么」交给对话模型，工具只给受控动作（建歌/写词/出歌/调参/母带/分轨/查询/撤单）；
- 每个动作都在内核落地成真实 job，所以回复里「在跑 / 排第几 / 出来了」全都有 job 背书——
  话由结果说，不由模型许诺（这是「没跑却说在跑」的根治点）；
- 模型不可用、工具协议出错时返回 None，调用方退回规则版，聊天不许开天窗。

一轮允许连调多个工具（建歌 → 写词 → 出歌），但上限 MAX_ROUNDS 轮，
每一轮 tool call 的结果都回喂给模型，直到它给最终答复。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from audio_agent.config import deepseek_config
from audio_agent.errors import AgentError

from . import nlu

PROMPT = Path(__file__).with_name("prompts") / "agent.md"
MAX_ROUNDS = 6
HISTORY_ROWS = 10

# 工具白名单里允许写进 brief 的字段；模型不许往工程里塞任意键。
BRIEF_FIELDS = {"title", "lyrics", "style", "bpm", "key", "mood", "vocal",
                "instrument", "duration", "target_voice"}
TUNE_PARAMS = BRIEF_FIELDS | {"seed", "target_lufs", "stems", "deess_db", "deess_hz"}
TUNE_NODES = {"brief", "codes", "render", "review", "master"}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "think",
            "description": "把这一步的打算写下来给自己看，不给用户看。动手前先想清楚顺序和参数。",
            "parameters": {
                "type": "object",
                "properties": {"note": {"type": "string", "description": "这一步打算做什么"}},
                "required": ["note"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look",
            "description": "看当前工程：有哪几首歌、各自到哪一步、队列排着什么。动手前先看。用户要看歌词时，传 song_id（不填用焦点那首），把返回的 lyrics 原样给用户。",
            "parameters": {
                "type": "object",
                "properties": {
                    "song_id": {"type": "string", "description": "要看歌词的歌 id；只看工程概况就不填"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_song",
            "description": "在当前工程里新建一首歌（绝不覆盖已有歌），只建歌/落设定、不出歌。start=true 要等用户明确说开工才生效，没到那一步会被拦下（只建歌不排活）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "歌名；没定就起一个"},
                    "lyrics": {"type": "string", "description": "歌词；用户给了才填"},
                    "style": {"type": "string", "description": "风格描述"},
                    "bpm": {"type": "integer", "description": "速度；没说不填"},
                    "target_voice": {"type": "string", "description": "人声倾向（男声/女声/气声/低语）；会拼进 caption。用户没明确要求就不填，不要猜。"},
                    "start": {"type": "boolean", "description": "有词时是否直接排「出整版」"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_lyrics",
            "description": "给一首歌写词或改词（真 job，走队列）。prompt 写清要写什么/改什么。聊方向前两轮用户没明说要词时会被拦（too_early），先聊方向。",
            "parameters": {
                "type": "object",
                "properties": {
                    "song_id": {"type": "string", "description": "目标歌 id；不填就用焦点那首"},
                    "prompt": {"type": "string", "description": "要写/要改的方向"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "produce",
            "description": "出歌。form=full 整版（必须已有词）；form=demo 小样（没词先写词再渲染）。只有用户明确说要开工或确认了你的提问之后才允许调用；用户只是聊想法时会返回 not_aligned，别硬试，先给方向并提问。",
            "parameters": {
                "type": "object",
                "properties": {
                    "song_id": {"type": "string", "description": "目标歌 id；不填就用焦点那首"},
                    "form": {"type": "string", "enum": ["full", "demo"], "description": "出什么"},
                    "duration": {"type": "integer", "description": "小样秒数（demo 默认 30）"},
                },
                "required": ["form"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tune_song",
            "description": "改一版。node=brief 改词和设定，node=render 重渲，node=master 动母带。没出过东西的歌改不了。",
            "parameters": {
                "type": "object",
                "properties": {
                    "song_id": {"type": "string", "description": "目标歌 id；不填就用焦点那首"},
                    "node": {"type": "string", "enum": sorted(TUNE_NODES)},
                    "params": {
                        "type": "object",
                        "description": "要改的参数，如 {\"bpm\": 88}、{\"style\": \"更干净的编曲\"}、{\"seed\": 7}",
                    },
                    "force": {"type": "boolean", "description": "即使评审没过也强制往下走"},
                },
                "required": ["node", "params"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "master_song",
            "description": "出母带（渲染必须已通过）。",
            "parameters": {
                "type": "object",
                "properties": {"song_id": {"type": "string", "description": "目标歌 id；不填就用焦点那首"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "split_stems",
            "description": "把已出的一版拆成人声/伴奏（必须已有成品）。",
            "parameters": {
                "type": "object",
                "properties": {"song_id": {"type": "string", "description": "目标歌 id；不填就用焦点那首"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_job",
            "description": "撤掉排队中的那条 job，或中断正在跑的那单（会杀掉引擎子进程，这一版作废、之前版本不受影响）。不带参数就停当前工程正在跑的（并清掉排队）或排队最前那条。",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "song_id": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "向用户提问。一次只问一个问题；options 是 2-3 个能直接发出的短句。聊方向阶段（前两轮）问题和选项都别提出歌的事（小样/整版/试听/开唱/开工），要写成内容方向，否则会被拦成 too_early。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question"],
            },
        },
    },
]


# ── 小工具 ────────────────────────────────────────────────
def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:  # pragma: no cover
        raise AgentError("Agent 层需要 requests") from exc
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


def _short_title(sid: str, store) -> str:
    meta = store.get_song(sid) if sid else None
    title = (meta.title if meta and meta.title else (store.song_title(sid) if sid else "")) or ""
    return f"《{title}》" if title else "这首歌"


def _brief_of(store, sid: str) -> dict[str, Any]:
    return store.read_json(store.song_dir(sid) / "brief.json", {}) or {}


def _norm_text(text: str) -> str:
    """去掉空白与标点，只留字：用来判断正文里是不是原样贴了整段词。"""
    return re.sub(r"[\s，。、,.!！?？;；:：\"'“”‘’()（）\[\]【】<>《》\-—…·]", "", (text or "").lower())


def _strip_lyrics_block(text: str, lyrics: str) -> str:
    """把正文里那段原样词切掉——词由歌词卡承担，正文再说一遍就是重复。

    只做完全命中才切（归一化后整段包含），模型改写过半句就原样留着，
    宁可重复也不截断人的话。
    """
    target = _norm_text(lyrics)
    if len(target) < 20 or not text:
        return text
    flat: list[str] = []
    where: list[int] = []
    for index, char in enumerate(text):
        piece = _norm_text(char)
        for unit in piece:
            flat.append(unit)
            where.append(index)
    joined = "".join(flat)
    at = joined.find(target)
    if at < 0:
        return text
    start = where[at]
    end = where[at + len(target) - 1]
    head, tail = text[:start], text[end + 1:]
    # 段的开头可能带着段落标签的开括号（[Verse 1] 的「[」不算正文、不进 where）→ 一起切掉，
    # 不然会留下一个孤零零的「[」。
    head = re.sub(r"[\[【(（]+\s*$", "", head.rstrip())
    head = re.sub(r"[：:，,、]\s*[。.]?\s*$", "。", head.strip())
    tail = re.sub(r"^[\]】)）]*[。.\s]+", "", tail).strip()
    if not head:
        return tail
    if not tail:
        return head
    joiner = "" if head.endswith(("。", "！", "？", "…")) else "。"
    return f"{head}{joiner}{tail}"


def start_params(store, sid: str, params: dict[str, Any]) -> dict[str, Any]:
    """出整版的参数：显式给的优先，缺的从 brief 补齐。

    以前「贴一段词就开唱」的 job 只带歌词，标题/风格/速度全丢，
    引擎按默认参数唱出来跟工程里的设定对不上。这里统一补口。
    """
    brief = _brief_of(store, sid)
    merged: dict[str, Any] = {}
    for key in ("title", "style", "target_voice", "lyrics", "intent"):
        value = str(params.get(key) or brief.get(key) or "")
        if value:
            merged[key] = value
    if not merged.get("lyrics"):
        merged["lyrics"] = ""
    try:
        merged["bpm"] = int(params.get("bpm") or brief.get("bpm") or 96)
    except (TypeError, ValueError):
        merged["bpm"] = 96
    duration = params.get("duration") or brief.get("duration") or 0
    if duration:
        merged["duration"] = float(duration)
    return merged


def _compact(value: Any, limit: int = 300) -> Any:
    """回喂给模型的参数别把整段词全塞进去：每项截断。"""
    if isinstance(value, dict):
        return {str(k): _compact(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_compact(v, limit) for v in value[:8]]
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _friendly(error: str) -> str:
    text = str(error or "").strip()
    low = text.lower()
    if "out of memory" in low or "oom" in low:
        return "显存不够"
    if "timeout" in low:
        return "超时了"
    return text[:80] or "引擎报错"


def _clean_reply(text: str, *, backed: bool) -> str:
    """出口安检：没有 job 背书的「开工了/出完了」按句剥掉，禁语走统一裁剪。"""
    cleaned = (text or "").strip()
    if not backed:
        cleaned = nlu.strip_claims(cleaned).strip()
    if not cleaned:
        return "我在听。"
    from audio_agent import guard
    return guard.redact(cleaned, fallback="我在听。")


# ── 开工信号：先聊方向，用户明确开口才出歌 ──────────────────
# 用户抱怨过「还没聊两句就出歌了」：produce / create_song(start=true) 不再由模型单方面拍板，
# 先过这道闸——用户这句话里明确要求开工，或是正面回答了上一轮「要不要现在出」的提问。
# 闸拒绝时把 not_aligned 回喂给模型，让它回到「给方向 + 问一个关键问题」。
_DIRECT_RE = re.compile(
    r"(?:直接|马上|立刻|现在就|赶紧|快)[^，。！？\s]{0,2}(?:出|做|唱|生成|开始|来|整|搞)"
)
_STOP_RE = re.compile(
    r"(?:先?别(?!再?问|废话|磨叽|啰嗦)|不要(?!问)|不用(?!问)|先不|暂不|不急|不着急|再聊|先聊|先等等|缓缓|慢着)"
)
_GO_RE = re.compile(
    r"(?:开始|开工|开唱|开做|开搞|开整|走起|搞起|安排上?|冲)(?:吧|啊|呀|了|啦|做|出|唱|生成|干活)?[!！~。]*$"
    r"|开始(?:做|出|唱|生成|跑)"
    r"|可以(?:出|做|唱|开始|生成)(?:了|吧)?"
    r"|(?:出|做|唱|生成|整|搞|来)(?:一版|一下|一版吧|个整版|个小样|整版|小样|成品|试听|demo)"
    r"|(?:做|出|来|唱|整|搞|开始)吧"
    r"|唱给我听|唱出来|做出来"
    r"|就按这个|按这个(?:来|做|出|整)|就这个|就这样|就这么(?:定|办|做|干)|定了|定稿|确认|没问题|可以了|听着(?:不错|可以|挺好)"
    r"|(?:别|不用|不要)(?:再)?(?:问|废话|磨叽|啰嗦)"
    r"|小样|整版|试听|demo|full\s*song"
    r"|go\s+ahead|let'?s\s+(?:do|go|make)|just\s+do\s+it|lgtm|ship\s+it|produce|generate|make\s+(?:it|a\s+song)",
    re.IGNORECASE,
)
_CONFIRM_RE = re.compile(
    r"^(?:好|好的|好啊|好呀|好吧|行|行啊|行吧|可以|可以的|可以啊|嗯|嗯嗯|对|对的|是|是的|没问题|ok|okay|yes|要|要的|中|成|听你的|你定|你说了算|都行|随便)[\s!！。.～~]*$",
    re.IGNORECASE,
)

# 聊方向至少要聊够 2 轮来回（第 1 句想法 + 答过第 1 个问题），
# 才允许把「先出小样 / 直接出整版」这类出歌选项摆到用户面前；
# 用户自己开口要出（「直接出」「出吧」「先来个 30 秒小样」）不受这条限制。
ALIGN_MIN_TURNS = 2
ALIGN_TTL = 12 * 3600

# 「出歌导向」的话：出现在 ask_user 的问题/选项，或上一句助手的提问里。
_OFFER_RE = re.compile(
    r"小样|整版|试听|demo|成品|开唱|开工|开做|开搞|开整|出歌|出[一]?版|"
    r"开始做|开始生成|开始出|生成一首|做出来|唱出来|来一版|做一版"
    r"|(?:要不要|要不|想不想|要|准备|可以|现在|直接|马上|立刻|先)[^，。！？\n]{0,4}"
    r"(?:出|做|唱|生成|来)[^，。！？\n]{0,6}(?:吗|嘛|吧|\?|？|听|看)",
    re.IGNORECASE,
)

# 用户这句是不是在明确要词（「帮我写段词」「词先给我看看」「改一下词」）。
# 「写一首夏天的歌」不算——没提「词」。
_LYRICS_WANT_RE = re.compile(
    r"(?:写|改|出|来|给|看|贴|发|整)[^，。！？\n]{0,6}(?:歌词|词)"
    r"|(?:歌词|词)[^，。！？\n]{0,4}(?:写|改|给我|看看|贴|发|呢|先)"
    r"|写词|填词|作词"
)


def _produce_offer_like(text: str) -> bool:
    """像不像在催开工 / 问要不要出歌（用来拦聊方向阶段的问题与选项，也用来认上一句提问）。"""
    raw = str(text or "").strip()
    if not raw:
        return False
    return bool(_OFFER_RE.search(raw) or _DIRECT_RE.search(raw) or _GO_RE.search(raw))


def _last_assistant_offered_produce(history: list[dict[str, Any]] | None) -> bool:
    """上一句助手是不是在问「要不要现在出歌」（问题或选项带出歌导向的话）。

    「可以」「好」这种短确认只在这种情况下才算开工信号；
    如果上一句问的是「偏民谣还是 city pop」，回「可以」只是认方向，不是让开工。
    """
    for row in reversed(history or []):
        if str(row.get("role") or "") != "assistant":
            continue
        text = str(row.get("text") or row.get("content") or "").strip()
        options = row.get("options") or []
        if not text and not options:
            continue
        says: list[str] = []
        for item in options:
            if isinstance(item, dict):
                says.append(str(item.get("say") or item.get("label") or ""))
            else:
                says.append(str(item))
        hay = text + "\n" + "\n".join(says)
        looks_like_question = bool(options) or ("?" in text) or ("？" in text)
        return looks_like_question and _produce_offer_like(hay)
    return False


def user_wants_lyrics(text: str) -> bool:
    return bool(_LYRICS_WANT_RE.search(str(text or "")))


def _align_depth(store, project_id: str) -> int:
    """这条创作想法已经聊过几轮：0 = 刚抛想法，1 = 答过第一个问题，……"""
    try:
        row = store.get_align(project_id) or {}
    except Exception:  # noqa: BLE001
        row = {}
    if not row:
        return 0
    try:
        at = float(row.get("at") or 0)
        if at <= 0 or time.time() - at > ALIGN_TTL:
            return 0
        return max(0, int(row.get("depth") or 0))
    except (TypeError, ValueError):
        return 0


def produce_go_signal(text: str, history: list[dict[str, Any]] | None = None) -> bool:
    """用户这句话给没给「可以出歌」的明确信号。宁可不放行，也不替他做决定。"""
    raw = str(text or "").strip()
    if not raw:
        return False
    if _DIRECT_RE.search(raw):
        return True
    if _STOP_RE.search(raw):
        return False
    if _GO_RE.search(raw):
        return True
    if _CONFIRM_RE.match(raw) and _last_assistant_offered_produce(history):
        return True
    return False


# ── 工具箱：每个动作都在内核落地 ─────────────────────────────
class Toolbox:
    """受控动作集。所有写动作最终都走 queue.submit，回复的事实来自 job。"""

    def __init__(self, *, store, project_id: str, queue, exec_enabled: bool = True,
                 max_submits: int = 99, allow_produce: bool = True,
                 align_depth: int = 99, allow_lyrics: bool = True) -> None:
        self.store = store
        self.project_id = project_id
        self.queue = queue
        self.exec_enabled = exec_enabled
        self.max_submits = max_submits
        # 用户这一句有没有明确让开工。False 时 produce / create_song(start=true) 会被闸拦下。
        self.allow_produce = allow_produce
        # 这条想法已经聊过几轮（0 = 刚抛想法）。没聊够 ALIGN_MIN_TURNS 轮时，
        # ask_user 不许把「出小样 / 出整版」当选项或问题抛给用户，也不许抢先写词。
        self.align_depth = int(align_depth)
        self.allow_lyrics = bool(allow_lyrics)
        self._submits = 0
        self.jobs: list[Any] = []
        self.ask: dict[str, Any] = {}
        self.notes: list[str] = []
        self.blocked: list[str] = []

    @property
    def aligning(self) -> bool:
        """还在聊方向：没聊够轮数，用户也没开口要出歌。"""
        return self.align_depth < ALIGN_MIN_TURNS and not self.allow_produce

    def _align_round(self) -> int:
        return self.align_depth + 1

    def _too_early(self, why: str = "") -> dict[str, Any]:
        return {
            "ok": False,
            "error": "too_early",
            "need": "chat_more",
            "detail": (
                f"还在聊方向（这条想法才聊到第 {self._align_round()} 轮，至少聊够 {ALIGN_MIN_TURNS} 轮来回，"
                "用户这句也没开口说开工）。这一轮别出歌，也别把「出小样 / 出整版 / 试听 / 开唱 / 开工」"
                "写进 ask_user 的问题或选项里，用户看着就像在催出歌。做法：一两句话把方案再推具体一点"
                "（故事 / 情绪 / 曲风 / 人声 / 速度 / 歌名候选 / 段落或副歌记忆点），再用 ask_user 问一个"
                "创作向的问题，选项写成具体方向（比如「就要这种怀旧感」「再轻快一点」「换成城市夜晚的视角」）。"
                + (f"（{why}）" if why else "")
            ),
        }

    def _lyrics_too_early(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": "too_early",
            "need": "chat_more",
            "detail": (
                "用户刚抛来想法，还没让你现在就写词（没说要词 / 没说开工）。这一轮先把词的方向聊出来："
                "一两句话说说你打算从哪个视角、用什么画面、副歌记忆点往哪落，再用 ask_user 问一个最关键的问题；"
                "等方向聊定或用户明说要词再 write_lyrics。"
            ),
        }

    def _not_aligned(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": "not_aligned",
            "need": "user_go",
            "detail": (
                "用户还没明确说要开工（这一句没说「出 / 做 / 开始 / 直接来 / 小样 / 整版」，"
                "也不是在确认你的提问）。先别出歌：用一两句话给出你的具体方案（情绪 / 风格 / "
                "人声 / 速度 / 时长，或词的叙事角度），再用 ask_user 问一个最关键的问题，"
                "选项给 2-3 个能直接发出的话（例如「先出 30 秒小样」「先把词写出来给我改」「直接出整版」）。"
            ),
        }

    # 帮助方法 -------------------------------------------------
    def _sid(self, raw: str) -> str:
        sid = str(raw or "").strip()
        if sid and self.store.song_dir(sid).exists():
            return sid
        focus = self.store.focus_song_id(self.project_id)
        return focus

    def _submit(self, action: str, sid: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.exec_enabled:
            return {"ok": False, "error": "exec_off", "detail": "执行通道关着（AF_CORE_EXEC=1 才能派活）"}
        if self._submits >= self.max_submits:
            return {"ok": False, "error": "no_more",
                    "detail": "这一轮已经派过活了，最多补一单；把真实结果如实告诉用户"}
        job = self.queue.submit(action, sid, self.project_id, params)
        self._submits += 1
        self.jobs.append(job)
        self.store.set_focus(self.project_id, sid)
        self.store.clear_pending(self.project_id)
        self.store.set_last(self.project_id, action, params)
        return {"ok": True, "job_id": job.id, "action": action, "song_id": sid,
                "status": job.status, "params": _compact(params)}

    def _project_facts(self) -> dict[str, Any]:
        project = self.store.get_project(self.project_id)
        songs = []
        for sid in (project.songs if project else []):
            state = self.store.song_state(sid)
            brief = _brief_of(self.store, sid)
            songs.append({
                "id": sid,
                "title": state.get("title") or "未命名",
                "versions": state.get("versions", 0),
                "nodes": state.get("nodes", {}),
                "has_lyrics": bool(str(brief.get("lyrics") or "").strip()),
                "lyrics_head": str(brief.get("lyrics") or "").strip()[:100],
                "has_audio": bool(state.get("audio") or state.get("render")),
                "bpm": brief.get("bpm") or None,
                "style": str(brief.get("style") or "")[:40],
            })
        snap = self.queue.snapshot()
        # 本工程最近几单的结果摘要：模型调参要有事实依据（上一版响度/时长/败因），
        # 不是凭感觉改。跨工程的 job 不掺进来。
        recent: list[dict[str, Any]] = []
        for row in (snap.get("recent") or [])[-6:]:
            if str(row.get("project_id") or self.project_id) != self.project_id:
                continue
            entry = {k: row.get(k) for k in ("id", "action", "song_id", "status", "stage", "error")
                     if row.get(k) is not None}
            result = row.get("result") or {}
            summary: dict[str, Any] = {}
            for key in ("audio", "lyrics", "lufs", "duration", "integrated_lufs", "true_peak_dbfs"):
                if result.get(key) is not None:
                    summary[key] = _compact(result.get(key), 40)
            if summary:
                entry["result"] = summary
            recent.append(entry)
        return {
            "project_id": self.project_id,
            "project_title": project.title if project else "",
            "focus_song": self.store.focus_song_id(self.project_id),
            "songs": songs,
            "running": (snap.get("running") or {}).get("id") if snap.get("running") else None,
            "queue": [{"id": row.get("id"), "action": row.get("action"),
                       "song_id": row.get("song_id"), "position": row.get("position")}
                      for row in (snap.get("queue") or [])],
            "recent_jobs": recent,
        }

    # 工具实现 -------------------------------------------------
    def think(self, note: str = "") -> dict[str, Any]:
        note = str(note or "").strip()
        if note:
            self.notes.append(note)
        # 打算回喂给模型：下一轮它看得到自己刚想了什么，自校准才成立。
        return {"ok": True, "note": note}

    def look(self, song_id: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {"ok": True, "facts": self._project_facts()}
        sid = str(song_id or "").strip() or self.store.focus_song_id(self.project_id) or ""
        if sid:
            brief = _brief_of(self.store, sid)
            out["lyrics"] = str(brief.get("lyrics") or "")
            out["lyrics_song"] = sid
        return out

    def create_song(self, title: str = "", lyrics: str = "", style: str = "",
                    bpm: int = 0, target_voice: str = "", start: bool = False) -> dict[str, Any]:
        title = str(title or "").strip() or "新歌"
        song = self.store.create_song(self.project_id, title)
        sid = song.id
        # brief 先落设定；词有就一并落，出整版时引擎不再吃默认值。
        brief = _brief_of(self.store, sid)
        brief.update({k: v for k, v in {
            "title": title, "lyrics": str(lyrics or ""), "style": str(style or ""),
            "target_voice": str(target_voice or ""),
        }.items() if v})
        if bpm:
            brief["bpm"] = int(bpm)
        self.store.write_json(self.store.song_dir(sid) / "brief.json", brief)
        self.store.write_json(self.store.song_dir(sid) / "dirkey.json",
                              {"intent": brief.get("intent") or title,
                               "lyrics": str(brief.get("lyrics") or "")})
        self.store.set_focus(self.project_id, sid)
        out: dict[str, Any] = {"ok": True, "song_id": sid, "title": title, "job_id": ""}
        if start and str(lyrics or "").strip():
            if not self.allow_produce:
                # 歌可以建好放着，但「直接出整版」要等用户亲口说开工
                out["started"] = False
                out["error"] = "not_aligned"
                out["need"] = "user_go"
                out["detail"] = self._not_aligned()["detail"]
                self.store.clear_pending(self.project_id)
                return out
            job_out = self._submit("start", sid, start_params(self.store, sid, {"lyrics": lyrics}))
            out.update(job_out)
        else:
            self.store.clear_pending(self.project_id)
        return out

    def write_lyrics(self, song_id: str = "", prompt: str = "") -> dict[str, Any]:
        if self.aligning and not self.allow_lyrics:
            return self._lyrics_too_early()
        sid = self._sid(song_id)
        if not sid:
            self.blocked.append("没有歌可以写词")
            return {"ok": False, "need": "song", "detail": "这个工程还没有歌，先建一首"}
        brief = _brief_of(self.store, sid)
        params = {
            "prompt": str(prompt or ""),
            "title": str(brief.get("title") or ""),
            "style": str(brief.get("style") or ""),
            "bpm": int(brief.get("bpm") or 96),
            "existing": str(brief.get("lyrics") or ""),
        }
        return self._submit("lyrics", sid, params)

    def produce(self, form: str = "full", song_id: str = "", duration: int = 0) -> dict[str, Any]:
        if not self.allow_produce:
            return self._not_aligned()
        sid = self._sid(song_id)
        if not sid:
            self.blocked.append("没有歌可以出")
            return {"ok": False, "need": "song", "detail": "这个工程还没有歌，先建一首"}
        brief = _brief_of(self.store, sid)
        lyrics = str(brief.get("lyrics") or "").strip()
        if str(form or "full") == "demo":
            params = {
                "duration": int(duration or 30),
                "prompt": str(brief.get("intent") or brief.get("title") or ""),
                "title": str(brief.get("title") or ""),
                "style": str(brief.get("style") or ""),
                "bpm": int(brief.get("bpm") or 96),
                "lyrics": lyrics,
            }
            return self._submit("demo", sid, params)
        if not lyrics:
            self.blocked.append("缺词")
            return {"ok": False, "need": "lyrics",
                    "detail": f"{_short_title(sid, self.store)}还没有词，开不了唱；先 write_lyrics 或让用户给一段词"}
        return self._submit("start", sid, start_params(self.store, sid, {}))

    def tune_song(self, node: str = "render", params: dict[str, Any] | None = None,
                  song_id: str = "", force: bool = False) -> dict[str, Any]:
        sid = self._sid(song_id)
        if not sid:
            self.blocked.append("没有歌可以改")
            return {"ok": False, "need": "song", "detail": "没有目标歌，先说清楚改哪一首"}
        folder = self.store.song_dir(sid)
        if not (folder / "dirkey.json").exists():
            self.blocked.append("没有可改的版本")
            return {"ok": False, "need": "work",
                    "detail": f"{_short_title(sid, self.store)}还没有出过东西，改不了；先 produce"}
        node = str(node or "render")
        if node not in TUNE_NODES:
            node = "render"
        clean = {k: v for k, v in dict(params or {}).items() if k in TUNE_PARAMS}
        payload = {"node": node, "params": clean, "force": bool(force)}
        if not clean and node != "master":
            payload["params"] = {"seed": 20261128}
        return self._submit("tune", sid, payload)

    def master_song(self, song_id: str = "") -> dict[str, Any]:
        sid = self._sid(song_id)
        if not sid:
            self.blocked.append("没有歌可以出母带")
            return {"ok": False, "need": "song", "detail": "没有目标歌"}
        if self.store.song_nodes(sid).get("render") != "approved":
            self.blocked.append("渲染还没过")
            return {"ok": False, "need": "render",
                    "detail": f"{_short_title(sid, self.store)}还没渲染完，出不了母带；先 produce"}
        return self._submit("master", sid, {"node": "master"})

    def split_stems(self, song_id: str = "") -> dict[str, Any]:
        sid = self._sid(song_id)
        if not sid:
            self.blocked.append("没有歌可以拆")
            return {"ok": False, "need": "song", "detail": "没有目标歌"}
        audio = str(self.store.song_state(sid).get("render") or "")
        if not audio:
            self.blocked.append("没有成品可拆")
            return {"ok": False, "need": "audio",
                    "detail": f"{_short_title(sid, self.store)}还没有出过一版，拆不出伴奏；先 produce"}
        return self._submit("stems", sid, {"audio": audio})

    def cancel_job(self, job_id: str = "", song_id: str = "") -> dict[str, Any]:
        removed = self.queue.cancel(project_id=self.project_id,
                                    song_id=str(song_id or ""), job_id=str(job_id or ""))
        if removed is None:
            return {"ok": True, "cancelled": None, "detail": "没在排队也没在跑，不用撤"}
        status = str(getattr(removed, "status", "") or "")
        if status == "running":
            return {"ok": True, "cancelled": removed.id, "song_id": removed.song_id,
                    "detail": "已通知正在跑的那单中断：引擎子进程会被停掉，几秒内收尾并落一条中断回执；之前出的版本不受影响"}
        return {"ok": True, "cancelled": removed.id, "song_id": removed.song_id,
                "detail": "撤掉了排队里的那单"}

    def ask_user(self, question: str = "", options: list[str] | None = None) -> dict[str, Any]:
        question = str(question or "").strip()
        clean = [str(item).strip() for item in (options or []) if str(item).strip()][:3]
        if self.aligning:
            dropped = [item for item in clean if _produce_offer_like(item)]
            if dropped or _produce_offer_like(question):
                # 聊方向阶段问「要不要现在出小样/出整版」，等于在催用户开工：整条打回重问。
                return self._too_early(
                    "问题或选项里出现了出歌导向的话，已被拦下"
                    + (f"：{('、'.join(dropped))}" if dropped else "")
                )
        self.ask = {"question": question, "options": clean}
        return {"ok": True, "ask": self.ask}


# ── 主循环 ────────────────────────────────────────────────
def _tool_call_of(item: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    call = item.get("function") or {}
    name = str(call.get("name") or "")
    raw = str(call.get("arguments") or "{}")
    try:
        args = json.loads(raw) if raw.strip() else {}
    except ValueError:
        args = {}
    if not isinstance(args, dict):
        args = {}
    return str(item.get("id") or name), name, args


def _run_loop(messages: list[dict[str, Any]], config, box: Toolbox,
              max_rounds: int) -> tuple[list[dict[str, Any]], str, list[str]]:
    """模型 → 自主调用 → 结果回喂，直到给出最终答复或轮数用尽。

    返回 (trace, final_text, spoken)：spoken 是带工具调用的那几轮里模型写给用户看的正文——
    模型常把方案写在调 ask_user 的同一条消息里，之后只补一句「问题发给你了」；
    那份正文不能丢，_finalize 在问句/兜底时会用它。
    """
    trace: list[dict[str, Any]] = []
    final_text = ""
    spoken: list[str] = []
    for _round in range(max_rounds):
        data = _post(
            config.base_url.rstrip("/") + "/chat/completions",
            {
                "model": config.model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.6,
                "max_tokens": 1200,
                "thinking": {"type": "disabled"},
            },
            {"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
            config.timeout,
        )
        choices = data.get("choices") or []
        if not choices:
            raise AgentError("对话模型返回 choices 为空")
        message = (choices[0] or {}).get("message") or {}
        calls = message.get("tool_calls") or []
        content = str(message.get("content") or "").strip()
        if not calls:
            final_text = content
            break
        if content:
            spoken.append(content)
        # 模型决定调用什么就调用什么：自主调用的核心。结果全部回喂。
        messages.append({
            "role": "assistant",
            "content": content or "",
            "tool_calls": calls,
        })
        for item in calls:
            call_id, name, args = _tool_call_of(item)
            fn = getattr(box, name, None)
            if fn is None or name.startswith("_"):
                result: dict[str, Any] = {"ok": False, "detail": f"没有工具 {name}"}
            else:
                try:
                    result = fn(**args)
                except TypeError:
                    # 参数不合 schema：原样报回，让模型自己改一次
                    result = {"ok": False, "detail": f"{name} 参数不对：{args}"}
                except Exception as exc:  # noqa: BLE001 - 工具错不能炸整轮
                    result = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"[:200]}
            trace.append({"tool": name, "args": args, "result": result})
            messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result, ensure_ascii=False)[:2000],
            })
    return trace, final_text, spoken


def _finalize(box: Toolbox, final_text: str, trace: list[dict[str, Any]],
              facts: dict[str, Any], song_id: str,
              spoken: list[str] | None = None, keep_lyrics: bool = False) -> dict[str, Any]:
    """收口：话由事实说。jobs/ask/blocked 的优先级在这里裁决。

    keep_lyrics：回执轮（run_finish）没有新派活，但这一单的歌词要留给前端画歌词卡/播放卡。
    """
    spoken_text = "\n\n".join(part.strip() for part in (spoken or []) if part and part.strip()).strip()
    if not (final_text or "").strip() and spoken_text and not box.ask:
        # 模型把要说的话写在了带工具调用的那一轮，最后一轮没再补正文：用那份正文。
        final_text = spoken_text
    jobs = list(box.jobs)
    backed = bool(jobs)
    reply_text = _clean_reply(final_text, backed=backed)
    options: list[dict[str, str]] = []
    if not final_text and jobs:
        # 模型只调了工具没说话：按事实拼一句，绝不空着。
        bits = "、".join(f"{_short_title(job.song_id, box.store)}{job.action}" for job in jobs)
        reply_text = f"排上了：{bits}。"
    elif not final_text:
        # 轮数用尽/模型没给话：用 think 笔记兜底，也别回空。
        if box.notes:
            last = box.notes[-1].strip()
            reply_text = f"我在办：{last[:40]}{'…' if len(last) > 40 else ''}"
        else:
            reply_text = "我在听。"

    # ask_user 裁决：没有派活时问句是主角；派了活时问句降级为附言，
    # 不许问句把已提交的 job 事实盖掉。
    if box.ask:
        question = str(box.ask.get("question") or "").strip()
        options = [{"label": item, "say": item} for item in box.ask.get("options") or []]
        if not jobs:
            status = "ask"
            # 模型常常把方案正文写在调 ask_user 的同一条消息里（那一轮 content），
            # 之后只补一句「问题发给你了」。正文要以那份为准，再把问题接在后面——
            # 不能只剩一句光秃秃的问题（「这个方向你认吗」得有「这个方向」）。
            base = spoken_text or (reply_text if final_text.strip() and reply_text != "我在听。" else "")
            if base and question:
                reply_text = base if question in base else f"{base.rstrip()}\n\n{question}"
            elif question:
                reply_text = question
            elif base:
                reply_text = base
        else:
            status = "queued" if jobs[0].status == "queued" else str(jobs[0].status)
            if question and question not in reply_text:
                reply_text = f"{reply_text.rstrip('。')}。另外想确认一下：{question}"
    elif jobs:
        status = "queued" if jobs[0].status == "queued" else str(jobs[0].status)
    elif box.blocked:
        status = "blocked"
        if reply_text == "我在听。" or (not final_text):
            reply_text = box.blocked[-1] + "。"
    else:
        status = "chat"

    primary = jobs[0] if jobs else None
    reply_song = primary.song_id if primary else (str(song_id) or facts.get("focus_song") or "")

    # 词是结构化内容，不是正文的一部分：这轮刚出词、或正文里原样贴了整段词，
    # 都把词单独给前端画卡，并把正文里那段切掉——否则就是同一条词说两遍。
    lyrics_out = ""
    if primary is not None and primary.action == "lyrics" and primary.status == "done":
        lyrics_out = str((primary.result or {}).get("lyrics") or "")
    if not lyrics_out and reply_song:
        lyrics_out = str(_brief_of(box.store, reply_song).get("lyrics") or "")
    if lyrics_out:
        if _norm_text(lyrics_out) not in _norm_text(reply_text):
            # 正文没贴词：写词轮、或这轮交付了成品，词都要留着——
            # 播放卡里要滚词，缺了就只剩一张空壳；回执轮（keep_lyrics）也要留给歌词卡。
            has_audio = bool(primary is not None and (primary.result or {}).get("audio"))
            keep = (keep_lyrics or has_audio
                    or (primary is not None and primary.action == "lyrics"))
            if not keep:
                lyrics_out = ""
        else:
            reply_text = _strip_lyrics_block(reply_text, lyrics_out) or reply_text

    reply = {
        "text": reply_text,
        "status": status,
        "job_id": primary.id if primary else "",
        "job_ids": [job.id for job in jobs],
        "song_id": reply_song,
        "options": options,
        "attachments": [],
        "lyrics": lyrics_out,
    }
    if primary is not None and primary.status == "done":
        audio = str((primary.result or {}).get("audio") or "")
        if audio:
            reply["attachments"] = [audio]
    plan = {
        "intent": "agent",
        "project_id": box.project_id,
        "song_id": reply["song_id"],
        "params": {},
        "ask": box.ask.get("question", ""),
        "options": options,
        "blocked": "；".join(box.blocked),
        "note": "",
    }
    return {
        "reply": reply,
        "plan": plan,
        "jobs": [job.to_dict() for job in jobs],
        "trace": trace,
        "thoughts": box.notes,
    }


def _stage_note(allow_produce: bool, align_depth: int, allow_lyrics: bool) -> str:
    """告诉模型这一轮处在聊方向的第几步、能做什么不能做什么（配合工具里的硬闸）。"""
    if allow_produce:
        return (
            "本轮阶段：【用户说要开工了】——用户这句明确要求出歌，或正面确认了你「要不要现在出」的提问。"
            "方向已经聊定就可以 produce 或 create_song(start=true)；还有关键信息没定的话，仍然先问再做。"
        )
    if align_depth < ALIGN_MIN_TURNS:
        head = (
            f"本轮阶段：【聊方向·第 {align_depth + 1} 轮】——还没聊够 {ALIGN_MIN_TURNS} 轮来回，这一轮不出歌。"
            "不要调 produce / create_song(start=true)；也不要在 ask_user 的问题或选项里提「出小样 / 出整版 / "
            "试听 / 开唱 / 开工」这类出歌导向的话（系统会拦成 too_early，白费一轮）。"
        )
        if align_depth == 0:
            head += (
                "用户这句没明确要词，这一轮也别 write_lyrics；先别急着建歌。"
                if not allow_lyrics else
                "用户这句明确要词，可以 write_lyrics；但别出歌。"
            )
            return head + (
                "做法：先用一两句话说清楚你要往哪个方向做（情绪 / 曲风 / 人声 / 速度，或词的叙事视角、副歌记忆点），"
                "再用 ask_user 只问一个创作向的问题（故事、画面、情绪、曲风、听感参考），"
                "选项 2–3 个写成具体方向，比如「就要这种怀旧感」「再轻快一点」「换成城市夜晚的视角」。"
            )
        return head + (
            "做法：顺着用户刚回答的内容，把方案再往具体推一步（歌名候选、段落结构、副歌记忆点、编曲或人声细节），"
            "再用 ask_user 问一个最关键的制作向问题（人声 / 节奏 / 时长 / 参考歌），选项写成具体方向；"
            "想先让用户看词，可以给「先把词写出来给我改」这种写词选项。"
        )
    return (
        f"本轮阶段：【可提议开工·第 {align_depth + 1} 轮】——这条想法已经聊了 {align_depth} 轮来回。"
        "如果方向已经清楚：把定下来的方案说清楚，可以问「要不要先出 30 秒小样听听 / 先把词写出来给我改 / 再调调」，"
        "选项里到这一轮才第一次允许出现「先出 30 秒小样听听」「直接出整版」这类话。"
        "注意本轮开工信号是「无」：就算把出歌选项摆出来了，这一轮也别自己 produce——等用户点了或说了开工。"
    )


def _save_align_after_turn(store, project_id: str, out: dict[str, Any], depth_before: int) -> None:
    """记下这条想法聊到第几轮；真开工（出歌）后清零，下一首从头聊。"""
    jobs = out.get("jobs") or []
    try:
        if any(str(job.get("action") or "") in {"start", "demo"} for job in jobs):
            store.clear_align(project_id)
            return
        store.set_align(project_id, {
            "depth": int(depth_before) + 1,
            "song_id": str((out.get("reply") or {}).get("song_id") or ""),
            "at": time.time(),
        })
    except Exception:  # noqa: BLE001 - 对齐进度丢了顶多重新聊，不能拖垮这轮回复
        pass


def run_turn(text: str, *, store, project_id: str, queue, song_id: str = "",
             history: list[dict[str, Any]] | None = None,
             exec_enabled: bool = True) -> dict[str, Any] | None:
    """一句话 → agent 循环 → {reply, plan, jobs, trace}。

    模型不可用或协议出错返回 None（调用方退回规则版）；正常情况永远给 dict。

    开工闸门分两层：
    1) 聊方向阶段（align_depth < ALIGN_MIN_TURNS 且用户没说开工）：ask_user 不许把「出小样/出整版」
       当问题或选项，也不许抢先写词（用户明说要词除外）——工具层硬拦 too_early；
    2) 出歌（produce / create_song(start=true)）任何轮都要用户明确开工信号。
    """
    config = deepseek_config(required=False)
    if config is None:
        return None

    allow_produce = produce_go_signal(text, history)
    align_depth = 0 if allow_produce else _align_depth(store, project_id)
    allow_lyrics = bool(allow_produce or align_depth >= 1 or user_wants_lyrics(text))
    box = Toolbox(store=store, project_id=project_id, queue=queue,
                  exec_enabled=exec_enabled, allow_produce=allow_produce,
                  align_depth=align_depth, allow_lyrics=allow_lyrics)
    system = PROMPT.read_text(encoding="utf-8").strip()
    facts = box._project_facts()
    go_note = _stage_note(allow_produce, align_depth, allow_lyrics)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"当前工程实况（事实，不是台词）：\n{json.dumps(facts, ensure_ascii=False)}"},
        {"role": "system", "content": go_note},
    ]
    for row in (history or [])[-HISTORY_ROWS:]:
        role = str(row.get("role") or "")
        content = str(row.get("text") or row.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    if song_id:
        messages.append({"role": "system", "content": f"用户现在看着的歌：{_short_title(song_id, store)}（{song_id}）"})
    messages.append({"role": "user", "content": text})

    try:
        trace, final_text, spoken = _run_loop(messages, config, box, MAX_ROUNDS)
    except Exception:
        return None

    out = _finalize(box, final_text, trace, facts, str(song_id), spoken=spoken)
    _save_align_after_turn(store, project_id, out, align_depth)
    return out


def run_finish(job, *, store, queue, exec_enabled: bool = True) -> dict[str, Any] | None:
    """回执轮：job 出结果后，把结果再喂一次模型，让它自主答复/补救。

    没有这一轮，用户看到的"出来了/没跑成"是模板话，模型缺席——
    失败后该不该改参数重来、成了该报哪个数据，模型都没机会说。
    这里允许模型最多补一单（max_submits=1），防止回执轮自己套娃。
    """
    config = deepseek_config(required=False)
    if config is None:
        return None

    project_id = str(getattr(job, "project_id", "") or "")
    if not project_id or not store.get_project(project_id):
        return None
    box = Toolbox(store=store, project_id=project_id, queue=queue,
                  exec_enabled=exec_enabled, max_submits=1, allow_produce=False)
    system = PROMPT.read_text(encoding="utf-8").strip()
    facts = box._project_facts()
    result = getattr(job, "result", None) or {}
    receipt = {
        "action": getattr(job, "action", ""),
        "song_id": getattr(job, "song_id", ""),
        "status": getattr(job, "status", ""),
        "stage": getattr(job, "stage", ""),
        "error": getattr(job, "error", None),
        "result": _compact({k: v for k, v in dict(result).items()
                            if k in {"audio", "lyrics", "duration", "lufs",
                                     "integrated_lufs", "true_peak_dbfs", "message",
                                     "detail", "output", "path"}}),
        "params": _compact(getattr(job, "params", {}) or {}),
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "system", "content": f"当前工程实况（事实，不是台词）：\n{json.dumps(facts, ensure_ascii=False)}"},
    ]
    try:
        rows = store.messages(project_id)
    except Exception:  # noqa: BLE001
        rows = []
    for row in (rows or [])[-HISTORY_ROWS:]:
        role = str(row.get("role") or "")
        content = str(row.get("text") or row.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    lyrics_receipt = (
        getattr(job, "action", "") == "lyrics" and getattr(job, "status", "") == "done"
    )
    tail = (
        "按事实回用户：成了就把真实结果说出来（时长、响度、改了什么/结构如何）；"
        "败了就用一句人话说原因和下一步。可以自主调用工具补救一次（换参数重试、"
        "拆轨、出母带），但同一种活这一轮最多派一次，别再重复刚才那个动作。"
        "如果派了补救的活，就照常报「排上了」的事实。"
    )
    if lyrics_receipt:
        tail += (
            "\n这一单是写词回执：正文只写一两句话（改了什么、段落/副歌怎么排的、哪里还能再调），"
            "**不要在正文里复述歌词**——带 [Verse]/[Chorus] 标签的整段词会以歌词卡的形式直接给用户看；"
            "也别把换行压没、把段落挤成一段。"
        )
    messages.append({"role": "user", "content": (
        "刚才那件事有回执了（这是结果，不要再去看队列）：\n"
        + json.dumps(receipt, ensure_ascii=False) + "\n\n" + tail
    )})

    try:
        trace, final_text, spoken = _run_loop(messages, config, box, max(2, MAX_ROUNDS // 2 + 1))
    except Exception:
        return None

    return _finalize(box, final_text, trace, facts, str(getattr(job, "song_id", "") or ""),
                     spoken=spoken,
                     keep_lyrics=getattr(job, "action", "") in {"lyrics", "start", "demo", "tune", "master"})
