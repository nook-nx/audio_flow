"""交互层的硬约束：模型说了不该说的话，就在代码里拦下来。

为什么要有这个文件：提示词只是"大概让它别说"，真正生效的是这里。
之前它说过"这一层碰不到音频""得走生成那边""交给创作落笔"——这些句子
不是措辞问题，是它把自己当成了没有能力的一层。判定与拦截都放在代码里，
命中就让它重说，重说还犯就换成中性模板，绝不把这种话放给人看。
"""
from __future__ import annotations

import re

# 规范里的禁用语：任何一条命中都不许出给人看。
FORBIDDEN = re.compile(
    r"无法生成|不能生成|生成不了|没办法生成|无法(播放|创作音频|出声)|"
    r"(交给|转交|移交)(其他|生成|下游|那边|创作|模块)|"
    r"下游|其他(模块|工具|智能体)|"
    r"这一层(碰不到|动不了|出不了|不管|只负责)|碰不到音频|动不了音频|"
    r"得(靠|走)生成|走生成那边|我只是.{0,4}(文字|语言)|"
    r"我这边(做不了|出不了|动不了)"
)

# 把执行推回用户 / 让用户自己定参数：助手是执行者，这些话不许出口。
DEFER = re.compile(
    r"我不下手|动手的是你|动手的是那边|你自己来|你自己定|你定个数|你来定|"
    r"你看着办|你那边定|我帮你盯着|交给你定"
)
# 评价用户本人 / 嫌用户催：只回应事情，不评价人。
EVALUATE_USER = re.compile(
    r"你话真多|话真多|你话多|话这么多|话痨|别催|催什么|催得|啰嗦|你先别催"
)
# 没有 job 支撑的空答应：只表态、不开工。
EMPTY_PROMISE = re.compile(r"按你说的来|就按你说的|行，这一版|好的这一版|这一版按你说的")

_ALL_FORBIDDEN = re.compile("|".join((FORBIDDEN.pattern, DEFER.pattern,
                                       EVALUATE_USER.pattern, EMPTY_PROMISE.pattern)))

# 真正在做时可以说的话，用来判断"这一轮到底有没有产出"。
DID = re.compile(r"改好|改完|已经改|落进工程|重开|开始做|在跑|出完了|出了")

# 文件名不该出现在回答里：人说“已经有一版成品（mix.wav，74 BPM 民谣）”
# 是在念磁盘，不是在说话。引擎产物、配置、日志名一律换成“成品音频”。
_FILENAME = re.compile(r"[\w\-./\\]*\.(?:wav|mp3|flac|json|jsonl|log|md)\b", re.I)


def strip_files(text: str) -> str:
    """把回答里的文件名换成“成品音频”。只换这一个词，句子其余部分不动。"""
    return _FILENAME.sub("成品音频", str(text or ""))


def violates(text: str) -> str:
    """命中禁用语就返回那句话，没有就空串。"""
    match = _ALL_FORBIDDEN.search(str(text or ""))
    return match.group(0) if match else ""


def redact(text: str, fallback: str = "我在听。") -> str:
    """裁掉命中禁语的句子；一句都不剩就退回中性短句。

    只删出问题的句子，**其余原样保留**——不能按句号/换行拆开再用「。」拼回去：
    那样会把歌词的换行、空行、[Verse]/[Chorus] 段落标签全压成一坨（回复看起来就没结构了）。
    """
    raw = str(text or "")
    if not _ALL_FORBIDDEN.search(raw):
        return raw.strip() or fallback
    parts = re.split(r"([。！？\n]+)", raw)
    kept: list[str] = []
    has_text = False
    for index in range(0, len(parts), 2):
        sentence = parts[index] or ""
        sep = parts[index + 1] if index + 1 < len(parts) else ""
        if sentence.strip() and _ALL_FORBIDDEN.search(sentence):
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
        return fallback
    return result


# ---------------------------------------------------------------- 8.3 校验器
# 规范：提示词只管"大概对"，是否一致由代码判。这里不追求穷尽语料，
# 只把会被人一眼看出来的四种错拦在出口：拿闲聊当歌词、拿歌词当闲聊、
# 歌词里夹合成参数、回复话说过长。

# 歌词字段里不该出现的合成参数（出现在 write_lyrics 就是要合成）
_PARAM = re.compile(
    r"\b\d{2,3}\s*(?:bpm|BPM|拍)\b|BPM|速度|音色|音高|调性|"
    r"母带|响度|采样率|混响|时长\s*\d+|和弦|编曲|鼓点|副歌.*起"
)

# 像歌词：连着几行都是不长的一句。真词的句尾常带逗号句号，
# 所以不再用"行尾不能有标点"判，改看"一行是不是一句能唱的话"。
_LINE_MAX = 32
# 说明句的开头：这类行是解释，不是词
_EXPLAIN = re.compile(
    r"^(要|想|可以|要不要|我再|要不|这样|这版|如果|或者|当|把它|给你|这是|已经|"
    r"等下|下一|唱|出|做成|跟|听|改成|换成|接|放进|单独|这首|那首|长度|速度|风格)"
)


def _verse_like(line: str) -> bool:
    return (
        len(line) >= 4
        and len(line) <= _LINE_MAX
        and not _EXPLAIN.match(line)
        and not re.match(r"^[-*•\d]+[\.、）)]", line)
        and not line.endswith(("：", ":"))
    )


def looks_like_lyrics(text: str) -> bool:
    run = 0
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if _verse_like(line):
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def lyrics_and_prose(text: str) -> tuple[str, str]:
    """把一段话拆成（歌词, 说明）。

    模型常把整首词写进正文。与其靠前端剥，不如在这里就分开：
    词进 lyrics 字段，正文只留能读的一句。词段取最长的那一段连续短句，
    避免把前后两段解释也带进卡片。
    """
    verse: list[list[str]] = []
    prose: list[str] = []
    current: list[str] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        if _verse_like(line):
            current.append(line)
            continue
        if current:
            verse.append(current)
            current = []
        prose.append(line)
    if current:
        verse.append(current)
    if not verse:
        return "", " ".join(prose)
    # 只有单独一行不成词：那多半是句顺口溜式的回答
    blocks = [b for b in verse if len(b) >= 2]
    if not blocks:
        return "", " ".join(prose + [" ".join(b) for b in verse])
    best = max(blocks, key=len)
    rest = [ln for b in verse if b is not best for ln in b]
    return "\n".join(best), " ".join(prose + rest)


def clip(text: str, limit: int) -> str:
    """超长就截在句号处，不留半句。"""
    raw = str(text or "").strip()
    if len(raw) <= limit:
        return raw
    cut = raw[:limit]
    for mark in ("。", "！", "？", "；", ".", "!", "?"):
        pos = cut.rfind(mark)
        if pos >= int(limit * 0.6):
            return cut[: pos + 1]
    return cut.rstrip("，,、 ") + "。"


def check_synth_args(args: dict[str, object]) -> str:
    """合成动作缺词又没指定改哪一版，就是空转。返回原因，通过则空串。"""
    action = str((args or {}).get("action") or "")
    if action not in {"start", "produce"}:
        return ""
    if (args or {}).get("base_song_id"):
        return ""
    brief = (args or {}).get("brief") or {}
    lyrics = ""
    if isinstance(brief, dict):
        lyrics = str(brief.get("lyrics") or "")
    lyrics = lyrics or str((args or {}).get("lyrics") or "")
    if lyrics.strip():
        return ""
    return "要出歌就得先有词：lyrics 空着，也没指定基于哪一版改。"


