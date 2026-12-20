"""词稿与 MIDI 的纯文本工具。

从旧的 `song_pipeline` 里抽出来的三件事，新工作流仍要用：
去段落标记、算稳定的短哈希、把旋律写成 type-0 MIDI。

它们不依赖任何模型/工具，所以放在这里；旧的作曲流水线删除后，
`SongWorkflow` 不该为了三个纯函数继续 import 一份已经废弃的流程。
"""
from __future__ import annotations

import hashlib
import re
import struct
from typing import Any


def _sha(text: str, n: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def _normalize_lines(lyrics: str) -> tuple[str, list[str]]:
    """去掉 [Verse]/[Chorus] 标记行，留下真正要唱的词。

    标记要单独保留：它们对编曲结构有用，但不能进配唱器的字数统计——
    之前把标记当字唱，直接触发了“100 字 vs 91 读音”的硬错误。
    """
    sections: list[str] = []
    lines: list[str] = []
    for raw in str(lyrics or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sections.append(line[1:-1])
            continue
        lines.append(line)
    return "\n".join(lines), sections


# 段尾标点：叙述句几乎都带一个，歌词行基本不带。
_TRAILING_PUNCT = re.compile(r"[。！？；：,.!?;:、，]$")
# 计算歌词行长度时忽略的修饰字符。
_DECOR = re.compile(r"[「」『』（）()\[\]【】\s]")


def lyrics_from_prose(text: str) -> str:
    """从 Agent 的叙述式回复里挑出歌词块。

    讨论阶段（例如「先写一段词我看看」）不建工程、不写 brief，词只出现在
    回复正文里。前端的歌词面板读的是结构化歌词字段，不解析正文，所以这
    类回复的词得在这里捞出来，否则用户看不到成段的词。

    判定刻意保守，宁可漏掉也不把叙述当词：
      - 回复里用 ``` 围起来的块，直接当词稿（人看得懂它是词）；
      - 其余按空行切块，只有连续两行以上才算歌词段；
      - 去掉修饰字符后每行不超过 25 字；
      - 动词尾带句读标点的行占比不超过 1/4。
    单行的解释、带句号的段落、列成清单的说明都会被排除。
    """
    text = str(text or "").strip()
    # 先吃掉围栏块：模型贴词时爱用 ```，叙述和词混在同一个「块」里，
    # 按空行一切就会把整块判成叙述，词就丢了。
    kept: list[str] = []
    fenced = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, flags=re.S)
    for body in fenced:
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        lines = [line for line in lines if not (line.startswith("[") and line.endswith("]"))]
        if len(lines) >= 2:
            kept.append("\n".join(lines))
    rest = re.sub(r"```[a-zA-Z]*\n.*?```", "", text, flags=re.S)

    blocks = re.split(r"\n\s*\n", rest.strip())
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        lengths = [len(_DECOR.sub("", line)) for line in lines]
        if not lengths or max(lengths) > 25:
            continue
        punct = sum(1 for line in lines if _TRAILING_PUNCT.search(line))
        if punct / len(lines) > 0.25:
            continue
        kept.append("\n".join(lines))
    return "\n\n".join(kept)


def _vlq(value: int) -> bytes:
    value = max(0, int(value))
    out = bytearray([value & 0x7F])
    value >>= 7
    while value:
        out.insert(0, 0x80 | (value & 0x7F))
        value >>= 7
    return bytes(out)

