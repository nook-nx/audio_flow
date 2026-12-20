"""ACE-Step 风格预设：参数是结构化字段，中文标签、中文取值。

设计原则和别处一致——预设不附带假的试听文件，它是一组真实会被送进
ACE-Step 的参数；界面按 `FIELDS` 渲染可视化编辑器，保存前先跑一遍
`review()` 做合理性检查（规则先拦硬冲突，再让模型给一段制片意见）。
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from audio_agent.paths import data_dir

# ---------------------------------------------------------------- 参数字段定义
# type: select / range / multi / number / text
FIELDS: list[dict[str, Any]] = [
    {
        "key": "style", "label": "风格类型", "type": "select", "group": "基本",
        "default": "mandarin-pop",
        "hint": "决定整体编制与和声走向，最影响听感的一项。",
        "options": [
            {"value": "mandarin-pop", "label": "华语流行"},
            {"value": "indie-folk", "label": "独立民谣"},
            {"value": "city-pop", "label": "城市流行"},
            {"value": "electronic-pop", "label": "电子流行"},
            {"value": "rnb", "label": "R&B 慢板"},
            {"value": "rock", "label": "摇滚乐队"},
            {"value": "gufeng", "label": "国风古乐"},
            {"value": "jazz", "label": "爵士小乐队"},
            {"value": "edm", "label": "电子舞曲"},
            {"value": "cinematic", "label": "电影配乐"},
            {"value": "lofi", "label": "Lo-Fi 低保真"},
            {"value": "children", "label": "童声儿歌"},
        ],
    },
    {
        "key": "language", "label": "演唱语言", "type": "select", "group": "基本",
        "default": "mandarin",
        "options": [
            {"value": "mandarin", "label": "中文（普通话）"},
            {"value": "cantonese", "label": "粤语"},
            {"value": "english", "label": "英文"},
            {"value": "japanese", "label": "日文"},
            {"value": "instrumental", "label": "纯音乐（不唱）"},
        ],
    },
    {
        "key": "vocal", "label": "人声类型", "type": "select", "group": "基本",
        "default": "auto",
        "options": [
            {"value": "auto", "label": "不指定（跟随歌曲）"},
            {"value": "female", "label": "女声"},
            {"value": "male", "label": "男声"},
            {"value": "duet", "label": "男女对唱"},
            {"value": "child", "label": "童声"},
            {"value": "choir", "label": "合唱"},
            {"value": "none", "label": "无人声"},
        ],
    },
    {
        "key": "bpm", "label": "速度", "type": "range", "group": "基本",
        "min": 50, "max": 200, "step": 1, "unit": "BPM", "default": 96,
        "hint": "慢歌 60–80，抒情中速 85–100，流行快歌 110–130。",
    },
    {
        "key": "key", "label": "调性", "type": "select", "group": "基本",
        "default": "auto",
        "options": [
            {"value": "auto", "label": "自动（按风格挑）"},
            {"value": "C", "label": "C 大调"},
            {"value": "G", "label": "G 大调"},
            {"value": "D", "label": "D 大调"},
            {"value": "A", "label": "A 大调"},
            {"value": "F", "label": "F 大调"},
            {"value": "Bb", "label": "降 B 大调"},
            {"value": "Am", "label": "A 小调"},
            {"value": "Em", "label": "E 小调"},
            {"value": "Dm", "label": "D 小调"},
            {"value": "Bm", "label": "B 小调"},
            {"value": "Fm", "label": "F 小调"},
        ],
    },
    {
        "key": "duration", "label": "时长", "type": "range", "group": "基本",
        "min": 30, "max": 300, "step": 5, "unit": "秒", "default": 180,
        "hint": "ACE-Step 单次生成 3 分钟左右最稳；更长会明显掉细节。",
    },
    {
        "key": "mood", "label": "情绪", "type": "select", "group": "情绪与编曲",
        "default": "gentle",
        "options": [
            {"value": "gentle", "label": "温柔"},
            {"value": "bright", "label": "明媚"},
            {"value": "sad", "label": "忧伤"},
            {"value": "passion", "label": "热烈"},
            {"value": "lazy", "label": "慵懒"},
            {"value": "vast", "label": "辽阔"},
            {"value": "dark", "label": "暗黑"},
            {"value": "healing", "label": "治愈"},
            {"value": "lonely", "label": "孤独"},
            {"value": "nostalgic", "label": "怀旧"},
            {"value": "romantic", "label": "浪漫"},
            {"value": "dreamy", "label": "梦幻"},
            {"value": "calm", "label": "平静"},
            {"value": "tense", "label": "紧张"},
            {"value": "hopeful", "label": "希望"},
            {"value": "sweet", "label": "甜"},
        ],
    },
    {
        "key": "density", "label": "编曲密度", "type": "select", "group": "情绪与编曲",
        "default": "medium",
        "options": [
            {"value": "sparse", "label": "极简"},
            {"value": "medium", "label": "适中"},
            {"value": "rich", "label": "丰满"},
        ],
        "hint": "极简留人声，丰满容易糊；配器越多越该收敛。",
    },
    {
        "key": "instruments", "label": "乐器编制", "type": "multi", "group": "情绪与编曲",
        "max": 5, "default": ["acoustic-guitar", "piano"],
        "hint": "最多选 5 件；再多模型会平均分配音量，声部反而糊。",
        "options": [
            {"value": "acoustic-guitar", "label": "木吉他"},
            {"value": "electric-guitar", "label": "电吉他"},
            {"value": "piano", "label": "钢琴"},
            {"value": "strings", "label": "弦乐"},
            {"value": "synth", "label": "合成器"},
            {"value": "drum-machine", "label": "鼓机"},
            {"value": "bass", "label": "贝斯"},
            {"value": "harmonica", "label": "口琴"},
            {"value": "guzheng", "label": "古筝"},
            {"value": "dizi", "label": "竹笛"},
            {"value": "electronic-drum", "label": "电子鼓"},
        ],
    },
    {
        "key": "sing_style", "label": "唱法", "type": "select", "group": "情绪与编曲",
        "default": "air",
        "options": [
            {"value": "air", "label": "气声近讲"},
            {"value": "clear", "label": "清亮直白"},
            {"value": "husky", "label": "沙哑低声"},
            {"value": "chant", "label": "吟唱"},
            {"value": "rap", "label": "说唱"},
        ],
    },
    {
        "key": "chorus_energy", "label": "副歌能量", "type": "range", "group": "情绪与编曲",
        "min": 1, "max": 10, "step": 1, "default": 6,
        "hint": "1 几乎不抬，10 是全场最响；和主歌差 3–4 格最自然。",
    },
    {
        "key": "ending", "label": "结尾处理", "type": "select", "group": "情绪与编曲",
        "default": "fade",
        "options": [
            {"value": "fade", "label": "淡出"},
            {"value": "clean", "label": "收干净"},
            {"value": "outro", "label": "延长尾奏"},
            {"value": "reverb", "label": "渐弱加混响"},
        ],
    },
    {
        "key": "structure", "label": "结构模板", "type": "select", "group": "结构",
        "default": "verse-chorus",
        "options": [
            {"value": "verse-chorus", "label": "主歌-副歌-主歌-副歌"},
            {"value": "full", "label": "主歌-预副歌-副歌-桥段-副歌"},
            {"value": "short", "label": "短前奏-主歌-副歌"},
            {"value": "hook", "label": "只做副歌循环"},
        ],
    },
    {
        "key": "cfg", "label": "CFG 强度", "type": "range", "group": "高级",
        "min": 1.0, "max": 15.0, "step": 0.5, "default": 6.0,
        "hint": "官方 1.0–15.0，默认 7.0，典型 5.0–9.0；本项目 50 步档用 6.0。",
    },
    {
        "key": "steps", "label": "推理步数", "type": "range", "group": "高级",
        "min": 32, "max": 64, "step": 1, "default": 50,
        "hint": "官方推荐 base 模型 32–64 步（turbo 才是 8 步）；XL SFT 按 50 步固化。",
    },
    {
        "key": "shift", "label": "Shift", "type": "range", "group": "高级",
        "min": 1.0, "max": 5.0, "step": 0.1, "default": 3.0, "decimals": 2,
        "hint": "官方范围 1.0–5.0，推荐 3.0；这是时间步重分布，不是风格旋钮。",
    },
    {
        "key": "cover_strength", "label": "Codes 跟随度", "type": "range", "group": "高级",
        "min": 0.0, "max": 1.0, "step": 0.05, "default": 0.7, "decimals": 2,
        "hint": "官方 audio_cover_strength 0.0–1.0，默认 1.0，改风格时 0.2；"
                "纯文生歌基本不动它。",
    },
    {
        "key": "seed", "label": "随机种子", "type": "number", "group": "高级",
        "min": 0, "max": 4294967295, "step": 1, "default": 0,
        "hint": "0 表示每次随机；想复现某一次就把它固定下来。",
    },
]

_FIELD_BY_KEY = {f["key"]: f for f in FIELDS}

# 内置预设锁定这四个维度；其它维度留给用户要求或生成链路自动编排。
CORE_FIELDS = ("style", "bpm", "instruments", "mood")

# 渲染参数（steps / guidance / shift / audio_cover_strength）不写进预设，理由有据：
#
# · ACE-Step 1.5 官方 INFERENCE / API 文档：
#   - inference_steps：integer，默认 8（那是 turbo 档）；base/SFT 模型 1–200，
#     推荐 32–64，追求最好质量用 64 以上。
#   - guidance_scale：float，默认 7.0，范围 1.0–15.0，典型 5.0–9.0；只对非 turbo
#     模型生效（turbo 里会被强制改成 1.0）。
#   - shift：float，默认 1.0，范围 1.0–5.0，推荐 3.0。
#   - audio_cover_strength：float，默认 1.0，范围 0.0–1.0，改风格时常用 0.2。
#   出处：https://ace-step.github.io/ACE-Step-1.5/en/INFERENCE
#         https://ace-step.github.io/ACE-Step-1.5/en/API
#
# · 本机实际跑的是 XL SFT BF16（base，不是 turbo），契约写在
#   engine/model_profiles.json：50 步 / guidance 6.0 / shift 3.0 / cover 0.7，
#   2026-11-29 在本机 XPU 上试听后固定。这些值落在官方推荐区间内，
#   由 profile 统一给，预设不再逐条编数字——否则风格卡上的 44 步 / 5.2 CFG
#   只是拍脑袋，谁也没测过，却会覆盖掉 profile 契约。


def _label(field: dict[str, Any], value: Any) -> str:
    for option in field.get("options", []):
        if option["value"] == value:
            return str(option["label"])
    return str(value)


def defaults() -> dict[str, Any]:
    return {f["key"]: f.get("default") for f in FIELDS}


def _clean_value(field: dict[str, Any], raw: Any) -> Any:
    kind = field["type"]
    if kind == "select":
        allowed = {o["value"] for o in field["options"]}
        return raw if raw in allowed else field["default"]
    if kind == "range":
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float(field["default"])
        value = max(float(field["min"]), min(float(field["max"]), value))
        rounded = round(value, int(field.get("decimals", 1)))
        return int(rounded) if float(rounded).is_integer() else rounded
    if kind == "number":
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = int(field["default"])
        return max(int(field["min"]), min(int(field["max"]), value))
    if kind == "multi":
        allowed = {o["value"] for o in field["options"]}
        picked = [item for item in (raw if isinstance(raw, (list, tuple)) else []) if item in allowed]
        return picked[: int(field.get("max") or 5)]
    return str(raw)[:200]


def _clean(params: dict[str, Any]) -> dict[str, Any]:
    """按字段定义收敛：不认识的键丢掉，超范围的夹回去，缺省补默认。"""
    out = defaults()
    for key, field in _FIELD_BY_KEY.items():
        if key in params:
            out[key] = _clean_value(field, params[key])
    return out


def _partial_clean(params: dict[str, Any]) -> dict[str, Any]:
    """只保留调用方真正给出的字段，不补默认值。"""
    return {
        key: _clean_value(field, params[key])
        for key, field in _FIELD_BY_KEY.items()
        if key in params
    }


def _num(value: Any) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:g}"


def compose_prompt(params: dict[str, Any]) -> str:
    """把参数写成一句中文编曲指令；只写真实给出的维度。"""
    p = _partial_clean(params)
    parts: list[str] = []
    if "style" in p:
        parts.append(_label(_FIELD_BY_KEY["style"], p["style"]))
    if "language" in p:
        parts.append(_label(_FIELD_BY_KEY["language"], p["language"]))
    if "vocal" in p and p["vocal"] != "auto":
        parts.append(_label(_FIELD_BY_KEY["vocal"], p["vocal"]))
    if "bpm" in p:
        parts.append(f"{_num(p['bpm'])} BPM")
    if p.get("key") and p["key"] != "auto":
        parts.append(f"调性 {_label(_FIELD_BY_KEY['key'], p['key'])}")
    if "mood" in p:
        parts.append(f"情绪{_label(_FIELD_BY_KEY['mood'], p['mood'])}")
    if "density" in p:
        parts.append(f"编曲{_label(_FIELD_BY_KEY['density'], p['density'])}")
    if p.get("instruments"):
        names = "、".join(_label(_FIELD_BY_KEY["instruments"], item) for item in p["instruments"])
        parts.append(f"编制 {names}")
    if p.get("vocal") not in (None, "none", "auto") and p.get("language") != "instrumental" and "sing_style" in p:
        parts.append(f"唱法{_label(_FIELD_BY_KEY['sing_style'], p['sing_style'])}")
    if "chorus_energy" in p:
        parts.append(f"副歌能量 {_num(p['chorus_energy'])}/10")
    if "structure" in p:
        parts.append(f"结构：{_label(_FIELD_BY_KEY['structure'], p['structure'])}")
    if "ending" in p:
        parts.append(f"结尾{_label(_FIELD_BY_KEY['ending'], p['ending'])}")
    if "duration" in p:
        parts.append(f"约 {_num(p['duration'])} 秒")
    tail_bits: list[str] = []
    if "cfg" in p:
        tail_bits.append(f"CFG {_num(p['cfg'])}")
    if "steps" in p:
        tail_bits.append(f"步数 {_num(p['steps'])}")
    if p.get("seed"):
        tail_bits.append(f"种子 {p['seed']}")
    if tail_bits:
        parts.append(f"（{'，'.join(tail_bits)}）")
    return "，".join(parts)


# ---------------------------------------------------------------- 内置预设
_BUILTIN_RAW: list[dict[str, Any]] = [
    {
        "id": "preset-mandarin-indie",
        "name": "流行",
        "category": "华语流行",
        "accent": "volt",
        "description": "木吉他、钢琴和弦乐，96 BPM 的华语独立流行。",
        "tags": ["华语流行", "96 BPM", "木吉他"],
        "params": {
            "style": "mandarin-pop", "bpm": 96,
            "instruments": ["acoustic-guitar", "piano", "strings"],
        },
    },
    {
        "id": "preset-rock",
        "name": "摇滚",
        "category": "摇滚",
        "accent": "magenta",
        "description": "电吉他、贝斯和鼓，124 BPM 的摇滚。",
        "tags": ["摇滚", "124 BPM", "电吉他"],
        "params": {
            "style": "rock", "bpm": 124,
            "instruments": ["electric-guitar", "bass", "drum-machine"],
        },
    },
    {
        "id": "preset-rainy-folk",
        "name": "民谣",
        "category": "民谣",
        "accent": "violet",
        "description": "钢琴、木吉他和口琴，74 BPM 的极简民谣。",
        "tags": ["民谣", "74 BPM", "口琴"],
        "params": {
            "style": "indie-folk", "bpm": 74,
            "instruments": ["piano", "acoustic-guitar", "harmonica"],
        },
    },
    {
        "id": "preset-lofi-focus",
        "name": "Lo-Fi",
        "category": "Lo-Fi",
        "accent": "amber",
        "description": "钢琴、鼓机和贝斯，82 BPM 的低保真循环。",
        "tags": ["Lo-Fi", "82 BPM", "鼓机"],
        "params": {
            "style": "lofi", "bpm": 82,
            "instruments": ["piano", "drum-machine", "bass"],
        },
    },
    {
        "id": "preset-gufeng",
        "name": "古风",
        "category": "国风",
        "accent": "lime",
        "description": "古筝、竹笛和弦乐，慢板国风。",
        "tags": ["国风", "古筝"],
        "params": {
            "style": "gufeng",
            "instruments": ["guzheng", "dizi", "strings"],
        },
    },
    {
        "id": "preset-edm-drop",
        "name": "电子音乐",
        "category": "电子",
        "accent": "magenta",
        "description": "合成器、电子鼓和贝斯，128 BPM 的舞曲。",
        "tags": ["电子", "128 BPM", "合成器"],
        "params": {
            "style": "edm", "bpm": 128,
            "instruments": ["synth", "electronic-drum", "bass"],
        },
    },
    {
        "id": "preset-cinematic",
        "name": "电影配乐",
        "category": "配乐",
        "accent": "violet",
        "description": "弦乐、钢琴和合成器，电影配乐。",
        "tags": ["配乐", "弦乐"],
        "params": {
            "style": "cinematic",
            "instruments": ["strings", "piano", "synth"],
        },
    },
    {
        "id": "preset-city-pop",
        "name": "城市流行",
        "category": "城市流行",
        "accent": "volt",
        "description": "电吉他、合成器和贝斯，108 BPM 的 City Pop。",
        "tags": ["城市流行", "108 BPM", "电吉他"],
        "params": {
            "style": "city-pop", "bpm": 108,
            "instruments": ["electric-guitar", "synth", "bass"],
        },
    },
    {
        "id": "preset-rnb",
        "name": "R&B",
        "category": "R&B",
        "accent": "violet",
        "description": "钢琴、贝斯和鼓机，76 BPM 的慢板 R&B。",
        "tags": ["R&B", "76 BPM", "贝斯"],
        "params": {
            "style": "rnb", "bpm": 76,
            "instruments": ["piano", "bass", "drum-machine"],
            "mood": "gentle",
        },
    },
    {
        "id": "preset-jazz",
        "name": "爵士",
        "category": "爵士",
        "accent": "amber",
        "description": "钢琴、贝斯和鼓，96 BPM 的小乐队爵士。",
        "tags": ["爵士", "96 BPM", "钢琴"],
        "params": {
            "style": "jazz", "bpm": 96,
            "instruments": ["piano", "bass", "drum-machine"],
            "mood": "lazy",
        },
    },
    {
        "id": "preset-electronic-pop",
        "name": "电子流行",
        "category": "电子流行",
        "accent": "cyan",
        "description": "合成器、电子鼓和钢琴，116 BPM 的电子流行。",
        "tags": ["电子流行", "116 BPM", "合成器"],
        "params": {
            "style": "electronic-pop", "bpm": 116,
            "instruments": ["synth", "electronic-drum", "piano"],
            "mood": "bright",
        },
    },
    # ---- 情绪向：一套歌里最常要的那几种心情，风格只用现成的编曲骨架 ----
    {
        "id": "preset-lonely-night",
        "name": "深夜独处",
        "category": "情绪 · 孤独",
        "accent": "violet",
        "description": "钢琴、贝斯和鼓机，70 BPM，适合一个人在夜里写东西。",
        "tags": ["孤独", "70 BPM", "钢琴"],
        "params": {
            "style": "lofi", "bpm": 70,
            "instruments": ["piano", "bass", "drum-machine"],
            "mood": "lonely",
        },
    },
    {
        "id": "preset-nostalgia-tape",
        "name": "怀旧磁带",
        "category": "情绪 · 怀旧",
        "accent": "amber",
        "description": "电吉他、合成器和贝斯，102 BPM，像旧录音机里翻出来的歌。",
        "tags": ["怀旧", "102 BPM", "电吉他"],
        "params": {
            "style": "city-pop", "bpm": 102,
            "instruments": ["electric-guitar", "synth", "bass"],
            "mood": "nostalgic",
        },
    },
    {
        "id": "preset-romance",
        "name": "夜色浪漫",
        "category": "情绪 · 浪漫",
        "accent": "magenta",
        "description": "钢琴、弦乐和贝斯，72 BPM 的慢板情歌。",
        "tags": ["浪漫", "72 BPM", "弦乐"],
        "params": {
            "style": "rnb", "bpm": 72,
            "instruments": ["piano", "strings", "bass"],
            "mood": "romantic",
        },
    },
    {
        "id": "preset-dreamy",
        "name": "漂浮梦境",
        "category": "情绪 · 梦幻",
        "accent": "cyan",
        "description": "合成器、钢琴和贝斯，98 BPM，像半梦半醒。",
        "tags": ["梦幻", "98 BPM", "合成器"],
        "params": {
            "style": "electronic-pop", "bpm": 98,
            "instruments": ["synth", "piano", "bass"],
            "mood": "dreamy",
        },
    },
    {
        "id": "preset-calm-morning",
        "name": "清晨微风",
        "category": "情绪 · 平静",
        "accent": "lime",
        "description": "木吉他和钢琴，80 BPM，极简到只留呼吸。",
        "tags": ["平静", "80 BPM", "木吉他"],
        "params": {
            "style": "indie-folk", "bpm": 80,
            "instruments": ["acoustic-guitar", "piano"],
            "mood": "calm",
        },
    },
    {
        "id": "preset-vast",
        "name": "旷野长风",
        "category": "情绪 · 辽阔",
        "accent": "violet",
        "description": "弦乐、钢琴和合成器，62 BPM，空间拉得很开。",
        "tags": ["辽阔", "62 BPM", "弦乐"],
        "params": {
            "style": "cinematic", "bpm": 62,
            "instruments": ["strings", "piano", "synth"],
            "mood": "vast",
        },
    },
    {
        "id": "preset-tense",
        "name": "暗涌",
        "category": "情绪 · 紧张",
        "accent": "magenta",
        "description": "弦乐、合成器和鼓机，一直绷着不松。",
        "tags": ["紧张", "鼓机"],
        "params": {
            "style": "cinematic",
            "instruments": ["strings", "synth", "drum-machine"],
            "mood": "tense",
        },
    },
    {
        "id": "preset-hopeful",
        "name": "向阳",
        "category": "情绪 · 希望",
        "accent": "volt",
        "description": "钢琴、弦乐和木吉他，102 BPM，副歌往上走不撒狗血。",
        "tags": ["希望", "102 BPM", "钢琴"],
        "params": {
            "style": "mandarin-pop", "bpm": 102,
            "instruments": ["piano", "strings", "acoustic-guitar"],
            "mood": "hopeful",
        },
    },
    {
        "id": "preset-downpour",
        "name": "暴雨",
        "category": "情绪 · 热烈",
        "accent": "magenta",
        "description": "电吉他、贝斯和鼓，140 BPM，从头推到尾。",
        "tags": ["热烈", "140 BPM", "电吉他"],
        "params": {
            "style": "rock", "bpm": 140,
            "instruments": ["electric-guitar", "bass", "drum-machine"],
            "mood": "passion",
        },
    },
    {
        "id": "preset-sweet",
        "name": "甜系日常",
        "category": "情绪 · 甜",
        "accent": "lime",
        "description": "钢琴、木吉他和贝斯，110 BPM，轻快不腻。",
        "tags": ["甜", "110 BPM", "钢琴"],
        "params": {
            "style": "mandarin-pop", "bpm": 110,
            "instruments": ["piano", "acoustic-guitar", "bass"],
            "mood": "sweet",
        },
    },
]


def _custom_path() -> Path:
    return data_dir() / "state" / "presets.json"


def _read_custom() -> list[dict[str, Any]]:
    path = _custom_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in raw if isinstance(item, dict) and item.get("id")] if isinstance(raw, list) else []


def _write_custom(rows: list[dict[str, Any]]) -> None:
    path = _custom_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _decorate(item: dict[str, Any], source: str) -> dict[str, Any]:
    raw = item.get("params") or {}
    if source == "builtin":
        # 内置预设只输出风格 / 速度 / 乐器，绝不把默认的人声、时长、渲染参数带出去。
        params = _partial_clean({key: raw[key] for key in CORE_FIELDS if key in raw})
    else:
        params = _clean(raw)
    row = dict(item)
    row["params"] = params
    row["prompt"] = str(item.get("prompt") or compose_prompt(params))
    row["source"] = source
    row["summary"] = compose_prompt(params)
    return row


def list_presets() -> list[dict[str, Any]]:
    """内置 + 自定义，副本返回，避免调用方改到模块级常量。"""
    builtin = [_decorate(dict(item), "builtin") for item in _BUILTIN_RAW]
    custom = [_decorate(dict(item), "custom") for item in _read_custom()]
    return builtin + custom


def match_intent(text: str) -> dict[str, Any] | None:
    """从一句人话里认出用户点名的预设。

    用户说「出一首男声民谣」，曲风就已经指定了，参数该由预设给，
    而不是让模型自由编一套风格串再挂上去。

    命中顺序按可信度排：名字/关键词最硬，分类次之，tags 最软。
    同一层里取命中最长的那条；打平就按内置顺序取第一条——顺序固定，
    同样的句子永远落到同一个预设，不会这次民谣、下次摇滚。
    乐器名（钢琴、木吉他…）和「70 BPM」这类 tag 不当关键词：
    它们几乎每首都会出现在句子里，拿它匹配等于随机。
    """
    raw = str(text or "").lower()
    if not raw:
        return None
    best: tuple[int, int, int, dict[str, Any]] | None = None
    for order, item in enumerate(list_presets()):
        params = item.get("params") or {}
        layers = (
            (3, [str(item.get("name") or "")] + _keywords_of(item)),
            (2, [str(item.get("category") or "")]),
            (1, _soft_tags(item, params)),
        )
        for weight, keys in layers:
            for key in keys:
                needle = str(key or "").strip().lower()
                if len(needle) < 2:
                    continue
                if needle not in raw:
                    continue
                score = (weight, len(needle), -order)
                if best is None or score > best[:3]:
                    best = (*score, item)
    return best[3] if best else None


# 情绪/场景词：这些才是人真正会说的“要什么感觉”。
# 内置预设没单独写关键词时，名字和分类就够用；情绪向的预设靠这张表。
_KEYWORDS: dict[str, list[str]] = {
    "preset-lonely-night": ["深夜", "独处", "一个人", "夜里", "孤独", "失眠", "空房间"],
    "preset-nostalgia-tape": ["怀旧", "老歌", "回忆", "磁带", "复古", "旧时光"],
    "preset-romance": ["浪漫", "情歌", "夜色", "心动", "表白", "约会"],
    "preset-dreamy": ["梦幻", "梦境", "漂浮", "空灵", "迷幻", "半梦半醒"],
    "preset-calm-morning": ["清晨", "早晨", "平静", "安静", "微风", "晨光"],
    "preset-vast": ["辽阔", "旷野", "长风", "大气", "史诗", "山河", "远方"],
    "preset-tense": ["紧张", "暗涌", "悬疑", "压迫", "紧绷", "不安"],
    "preset-hopeful": ["希望", "向阳", "励志", "向上", "重新开始"],
    "preset-downpour": ["暴雨", "爆发", "猛烈", "嘶吼", "宣泄", "失控"],
    "preset-sweet": ["甜", "甜蜜", "可爱", "轻快", "元气", "小情歌"],
}

_INSTRUMENT_WORDS = {
    "钢琴", "木吉他", "电吉他", "贝斯", "鼓", "鼓机", "电子鼓",
    "弦乐", "合成器", "古筝", "竹笛", "口琴", "管风琴", "萨克斯",
}


def _keywords_of(item: dict[str, Any]) -> list[str]:
    return list(_KEYWORDS.get(str(item.get("id") or ""), []))


def _soft_tags(item: dict[str, Any], params: dict[str, Any]) -> list[str]:
    """tags 只在名字、分类、关键词都没命中时才用，且剔掉乐器和速度。"""
    out: list[str] = []
    for tag in item.get("tags") or []:
        text = str(tag or "").strip()
        if not text or "bpm" in text.lower() or text in _INSTRUMENT_WORDS:
            continue
        out.append(text)
    return out


def resolve(token: str) -> dict[str, Any] | None:
    """按 id / 名字 / 关键词找预设；模型直接把名字传回来时用它。"""
    want = str(token or "").strip()
    if not want:
        return None
    for item in list_presets():
        if str(item.get("id") or "") == want or str(item.get("name") or "") == want:
            return item
    return match_intent(want)


def keyword_note() -> str:
    """给模型看的关键词表：命中就用这一条，别自己编风格串。"""
    lines: list[str] = []
    for item in list_presets():
        params = dict(item.get("params") or {})
        style = compose_style(params) if params else str(item.get("summary") or "")
        keys = [str(item.get("name") or "")] + _keywords_of(item)
        uniq = list(dict.fromkeys(k for k in keys if k))
        lines.append(
            f"- {item.get('name')}（{str(item.get('id'))}）｜关键词：{'、'.join(uniq)}｜{style}"
        )
    return "\n".join(lines)


def compose_style(params: dict[str, Any]) -> str:
    """只保留编曲描述的那一段，去掉尾部 CFG/步数——那是渲染参数，不是风格。"""
    prompt = compose_prompt(params)
    return re.sub(r"（CFG.*?）\s*$", "", prompt).strip()


def to_brief(params: dict[str, Any]) -> dict[str, Any]:
    """把预设翻译成 brief；只写预设真正给出的字段，未给出的维度保持原值。"""
    p = _partial_clean(params)
    brief: dict[str, Any] = {}
    if "style" in p:
        brief["style"] = compose_style(p)
    if "bpm" in p:
        brief["bpm"] = int(p["bpm"])
    if "duration" in p:
        brief["duration"] = int(p["duration"])
    if "vocal" in p and p["vocal"] != "auto":
        vocal = _label(_FIELD_BY_KEY["vocal"], p["vocal"])
        singing = p["vocal"] != "none" and p.get("language") != "instrumental"
        brief["target_voice"] = vocal if singing else ""
    if p.get("key") and p["key"] != "auto":
        brief["key"] = str(p["key"])
    return brief


def to_nodes(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """预设里固化的渲染参数写进 render 节点：步数/CFG/shift/cover 跟着风格走。"""
    p = _partial_clean(params)
    from audio_agent.project_state import DEFAULT_NODES  # 避免模块级循环引用

    render: dict[str, Any] = {}
    if "cfg" in p:
        render["guidance"] = round(float(p["cfg"]), 1)
    if "steps" in p:
        render["steps"] = int(p["steps"])
    if "shift" in p:
        render["shift"] = round(float(p["shift"]), 2)
    if "cover_strength" in p:
        render["cover_strength"] = round(float(p["cover_strength"]), 2)
    if "seed" in p:
        render["seed"] = int(p["seed"]) or int(DEFAULT_NODES["render"]["seed"])
    return {"render": render} if render else {}


def get(preset_id: str) -> tuple[dict[str, Any], str]:
    item, source = _find(preset_id)
    if item is None:
        raise KeyError(preset_id)
    return _decorate(item, source), source


def schema() -> dict[str, Any]:
    groups: list[str] = []
    for field in FIELDS:
        if field["group"] not in groups:
            groups.append(field["group"])
    return {"fields": FIELDS, "groups": groups, "defaults": defaults()}


def _find(preset_id: str) -> tuple[dict[str, Any] | None, str]:
    for item in _BUILTIN_RAW:
        if item["id"] == preset_id:
            return dict(item), "builtin"
    for item in _read_custom():
        if item["id"] == preset_id:
            return dict(item), "custom"
    return None, ""


def create(payload: dict[str, Any]) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("预设得有个名字")
    row = {
        "id": f"preset-{uuid.uuid4().hex[:10]}",
        "name": name[:40],
        "category": str(payload.get("category") or "自定义")[:20],
        "accent": str(payload.get("accent") or "volt"),
        "description": str(payload.get("description") or "")[:200],
        "tags": [str(tag)[:12] for tag in (payload.get("tags") or [])][:6],
        "params": _clean(payload.get("params") or {}),
        "created_at": round(time.time(), 3),
        "updated_at": round(time.time(), 3),
    }
    rows = _read_custom()
    rows.append(row)
    _write_custom(rows)
    return _decorate(row, "custom")


def update(preset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    rows = _read_custom()
    for index, row in enumerate(rows):
        if row["id"] != preset_id:
            continue
        merged = dict(row)
        for key in ("name", "category", "description", "accent"):
            if key in payload:
                merged[key] = str(payload[key])[:200]
        if isinstance(payload.get("tags"), list):
            merged["tags"] = [str(tag)[:12] for tag in payload["tags"]][:6]
        if isinstance(payload.get("params"), dict):
            merged["params"] = _clean(payload["params"])
        merged["updated_at"] = round(time.time(), 3)
        rows[index] = merged
        _write_custom(rows)
        return _decorate(merged, "custom")
    raise KeyError(preset_id)


def delete(preset_id: str) -> bool:
    rows = _read_custom()
    rest = [row for row in rows if row["id"] != preset_id]
    if len(rest) == len(rows):
        return False
    _write_custom(rest)
    return True


# ---------------------------------------------------------------- 合理性检查
_STYLE_BPM = {
    "indie-folk": (60, 110),
    "mandarin-pop": (80, 135),
    "city-pop": (100, 125),
    "rnb": (60, 100),
    "rock": (100, 160),
    "gufeng": (65, 105),
    "jazz": (60, 130),
    "edm": (120, 140),
    "lofi": (65, 90),
    "children": (95, 130),
    "cinematic": (55, 95),
    "electronic-pop": (95, 130),
}

_STYLE_INSTRUMENTS = {
    "gufeng": {"guzheng", "dizi", "strings", "piano"},
    "edm": {"synth", "electronic-drum", "bass", "drum-machine"},
    "lofi": {"piano", "drum-machine", "bass", "synth"},
    "cinematic": {"strings", "piano", "synth"},
    "indie-folk": {"acoustic-guitar", "piano", "harmonica", "strings"},
}


def _issue(level: str, field: str, message: str, fix: str) -> dict[str, str]:
    label = _FIELD_BY_KEY.get(field, {}).get("label", field)
    return {"level": level, "field": field, "label": label, "message": message, "fix": fix}


def review(params: dict[str, Any], use_model: bool = True) -> dict[str, Any]:
    """规则先拦硬冲突，再让模型给一段制片意见（模型不在就只给规则结论）。"""
    p = _clean(params)
    issues: list[dict[str, str]] = []
    score = 100

    # 语言 / 人声 / 唱法三者的矛盾
    if p["language"] == "instrumental" and p["vocal"] not in ("none", "auto"):
        issues.append(_issue("error", "vocal", "选了纯音乐，但又指定了人声，模型会给出含糊的结果。",
                             "把「人声类型」改成「无人声」，或者把语言换成中文/英文。"))
        score -= 25
    if p["language"] != "instrumental" and p["vocal"] == "none":
        issues.append(_issue("error", "vocal", "选了无人声，但演唱语言不是纯音乐，出歌会只剩伴奏。",
                             "要么把语言改成「纯音乐（不唱）」，要么挑一个真实人声。"))
        score -= 25
    if p["vocal"] == "child" and p["sing_style"] in {"husky", "rap"}:
        issues.append(_issue("warn", "sing_style", "童声配沙哑/说唱，音色容易失真。",
                             "童声建议用「清亮直白」或「吟唱」。"))
        score -= 10

    # 速度区间（没给速度的预设不参与这一项检查）
    span = _STYLE_BPM.get(p["style"])
    if "bpm" in p and span and not span[0] <= p["bpm"] <= span[1]:
        low, high = span
        direction = "偏快" if p["bpm"] > high else "偏慢"
        issues.append(_issue("warn", "bpm", f"{_label(_FIELD_BY_KEY['style'], p['style'])}常见区间是 {low}–{high} BPM，当前 {p['bpm']} 偏{direction}。",
                             f"把速度调到 {int((low + high) / 2)} BPM 附近，或者换一个风格。"))
        score -= 12
    if "bpm" in p and (p["bpm"] < 45 or p["bpm"] > 185):
        issues.append(_issue("error", "bpm", f"{p['bpm']} BPM 超出模型稳定输出的范围。",
                             "落在 50–185 BPM 之间，超出部分可以用工程里的变速补。"))
        score -= 15

    # 时长
    if p["duration"] < 45:
        issues.append(_issue("warn", "duration", f"{p['duration']} 秒放不下「{_label(_FIELD_BY_KEY['structure'], p['structure'])}」这套结构。",
                             "至少给到 90 秒，或者把结构换成「只做副歌循环」。"))
        score -= 10
    if p["duration"] > 240:
        issues.append(_issue("warn", "duration", f"{p['duration']} 秒已经超过单次生成最稳的长度，后半段细节会掉。",
                             "拆成两段各 2 分钟左右，在工程里拼接。"))
        score -= 10
    if p["structure"] == "hook" and p["duration"] > 150:
        issues.append(_issue("warn", "structure", "只做副歌循环却要 2 分半以上，会重复得很明显。",
                             "循环类建议 60–120 秒。"))
        score -= 8

    # 编制
    if len(p["instruments"]) > 4 and p["density"] == "sparse":
        issues.append(_issue("warn", "instruments", f"极简编曲却选了 {len(p['instruments'])} 件乐器，声部会互相挤。",
                             "极简留 2–3 件（人声之外），把其余挪到下一版。"))
        score -= 10
    if len(p["instruments"]) > 5:
        issues.append(_issue("error", "instruments", "乐器超过 5 件，单次生成会平均分配音量，整体发糊。",
                             "压到 5 件以内，剩下的用后期叠。"))
        score -= 12
    allowed = _STYLE_INSTRUMENTS.get(p["style"])
    if allowed and p["instruments"] and not set(p["instruments"]) & allowed:
        issues.append(_issue("warn", "instruments", f"这组配器和「{_label(_FIELD_BY_KEY['style'], p['style'])}」不太常见。",
                             f"可以试试：{'、'.join(_label(_FIELD_BY_KEY['instruments'], item) for item in list(allowed)[:3])}。"))
        score -= 8

    # 情绪 / 能量
    if p["mood"] in {"passion", "bright"} and p["chorus_energy"] <= 3:
        issues.append(_issue("warn", "chorus_energy", "情绪是热烈的，副歌能量却压得很低，听感会拧巴。",
                             "把副歌能量抬到 7 以上，或者把情绪改成温柔/慵懒。"))
        score -= 8
    if p["mood"] in {"sad", "dark"} and p["chorus_energy"] >= 9:
        issues.append(_issue("note", "chorus_energy", "忧伤/暗黑的情绪配满格副歌，容易变成嘶吼。",
                             "5–7 格更贴，想爆发就留给桥段后的最后一遍。"))
        score -= 4

    # 高级参数：区间照 ACE-Step 1.5 官方文档，不是拍脑袋
    # （base 模型推荐 32–64 步、guidance 典型 5.0–9.0、shift 推荐 3.0）
    if p["steps"] < 32:
        issues.append(_issue("warn", "steps", f"{p['steps']} 步低于官方 base 推荐的 32 步下限，细节会糊。",
                             "32–64 之间取；本项目 XL SFT 固定 50 步。"))
        score -= 10
    if p["steps"] > 64:
        issues.append(_issue("note", "steps", f"{p['steps']} 步超过官方推荐的 64 步，收益很小、时间翻倍。",
                             "回到 50 步即可。"))
        score -= 4
    if p["cfg"] < 5.0:
        issues.append(_issue("note", "cfg", f"CFG {p['cfg']} 低于官方典型区间 5.0–9.0，容易不贴描述。",
                             "抬到 6 左右再听。"))
        score -= 4
    if p["cfg"] > 9.0:
        issues.append(_issue("note", "cfg", f"CFG {p['cfg']} 超过官方典型上限 9.0，容易发硬、人声发破。",
                             "降回 6–7。"))
        score -= 6
    if abs(float(p.get("shift") or 3.0) - 3.0) > 1.0:
        issues.append(_issue("note", "shift", f"Shift {p.get('shift')} 偏离官方推荐值 3.0 较多。",
                             "除特殊风格外保持 3.0。"))
        score -= 4

    score = max(0, min(100, score))
    level = "bad" if any(i["level"] == "error" for i in issues) else ("warn" if issues else "ok")

    ai_note = ""
    if use_model:
        try:
            ai_note = _model_note(p)
        except Exception:  # noqa: BLE001 - 模型不在就只给规则结论
            ai_note = ""

    return {
        "score": score,
        "level": level,
        "issues": issues,
        "ai_note": ai_note,
        "checked_at": round(time.time(), 3),
    }


def _model_note(params: dict[str, Any]) -> str:
    from audio_agent.config import deepseek_config
    from core.chat import _post

    config = deepseek_config(required=False)
    if config is None:
        return ""
    brief = compose_prompt(params)
    system = (
        "你是华语流行音乐的制作人。用户给你一组 ACE-Step 生成参数，"
        "请用两三句中文指出这组参数最可能出问题的地方，并给一个具体的改法。"
        "不要复述参数，不要列优点，不要客套，不要超过 120 字。"
    )
    data = _post(
        config.base_url.rstrip("/") + "/chat/completions",
        {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": brief},
            ],
            "temperature": 0.4,
            "max_tokens": 300,
            "stream": False,
        },
        {"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}"},
        config.timeout,
    )
    choices = data.get("choices") or []
    message = (choices[0].get("message") if choices else None) or {}
    return str(message.get("content") or "").strip()[:300]


def palette() -> dict[str, Any]:
    return {
        "presets": list_presets(),
        "schema": schema(),
    }
