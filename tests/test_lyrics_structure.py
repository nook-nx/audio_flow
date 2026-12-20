"""歌词结构（段落标签 + 换行）不能被吃掉：写词清洗保留标签、回复剥断言不压行。"""
from __future__ import annotations

import json

from core import agent as agent_layer
from core import nlu
from core.lyrics import _clean_lyrics
from core.store import Store

RAW = """**Verse 1**
那天的路灯亮得特别安静
我站在熟悉的路口等你的消息

【副歌】
后来我再也没等过你
说真的那条街我还是绕不过去

[verse 2] 便利店热柜的光映在窗玻璃上
1. 我数着末班车关门的那一下

(Chorus)
后来我再也没等过你
说真的那条街我还是绕不过去
"""


def test_clean_lyrics_keeps_and_normalizes_section_tags():
    out = _clean_lyrics(RAW)
    assert out.splitlines() == [
        "[Verse 1]",
        "那天的路灯亮得特别安静",
        "我站在熟悉的路口等你的消息",
        "[Chorus]",
        "后来我再也没等过你",
        "说真的那条街我还是绕不过去",
        "[Verse 2]",
        "便利店热柜的光映在窗玻璃上",
        "我数着末班车关门的那一下",
        "[Chorus]",
        "后来我再也没等过你",
        "说真的那条街我还是绕不过去",
    ]


def test_clean_lyrics_collapses_duplicate_adjacent_tag_and_drops_notes():
    out = _clean_lyrics("[Chorus]\n[Chorus]\n第一句\n第二句\n创作说明：\n这里写的是告别：\n")
    assert out.splitlines() == ["[Chorus]", "第一句", "第二句"]


def test_strip_claims_keeps_newlines_and_sections():
    text = "改好了。\n\n[Verse 1]\n第一句\n第二句\n\n[Chorus]\n后来我再也没等过你\n"
    assert nlu.strip_claims(text) == text.strip()


def test_strip_claims_drops_only_claim_sentence():
    text = "已经开工了。\n先这样改一版：\n[Verse 1]\n第一句\n"
    out = nlu.strip_claims(text)
    assert "开工" not in out
    assert "先这样改一版：\n[Verse 1]\n第一句" in out
    # 整段都是没背书的断言 → 兜底话，不残留句读
    assert nlu.strip_claims("已经开工了，马上就出完了。") == "我在听。"


def test_guard_redact_keeps_newlines_and_sections():
    from audio_agent import guard

    text = "这句正常。\n我无法生成音频。\n[Verse 1]\n第一句\n第二句"
    out = guard.redact(text)
    assert "无法生成" not in out
    assert "[Verse 1]\n第一句\n第二句" in out
    # 没有禁语时原样返回，不重新拼句读
    plain = "改好了。\n[Verse 1]\n第一句\n"
    assert guard.redact(plain) == plain.strip()


class _Config:
    base_url = "https://api.test/v1"
    model = "test-model"
    api_key = "sk-test"
    timeout = 5.0


class _Job:
    def __init__(self, action: str, sid: str):
        self.id = "j_lyr1"
        self.action = action
        self.song_id = sid
        self.project_id = ""
        self.params = {}
        self.status = "done"
        self.result = {}
        self.stage = "lyrics"
        self.error = None


class _Queue:
    def submit(self, *a, **k):  # pragma: no cover
        raise AssertionError("回执轮不该派活")

    def cancel(self, **k):
        return None

    def snapshot(self):
        return {"running": None, "queue": [], "recent": []}


def _msg(content: str):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _run_receipt(monkeypatch, tmp_path, model_text: str):
    store = Store(tmp_path / "data")
    pid = store.create_project("路灯").id
    song = store.create_song(pid, "路灯")
    lyrics = (
        "[Verse 1]\n那天的路灯亮得特别安静\n我站在熟悉的路口等你的消息\n\n"
        "[Chorus]\n后来我再也没等过你\n说真的那条街我还是绕不过去"
    )
    store.write_json(store.song_dir(song.id) / "brief.json", {"title": "路灯", "lyrics": lyrics})
    job = _Job("lyrics", song.id)
    job.project_id = pid
    job.result = {"title": "路灯", "lyrics": lyrics, "lines": 4}
    script = [_msg(model_text)]

    def _post(url, payload, headers, timeout):
        return script.pop(0)

    monkeypatch.setattr(agent_layer, "_post", _post)
    monkeypatch.setattr(agent_layer, "deepseek_config", lambda required=False: _Config())
    out = agent_layer.run_finish(job, store=store, queue=_Queue())
    return out, lyrics


def test_lyrics_receipt_keeps_structured_lyrics_card(monkeypatch, tmp_path):
    out, lyrics = _run_receipt(monkeypatch, tmp_path, "改好了，段落分开了，副歌两遍一字不差。")
    assert out is not None
    assert out["reply"]["lyrics"] == lyrics
    assert "改好了，段落分开了" in out["reply"]["text"]


def test_lyrics_receipt_strips_pasted_lyrics_but_keeps_prose_format(monkeypatch, tmp_path):
    pasted = "改好了：\n\n" + (
        "[Verse 1] 那天的路灯亮得特别安静\n我站在熟悉的路口等你的消息\n\n"
        "[Chorus]\n后来我再也没等过你\n说真的那条街我还是绕不过去"
    ) + "\n\n有要改的告诉我。"
    out, lyrics = _run_receipt(monkeypatch, tmp_path, pasted)
    assert out is not None
    assert out["reply"]["lyrics"] == lyrics
    text = out["reply"]["text"]
    assert "有要改的告诉我" in text
    assert "那天的路灯" not in text  # 贴进正文的那段剥掉，词交给歌词卡
    assert "[" not in text and "]" not in text


def test_lyrics_receipt_claim_sentence_removed_without_flattening(monkeypatch, tmp_path):
    out, _ = _run_receipt(
        monkeypatch, tmp_path,
        "已经开工了。\n这段只改了副歌第二句。\n这版结构：\n[Verse 1] 那天的路灯亮得特别安静",
    )
    assert out is not None
    text = out["reply"]["text"]
    assert "开工" not in text
    assert "\n" in text and "这段只改了副歌第二句。" in text