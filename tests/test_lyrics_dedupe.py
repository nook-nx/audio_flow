"""词是结构化内容：正文里原样贴的那段要被切掉，且只切整段，不碰半句。"""

from __future__ import annotations

from core.agent import _norm_text, _strip_lyrics_block

LYRICS = "闹钟还没响我就跳下床\n背包拉链一拉就出发\n站牌下风把车票吹得亮"


def test_strip_removes_whole_block_keeps_edges():
    text = (
        "《明天见》的词写好了，12 句，全是往前冲的劲，没碰回忆和离别：。 "
        "闹钟还没响我就跳下床。背包拉链一拉就出发。站牌下风把车票吹得亮。 "
        "词要改哪句跟我说，不改的话我就直接出整版。"
    )
    out = _strip_lyrics_block(text, LYRICS)
    assert "闹钟还没响" not in out
    assert "车票吹得亮" not in out
    assert out.startswith("《明天见》的词写好了")
    assert "词要改哪句跟我说" in out
    # 切完不能留下"离别：。"这种断口
    assert "：。" not in out


def test_strip_leaves_text_without_lyrics_alone():
    text = "《明天见》的词写好了，要改哪句跟我说。"
    assert _strip_lyrics_block(text, LYRICS) == text


def test_strip_ignores_short_lyrics():
    # 太短的词不切，避免误伤正文里同名的短句
    assert _strip_lyrics_block("就这一句。", "就这一句") == "就这一句。"


def test_norm_drops_punctuation_only():
    assert _norm_text("明天见，明天见。") == _norm_text("明天见 明天见")
