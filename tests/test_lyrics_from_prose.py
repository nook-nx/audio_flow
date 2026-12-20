"""讨论阶段歌词提取：只捞成段的短句，叙述不得混进歌词面板。"""
from audio_agent.song_text import lyrics_from_prose


def test_picks_lyric_blocks_and_drops_prose():
    text = (
        "改好了，把「一起生活」的东西都拿掉了——没有冰，也没有数呼吸。\n\n"
        "你从图书馆出来 路灯刚亮起\n"
        "末班车还有七分钟 我们走慢一点\n"
        "你说今天的题 又错在同一行\n\n"
        "温馨的落点都在「走慢一点」上，没有同住也能成立。\n\n"
        "你看这段要不要再短一点——定了我就做一版。\n"
    )
    out = lyrics_from_prose(text)
    assert "你从图书馆出来" in out
    assert "走慢一点" in out
    assert "改好了" not in out
    assert "温馨的落点" not in out
    assert "要不要再短" not in out


def test_keeps_section_tags():
    text = (
        "先给你一段：\n\n"
        "[Verse]\n"
        "晚风把夏天吹进窗\n"
        "试卷最后一页还没写完\n\n"
        "[Chorus]\n"
        "没说出口的夏天\n"
        "留在旧单车后面\n\n"
        "你看看这个方向对不对。\n"
    )
    out = lyrics_from_prose(text)
    assert "[Verse]" in out
    assert "[Chorus]" in out
    assert "没说出口的夏天" in out
    assert "先给你一段" not in out


def test_single_line_and_punctuated_lines_are_not_lyrics():
    # 单行解释、带句号的说明都不算歌词
    assert lyrics_from_prose("这是一句解释。") == ""
    assert lyrics_from_prose("第一句说明。\n第二句说明。") == ""
    assert lyrics_from_prose("") == ""


def test_long_lines_are_treated_as_prose():
    text = (
        "我们把整段对话里所有关于风格的描述都整理了一遍，"
        "然后逐句对照你给的原词。\n"
        "这句话同样非常长，明显不是用来唱的歌词行。\n"
    )
    assert lyrics_from_prose(text) == ""
