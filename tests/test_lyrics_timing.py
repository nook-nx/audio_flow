"""逐字时间轴：对齐是纯函数，先把它钉住；转写那一步依赖引擎权重，不在单测里跑。"""
from __future__ import annotations

from interface.lyrics_timing import _lyric_spans, _spread_lines, _word_chars, align


def test_lyric_spans_skips_tags_and_punct():
    spans = _lyric_spans("[Verse 1]\n夏天，没说完\n（和声）\n")
    assert [span["text"] for span in spans] == ["夏天，没说完", "（和声）"]
    assert spans[0]["chars"] == ["夏", "天", "没", "说", "完"]
    assert spans[1]["backing"] is True


def test_word_chars_split_evenly():
    chars = _word_chars([{"w": "你好", "start": 1.0, "end": 1.4}])
    assert [(c, s, e) for c, s, e in chars] == [("你", 1.0, 1.2), ("好", 1.2, 1.4)]


def test_align_maps_matched_chars_and_interpolates_gaps():
    """对齐的合同：每个字都要有时间、整行单调不倒序；没听到的字也不能是 None。

    字级精确插值改成了行内均分 + 乐句锚点（整段漏听时旧插值会把一行拉长
    几十秒），所以这里钉的是「顺序与连续性」合同，不再钉某一个字的精确秒数。
    """
    lyrics = "夏天没说完"
    words = [
        {"w": "夏天", "start": 0.0, "end": 1.0},
        {"w": "说", "start": 2.0, "end": 2.5},
        {"w": "完", "start": 2.5, "end": 3.0},
    ]
    result = align(lyrics, words, duration=3.4)
    line = result["lines"][0]
    assert [c["c"] for c in line["chars"]] == ["夏", "天", "没", "说", "完"]
    starts = [c["start"] for c in line["chars"]]
    ends = [c["end"] for c in line["chars"]]
    # "没" 没被听到，但也必须有时间：不为 None、不倒序、不越界
    assert all(value is not None for value in starts + ends)
    assert starts == sorted(starts)
    assert all(a < b for a, b in zip(starts, ends))
    assert starts[0] == 0.0
    # 起点都落在时长内；行尾允许略微探出（尾音淡出区），但不能整行飘出去
    assert all(0.0 <= value <= 3.4 + 1e-6 for value in starts)
    assert ends[-1] <= 3.4 + 0.6
    assert line["start"] <= line["end"]
    assert result["stats"]["matched"] >= 3


def test_align_tolerates_wrong_words():
    lyrics = "我爱你中国"
    words = [
        {"w": "我", "start": 0.0, "end": 0.3},
        {"w": "爱你", "start": 0.3, "end": 0.9},
        {"w": "祖国", "start": 1.2, "end": 1.8},
    ]
    result = align(lyrics, words, duration=2.0)
    chars = [c for line in result["lines"] for c in line["chars"]]
    assert len(chars) == 5
    starts = [c["start"] for c in chars]
    assert starts == sorted(starts)
    assert result["stats"]["matched"] >= 3


def test_fill_gaps_without_anchors_spreads_evenly():
    # 没有任何 ASR 锚点时按字数在总时长里均匀铺开，不许挤在开头。
    assert _spread_lines([None, None, None], [1, 1, 1], 3.0) == [0.0, 1.0, 2.0]


def test_word_fingerprint_ignores_spacing_and_tags():
    """词指纹只用于判断"词变了没有"：空白和段落标签不该触发重建。"""
    from interface.lyrics_timing import _norm_lyrics

    assert _norm_lyrics("[Verse 1]\n夏天 没说完\n") == _norm_lyrics("夏天没说完")
    assert _norm_lyrics("夏天没说完") != _norm_lyrics("夏天说完了")


def test_invalidate_removes_stale_timing(tmp_path):
    """词改了要能真的把旧时间轴删掉，否则卡片滚的还是旧词。"""
    from interface.lyrics_timing import TIMING_NAME, invalidate, load, timing_path

    path = timing_path(tmp_path)
    path.write_text('{"lines": [{"text": "旧词", "start": 0, "end": 1}]}', encoding="utf-8")
    assert load(tmp_path).get("available") is True
    invalidate(tmp_path)
    assert not (tmp_path / TIMING_NAME).exists()
    assert load(tmp_path).get("available") is False
