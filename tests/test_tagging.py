"""标签写进文件本身：WAV 的 ID3 chunk 能读回，音频数据一个字节都不动。"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from audio_agent.tagging import read_wav_id3, tag_audio


def _wav(tmp_path):
    path = tmp_path / "mix.wav"
    samples = (np.sin(np.linspace(0, 40, 4800)) * 0.1).astype(np.float32)
    sf.write(str(path), np.stack([samples, samples], axis=1), 48000, subtype="PCM_16")
    return path


def test_wav_gets_title_and_lyrics_without_touching_audio(tmp_path):
    path = _wav(tmp_path)
    before, rate = sf.read(str(path), always_2d=True)

    result = tag_audio(
        path, title="没说出口的夏天", lyrics="[Verse]\n晚风把夏天吹进窗",
        artist="AudioFlow", album="暗恋，夏天",
    )
    assert result["ok"] is True

    tags = read_wav_id3(path)
    assert tags["TIT2"] == "没说出口的夏天"
    assert tags["TPE1"] == "AudioFlow"
    assert "晚风把夏天吹进窗" in tags["USLT"]

    after, rate_after = sf.read(str(path), always_2d=True)
    assert rate_after == rate
    assert np.array_equal(before, after)


def test_tagging_twice_replaces_the_chunk(tmp_path):
    path = _wav(tmp_path)
    tag_audio(path, title="第一版", lyrics="旧词")
    tag_audio(path, title="第二版", lyrics="新词")

    tags = read_wav_id3(path)
    assert tags["TIT2"] == "第二版"
    assert "新词" in tags["USLT"]


def test_missing_file_is_reported_not_raised(tmp_path):
    result = tag_audio(tmp_path / "nope.wav", title="x")
    assert result["ok"] is False
    assert "不存在" in result["reason"]
