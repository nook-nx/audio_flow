"""Studio 数据层：只把真实文件变成前端能看的数据。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from interface import studio
from interface.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_overview_has_real_tracks_and_presets(client):
    body = client.get("/api/studio/overview").json()
    # 数据目录可能被用户清空（工程/曲库全删），统计只要求字段在，不假定还有歌。
    assert "tracks" in body["stats"] and "songs" in body["stats"]
    assert len(body["presets"]) >= 4
    songs = [track for track in body["tracks"] if track["kind"] == "song"]
    # 作品库跟着磁盘走，断言的是每首歌自己的事实，不绑死某一首。
    for song in songs:
        assert Path(song["audio"]).is_file()
        assert song["duration_s"] and song["duration_s"] > 0
        assert song["genre"]
    # 当前工程指向的是聊天里刚开工的歌时，它还在 data/songs 下（未必已经入库），
    # 也要能对上预览轨。这是软断言：对不上时只是没有 preview_track_id。
    preview = (body["project"] or {}).get("preview_track_id")
    if preview:
        assert preview in {track["id"] for track in body["tracks"]}


def test_song_metadata_comes_from_brief(tmp_path, monkeypatch):
    """data/songs/<song>/render 里的整曲要变成前端的风格 / BPM / 歌词。"""
    song = tmp_path / "data" / "songs" / "s_abc123"
    render = song / "render"
    render.mkdir(parents=True)
    sf.write(str(render / "take.wav"), np.zeros(4800, dtype="float32"), 48000)
    (song / "brief.json").write_text(json.dumps({
        "title": "末班车",
        "genre": "Indie Pop",
        "bpm": 96,
        "lyrics": "秋夜离开一座城市\n末班车开走",
        "style": "Mandarin, female vocal, indie pop, 96 bpm",
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(studio, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(
        studio.lyrics_timing, "status",
        lambda directory: {"state": "ready", "available": True, "stats": None},
    )

    body = TestClient(app).get("/api/studio/overview").json()
    track = next(item for item in body["tracks"] if item["title"] == "末班车")
    assert track["kind"] == "song"
    assert track["source"] == "workflow"
    assert track["genre"] == "Indie Pop"
    assert track["bpm"] == "96"
    assert track["lyrics"] == "秋夜离开一座城市\n末班车开走"
    assert track["duration_s"] == pytest.approx(0.1, abs=0.01)


def test_peaks_come_from_the_audio_file(client):
    body = client.get("/api/studio/overview").json()
    path = body["tracks"][0]["audio"]
    peaks = client.get("/api/studio/peaks", params={"path": path, "bars": 32})
    assert peaks.status_code == 200
    payload = peaks.json()
    assert len(payload["peaks"]) == 32
    assert max(payload["peaks"]) > 0.5
    assert payload["duration_s"] > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="需要 ffmpeg 才能测响度")
def test_loudness_comes_from_ffmpeg(client):
    body = client.get("/api/studio/overview").json()
    path = body["tracks"][0]["audio"]
    response = client.get("/api/studio/loudness", params={"path": path})
    assert response.status_code == 200
    payload = response.json()
    assert payload["integrated_lufs"] < 0
    # 样带是满量级合成音，ffmpeg 的 true peak 含采样间过冲，最多 +0.1 上下；
    # 这里断言的是"响度确实来自 ffmpeg 且数值合理"，不是"样带严格不过载"。
    assert payload["true_peak_dbfs"] <= 0.5


def test_audio_route_allows_song_audio(client):
    body = client.get("/api/studio/overview").json()
    path = body["tracks"][0]["audio"]
    response = client.get("/api/audio", params={"path": path})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/")


def test_peaks_refuses_files_outside_allowed_roots(client):
    response = client.get(
        "/api/studio/peaks",
        params={"path": str(Path(__file__).resolve()), "bars": 16},
    )
    assert response.status_code in (400, 404)


def test_hardware_snapshot_never_blocks_and_marks_state(client, monkeypatch):
    """探测中/失败/成功必须靠 probing 字段区分，接口不能挂在 torch 初始化上。"""
    monkeypatch.setattr(studio, "_HW_CACHE", {"at": 0.0, "ttl": 30.0, "value": None})
    monkeypatch.setattr(studio, "_HW_THREAD", None)
    monkeypatch.setattr(studio, "_ENGINE_PY", Path("C:/__audioflow_missing__/python.exe"))

    import time
    started = time.monotonic()
    body = client.get("/api/studio/hardware").json()
    assert time.monotonic() - started < 2  # 秒回，不等探测线程
    assert body["probing"] is True
    assert body["available"] is False
    assert body["error"] == ""

    # 真实探测跑完（这里解释器不存在，应落到明确失败），状态要从"探测中"变成"失败"。
    studio._probe_hardware()
    body = client.get("/api/studio/hardware").json()
    assert body["probing"] is False
    assert body["available"] is False
    assert body["error"]  # 人能看懂的失败原因，不再是无限"正在探测"

    overview = client.get("/api/studio/overview").json()
    assert "probing" in overview["hardware"]


def test_create_project_writes_real_state_and_stays_empty(client, tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "data_dir", lambda: tmp_path)
    response = client.post("/api/studio/projects", json={"intent": "新的夏日单曲"})
    assert response.status_code == 200
    project = response.json()["project"]
    assert project["project_id"]
    assert project["brief"]["intent"] == "新的夏日单曲"
    assert project["preview_track_id"] is None
    state = tmp_path / "songs" / project["project_id"] / "project" / "state.json"
    assert state.is_file()

    overview = client.get("/api/studio/overview").json()
    assert overview["project"]["project_id"] == project["project_id"]
    assert "preview_track_id" not in overview["project"]
