"""定稿入库（`/api/song/confirm`）：人点头这一版才进版本库 + 曲库。

旧聊天会话删掉后，confirm 从 SongChatSession 挪进了 interface/api.py，
这里守住它的几条行为：按音频认版、重复确认给 already、认不出时退回「收进曲库」。
"""
from __future__ import annotations

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from audio_agent.artifact_versions import VersionStore
from interface import api as api_mod
from interface import studio
from interface.api import app


def _setup(tmp_path, monkeypatch):
    data = tmp_path / "data"
    songs = data / "songs"
    song = songs / "s1"
    render = song / "render"
    render.mkdir(parents=True)
    wav = render / "take.wav"
    sf.write(str(wav), 0.2 * np.sin(np.linspace(0, 6.28, 2400)), 24000)
    monkeypatch.setattr(api_mod, "data_dir", lambda: data)
    monkeypatch.setattr(studio, "data_dir", lambda: data)
    store = VersionStore(song / "versions")
    row = store.record(wav, kind="iteration", status="candidate", capability="master", iteration=1)
    return data, wav, store, row


def test_confirm_marks_kept_and_adds_to_library(tmp_path, monkeypatch):
    _data, wav, store, row = _setup(tmp_path, monkeypatch)
    client = TestClient(app)

    res = client.post("/api/song/confirm", json={"project_id": "s1", "audio": str(wav), "title": "试音"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ok"] is True
    assert body["label"] == "v1"
    assert body["library"] is True
    assert store.get(row.version_id).status == "kept"

    again = client.post("/api/song/confirm", json={"project_id": "s1", "audio": str(wav)}).json()
    assert again["ok"] is False and again["error"] == "already"
    assert "已经在库里" in again["message"]


def test_confirm_resolves_song_from_audio_path(tmp_path, monkeypatch):
    """后期工作台只传音频路径：从 data/songs/<sid>/... 认清是哪首。"""
    _data, wav, store, row = _setup(tmp_path, monkeypatch)
    res = TestClient(app).post("/api/song/confirm", json={"audio": str(wav), "title": "试音"})
    assert res.status_code == 200, res.text
    assert res.json()["ok"] is True
    assert store.get(row.version_id).status == "kept"


def test_confirm_unknown_audio_falls_back_to_library(tmp_path, monkeypatch):
    data, _wav, _store, _row = _setup(tmp_path, monkeypatch)
    loose = data / "renders" / "loose.wav"
    loose.parent.mkdir(parents=True)
    sf.write(str(loose), 0.2 * np.sin(np.linspace(0, 6.28, 2400)), 24000)

    body = TestClient(app).post("/api/song/confirm", json={"audio": str(loose), "title": "散曲"}).json()
    assert body["ok"] is True
    assert body["message"] == "已收进曲库。"
    assert body["library"] is True