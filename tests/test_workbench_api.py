"""制作台改版顺带补的回归：改词要把下游标 stale；占用统计不能再因为拿错 store 而 500。"""
from __future__ import annotations

from core import EventBus, Store
from interface import core_api, studio


def test_update_lyrics_marks_downstream_stale(tmp_path, monkeypatch):
    store = Store(tmp_path / "data")
    project = store.create_project("测试工程")
    song = store.create_song(project.id, "起风")
    folder = store.song_dir(song.id)
    store.write_json(folder / "brief.json", {"title": "起风", "lyrics": "旧词", "style": "民谣", "bpm": 90})
    store.write_json(folder / "nodes.json", {"nodes": {
        "brief": {"status": "approved"},
        "codes": {"status": "approved"},
        "render": {"status": "approved"},
        "review": {"status": "approved"},
        "master": {"status": "approved"},
    }})
    store.write_json(folder / "dirkey.json", {"intent": "起风", "lyrics": "旧词"})
    monkeypatch.setattr(core_api, "store", store)
    monkeypatch.setattr(core_api, "bus", EventBus())

    lyrics = "[Verse 1]\n新词一句\n[Chorus]\n新词两句"
    out = core_api.update_lyrics(song.id, core_api.LyricsIn(lyrics=lyrics))
    assert out["ok"] is True
    brief = store.read_json(folder / "brief.json", {})
    assert brief["lyrics"] == lyrics
    assert brief["singable"] == lyrics
    # 词变了，下游配的是旧词：codes/render/review/master 全部作废，brief 自己仍是 approved。
    nodes = store.read_json(folder / "nodes.json", {})["nodes"]
    assert nodes["brief"]["status"] == "approved"
    for name in ("codes", "render", "review", "master"):
        assert nodes[name]["status"] == "stale"
    assert store.read_json(folder / "dirkey.json", {})["lyrics"] == lyrics


def test_studio_usage_ok_with_chat_store(tmp_path, monkeypatch):
    class FakeChatDB:
        def counts(self):
            return {"p1": 1}

    class FakeStore:
        chat_db = FakeChatDB()

        def list_projects(self):
            return []

        def messages(self, pid):
            return []

    monkeypatch.setattr(studio, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(studio, "_read_library", lambda: {})
    monkeypatch.setattr(studio, "_chat_store", lambda: FakeStore())
    out = studio.studio_usage()
    assert out["ok"] is True
    assert isinstance(out["buckets"], list) and out["buckets"]
    assert isinstance(out["songs"], list)