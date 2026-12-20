"""曲库必须只收「人点过定稿入库」的那一份，而且入库后跟工程分开存放。"""

from __future__ import annotations

import json

from interface import studio


def _use_tmp_data(monkeypatch, tmp_path):
    monkeypatch.setattr(studio, "data_dir", lambda: tmp_path)


def test_confirm_copies_into_library(monkeypatch, tmp_path):
    _use_tmp_data(monkeypatch, tmp_path)
    wav = tmp_path / "歌.wav"
    wav.write_bytes(b"RIFF")

    assert studio.library_keys() == set()

    first = studio.library_confirm(str(wav), song_id="s1", label="v1", title="歌")
    assert first["ok"] is True
    # 入库＝复制一份进 data/library，曲库自己存自己的
    copy = tmp_path / "library" / first["id"] / "歌.wav"
    assert copy.is_file()
    assert first["audio"] == str(copy.resolve())
    assert studio.library_keys() == {str(wav.resolve()).lower()}
    assert studio.library_audio(str(wav)) == str(copy.resolve())

    # 重复确认同一份音频不该长出第二条
    studio.library_confirm(str(wav), song_id="s1", label="v1", title="歌")
    raw = json.loads((tmp_path / "library" / "index.json").read_text("utf-8"))
    assert len(raw["items"]) == 1


def test_confirm_rejects_missing_file(monkeypatch, tmp_path):
    _use_tmp_data(monkeypatch, tmp_path)
    result = studio.library_confirm(str(tmp_path / "不存在.wav"))
    assert result["ok"] is False
    assert result["error"] == "missing"
    assert studio.library_keys() == set()


def test_remove_drops_copy_only(monkeypatch, tmp_path):
    _use_tmp_data(monkeypatch, tmp_path)
    wav = tmp_path / "work" / "歌.wav"
    wav.parent.mkdir()
    wav.write_bytes(b"RIFF")
    saved = studio.library_confirm(str(wav), title="歌")

    result = studio.library_remove(str(wav))
    assert result["ok"] is True
    # 曲库副本删掉，工程里的工作文件留着
    assert not (tmp_path / "library" / saved["id"]).exists()
    assert wav.is_file()


def test_tracks_marks_and_filters_confirmed(monkeypatch, tmp_path):
    _use_tmp_data(monkeypatch, tmp_path)
    kept = tmp_path / "kept.wav"
    kept.write_bytes(b"RIFF")
    loose = tmp_path / "loose.wav"
    loose.write_bytes(b"RIFF")
    saved = studio.library_confirm(str(kept), title="留着")

    monkeypatch.setattr(
        studio,
        "_scan_workflow_songs",
        lambda: [{"id": "a", "audio": str(kept)}, {"id": "b", "audio": str(loose)}],
    )
    monkeypatch.setattr(studio, "_scan_render_tracks", lambda: [])
    monkeypatch.setattr(studio, "_load_current_project", lambda: None)

    rows = {row["id"]: row for row in studio.list_tracks()}
    assert rows["a"]["confirmed"] is True
    assert rows["a"]["library_audio"] == saved["audio"]
    assert rows["b"]["confirmed"] is False

    only = studio.tracks(confirmed_only=True)
    assert [row["id"] for row in only["tracks"]] == ["a"]
    assert only["library_size"] == 1


def test_pruned_work_file_keeps_library_track(monkeypatch, tmp_path):
    """工程里那份被清了，曲库还得独立站着（对应上架副本）。"""
    _use_tmp_data(monkeypatch, tmp_path)
    wav = tmp_path / "work" / "歌.wav"
    wav.parent.mkdir()
    wav.write_bytes(b"RIFF")
    saved = studio.library_confirm(str(wav), title="歌")
    wav.unlink()

    monkeypatch.setattr(studio, "_scan_workflow_songs", lambda: [])
    monkeypatch.setattr(studio, "_scan_render_tracks", lambda: [])
    monkeypatch.setattr(studio, "_load_current_project", lambda: None)

    rows = studio.list_tracks()
    assert [row["id"] for row in rows] == [f"lib-{saved['id']}"]
    assert rows[0]["audio"] == saved["audio"]
    assert rows[0]["confirmed"] is True
