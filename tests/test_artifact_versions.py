from pathlib import Path

import pytest

from audio_agent.artifact_versions import VersionStore, VersionStoreError


def _wav(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def test_record_is_content_deduped(tmp_path: Path) -> None:
    store = VersionStore(tmp_path / "versions")
    audio = _wav(tmp_path / "a.wav", b"RIFF-a")
    first = store.record(audio, capability="VocalRender", iteration=1)
    second = store.record(audio, capability="VocalRender", iteration=2)
    assert first.version_id == second.version_id
    assert len(store.list()) == 1
    assert first.status == "candidate"


def test_mark_kept_and_rollback_keep_history(tmp_path: Path) -> None:
    store = VersionStore(tmp_path / "versions")
    a = store.record(_wav(tmp_path / "a.wav", b"RIFF-a"), capability="VocalRender")
    b = store.record(_wav(tmp_path / "b.wav", b"RIFF-b"), capability="SeedTrial")
    store.mark(a.version_id, "kept", score=0.72, lyric_clarity=0.71)
    store.mark(b.version_id, "rolled_back", score=0.28, lyric_clarity=0.52)

    kept = store.get(a.version_id)
    rejected = store.get(b.version_id)
    assert kept is not None and kept.status == "kept"
    assert kept.score == 0.72
    assert rejected is not None and rejected.status == "rolled_back"
    # 回滚不删历史：两版都还在，用户能看见哪版被退回。
    assert len(store.list()) == 2
    assert store.current().version_id == a.version_id

    diff = store.compare(a.version_id, b.version_id)
    assert diff["delta"]["score"] == -0.44


def test_corrupt_index_is_explicit_error(tmp_path: Path) -> None:
    root = tmp_path / "versions"
    root.mkdir()
    (root / "index.json").write_text("{not-json", encoding="utf-8")
    store = VersionStore(root)
    with pytest.raises(VersionStoreError):
        store.list()

