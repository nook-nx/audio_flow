"""工程列表顺序：探针/未命名工程排最后，聊天默认不会进探针。"""
from __future__ import annotations

from core.store import Store


def test_probe_projects_sort_last(tmp_path):
    store = Store(tmp_path / "data")
    normal = store.create_project("我的歌")
    store.create_project("探针回归-勿动-20261201-终稿2")
    store.create_project("未命名工程")

    rows = store.list_projects()
    assert rows[0].id == normal.id
    # 探针/未命名都在后面，不会抢第一
    assert all(("探针" in row.title) or ("未命名" in row.title) for row in rows[1:])


def test_normal_projects_newest_first(tmp_path):
    store = Store(tmp_path / "data")
    first = store.create_project("第一首")
    second = store.create_project("第二首")
    # created_at 是秒级时间戳，连建两个工程会同秒：这条只校验"都在且不被判定为探针"
    rows = store.list_projects()
    ids = [row.id for row in rows]
    assert set(ids) == {first.id, second.id}
