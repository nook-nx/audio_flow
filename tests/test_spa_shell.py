"""桌面壳同源托管：SPA 回落、接口 404、越界与"没构建"的处理。

这些看着像边角，其实每一条都对应一种"报错指向错误地方"的体验故障：
接口回落成 HTML 会让前端拿着 `<!doctype html>` 去 JSON.parse；
"没构建"如果静默返回空白，人会以为是界面坏了。
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from interface import api


def _client() -> TestClient:
    return TestClient(api.app)


def _fake_dist(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>AudioFlow</title>", encoding="utf-8")
    (dist / "assets").mkdir()
    (dist / "assets" / "app.js").write_text("console.log('flow')", encoding="utf-8")
    return dist


def test_shell_serves_index_and_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_WEB_DIST", _fake_dist(tmp_path))
    client = _client()

    root = client.get("/")
    assert root.status_code == 200
    assert "AudioFlow" in root.text

    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "flow" in asset.text


def test_unknown_path_falls_back_to_shell(tmp_path, monkeypatch):
    """深链（?run=xxx 之外还有路径式深链）不该 404——前端自己决定显示什么。"""
    monkeypatch.setattr(api, "_WEB_DIST", _fake_dist(tmp_path))
    response = _client().get("/some/deep/link")
    assert response.status_code == 200
    assert "AudioFlow" in response.text


def test_api_404_does_not_fall_back_to_html():
    """不存在的接口必须 404 且是 JSON。

    回落成 index.html 的话，前端会把一段 `<!doctype html>` 丢进 JSON.parse，
    报的错指向 `JSON 解析失败`——离真正的原因（路径拼错了）十万八千里。
    """
    response = _client().get("/api/definitely-not-here")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert "没有这个接口" in response.json()["detail"]


def test_missing_build_says_how_to_build_it(tmp_path, monkeypatch):
    """没构建时要明说，而不是给一张白页。"""
    monkeypatch.setattr(api, "_WEB_DIST", tmp_path / "not-built-yet")
    response = _client().get("/")
    assert response.status_code == 503
    assert "npm run build" in response.json()["detail"]


def test_traversal_cannot_escape_dist(tmp_path, monkeypatch):
    """dist 外面是 `.env`（里面是 API key）。够不着才算数。"""
    dist = _fake_dist(tmp_path)
    (tmp_path / "secret.txt").write_text("SK-SECRET", encoding="utf-8")
    monkeypatch.setattr(api, "_WEB_DIST", dist)

    for path in ("/../secret.txt", "/..%2Fsecret.txt", "/assets/../../secret.txt"):
        response = _client().get(path)
        assert "SK-SECRET" not in response.text, f"{path} 逃出了 dist"


def test_parent_watch_is_inert_without_env(monkeypatch):
    """没有 `AUDIOFLOW_PARENT_PID` 时它是纯 no-op。

    这个变量只在桌面壳拉起后端时才有。要是写成无条件启动，跑测试的进程会
    盯着 pytest 的父进程，父进程一换就集体自杀——这种故障极难查。
    """
    monkeypatch.delenv("AUDIOFLOW_PARENT_PID", raising=False)
    api._watch_parent_process()  # 不该抛，也不该起线程