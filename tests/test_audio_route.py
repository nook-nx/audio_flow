"""成品音频路由（`/api/audio`）的边界测试。

这条路由是**文件读取的入口**，所以它的错误方向只有一个：宁可 400，不许
把允许目录之外的东西读出来。三个边界各一条测试：

1. 允许目录内的音频能放，且支持 Range（不支持 Range 的话进度条是假的：
   一拖就从头播）；
2. 允许目录内的**非音频**文件读不到（档案 JSON、谱面都在同一个目录里）；
3. 允许目录之外的音频读不到；
4. 不存在与格式不支持都要显式报错，不许 200 空响应。
"""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from interface.api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import interface.api as mod

    # 把"本项目产物目录"临时指到测试目录，别碰真实 renders。
    monkeypatch.setattr(mod, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("AUDIOFLOW_AUDIO_ROOTS", "")
    return TestClient(app), tmp_path


def _write_wav(path, seconds=0.5):
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 22050
    t = np.arange(0, seconds, 1 / sr)
    sf.write(str(path), 0.3 * np.sin(2 * np.pi * 440 * t), sr)
    return path


def test_audio_inside_project_data_is_served(client):
    c, tmp = client
    target = _write_wav(tmp / "data" / "renders" / "take.wav")
    response = c.get("/api/audio", params={"path": str(target)})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/")
    assert len(response.content) > 1000


def test_audio_supports_range_requests(client):
    c, tmp = client
    target = _write_wav(tmp / "data" / "renders" / "take.wav", seconds=2.0)
    response = c.get(
        "/api/audio", params={"path": str(target)}, headers={"Range": "bytes=0-99"}
    )
    assert response.status_code == 206
    assert len(response.content) == 100


def test_non_audio_file_is_rejected_even_inside_allowed_root(client):
    c, tmp = client
    dossier = tmp / "data" / "runs" / "abc.json"
    dossier.parent.mkdir(parents=True)
    dossier.write_text('{"run_id": "abc"}', encoding="utf-8")
    response = c.get("/api/audio", params={"path": str(dossier)})
    assert response.status_code == 400
    assert "不支持的音频格式" in response.json()["detail"]


def test_audio_outside_allowed_roots_is_rejected(client, tmp_path_factory):
    c, _tmp = client
    outside = tmp_path_factory.mktemp("elsewhere")
    target = _write_wav(outside / "secret.wav")
    response = c.get("/api/audio", params={"path": str(target)})
    assert response.status_code == 400
    assert "不在允许目录内" in response.json()["detail"]


def test_missing_audio_is_404(client):
    c, tmp = client
    target = tmp / "data" / "renders" / "nope.wav"
    target.parent.mkdir(parents=True)
    response = c.get("/api/audio", params={"path": str(target)})
    assert response.status_code == 404


def test_env_var_extends_allowed_roots(client, tmp_path_factory, monkeypatch):
    """真机素材放在项目外时，靠环境变量放行——但仍只放行音频。"""
    c, _tmp = client
    extra = tmp_path_factory.mktemp("external")
    target = _write_wav(extra / "reference.wav")
    monkeypatch.setenv("AUDIOFLOW_AUDIO_ROOTS", str(extra))
    assert c.get("/api/audio", params={"path": str(target)}).status_code == 200
    # 同一目录里的非音频仍然不许读
    (extra / "notes.txt").write_text("x", encoding="utf-8")
    blocked = c.get("/api/audio", params={"path": str(extra / "notes.txt")})
    assert blocked.status_code == 400