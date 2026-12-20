"""设置接口：本机跑得起来靠什么，以及把 key 填进来。

这一组测试守的是三件事：
1. 状态诚实——没配就说没配，不假装；
2. 密钥只进不出——响应里只有掩码，事件流与档案里一个字都没有；
3. 写盘只改那一行——不能把 `.env` 里别的配置一起覆盖掉。
"""
from __future__ import annotations

import pytest

from interface import api as api_mod
from interface.api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    env = tmp_path / ".env"
    monkeypatch.setenv("AUDIOFLOW_ENV_FILE", str(env))
    # 通用名与旧名都要清掉：进程环境里残留的任何一把 key 都会让"没配"变成"配了"。
    for name in ("CHAT_API_KEY", "CHAT_MODEL", "CHAT_BASE_URL",
                 "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"):
        monkeypatch.delenv(name, raising=False)
    yield TestClient(app)


def test_unconfigured_is_reported_as_unconfigured(client):
    body = client.get("/api/settings").json()
    assert body["deepseek"]["configured"] is False
    assert body["deepseek"]["key_hint"] is None
    assert body["env_file_exists"] is False


def test_key_is_written_and_masked_never_echoed(client, tmp_path, monkeypatch):
    secret = "sk-1234567890abcdef1234567890abcdef"
    res = client.post("/api/settings/deepseek", json={"api_key": secret})
    assert res.status_code == 200, res.text
    # 响应里不能出现明文
    assert secret not in res.text

    saved = (tmp_path / ".env").read_text(encoding="utf-8")
    assert f"DEEPSEEK_API_KEY={secret}" in saved

    body = client.get("/api/settings").json()
    assert body["deepseek"]["configured"] is True
    assert body["deepseek"]["key_hint"] and secret not in body["deepseek"]["key_hint"]
    # 进程内也生效：不然要重启才认，界面会显示"配了但没用"
    import os

    assert os.environ["DEEPSEEK_API_KEY"] == secret
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)


def test_rewriting_the_key_keeps_other_lines(client, tmp_path):
    env = tmp_path / ".env"
    env.write_text("DEEPSEEK_MODEL=deepseek-chat\nOTHER=1\n", encoding="utf-8")

    client.post("/api/settings/deepseek", json={"api_key": "sk-aaaaaaaaaaaaaaaa"})
    text = env.read_text(encoding="utf-8")
    assert "DEEPSEEK_MODEL=deepseek-chat" in text
    assert "OTHER=1" in text
    assert "DEEPSEEK_API_KEY=sk-aaaaaaaaaaaaaaaa" in text

    # 再写一次：替换而不是追加第二行
    client.post("/api/settings/deepseek", json={"api_key": "sk-bbbbbbbbbbbbbbbb"})
    text = env.read_text(encoding="utf-8")
    assert text.count("DEEPSEEK_API_KEY=") == 1
    assert "sk-bbbbbbbbbbbbbbbb" in text


def test_bad_key_shapes_are_refused_before_writing(client, tmp_path):
    assert client.post("/api/settings/deepseek", json={"api_key": "sk-有中文的钥匙abcd"}).status_code == 400
    assert client.post("/api/settings/deepseek", json={"api_key": "sk-abcd efgh ijkl"}).status_code == 400
    assert not (tmp_path / ".env").exists()


def test_test_endpoint_without_key_says_so(client):
    res = client.post("/api/settings/deepseek/test")
    assert res.status_code == 400
    assert "还没配" in res.json()["detail"]