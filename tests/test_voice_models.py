"""内置音色元数据：试听片段、展示标签、采样率都从磁盘真实读取。"""
from __future__ import annotations

import json

import numpy as np
import soundfile as sf

from interface import voice


def test_scan_models_reads_builtin_audition(tmp_path, monkeypatch):
    root = tmp_path / "voices"
    folder = root / "晴岚"
    folder.mkdir(parents=True)
    (folder / "qinglan.pth").write_bytes(b"0" * 2048)
    (folder / "qinglan.index").write_bytes(b"0" * 1024)
    sf.write(folder / "audition.wav", np.zeros(24000, dtype=np.float32), 48000)
    (folder / "meta.json").write_text(
        json.dumps(
            {
                "name": "晴岚",
                "label": "女声 · 清亮",
                "builtin": True,
                "source": "builtin",
                "sample_rate": 48000,
                "index_rate": 0.25,
                "order": 2,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("AUDIOFLOW_VOICE_DIR", str(root))
    rows = voice._scan_models()

    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "晴岚"
    assert row["label"] == "女声 · 清亮"
    assert row["builtin"] is True
    assert row["sample_rate"] == 48000
    assert row["index_rate"] == 0.25
    assert row["audition"].endswith("audition.wav")
    assert row["audition_s"] == 0.5
    assert row["index"].endswith("qinglan.index")
