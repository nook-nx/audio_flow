"""SongProjectState：局部修改只动给定字段，锁住的字段不动，ACE 编译只有一条线路。"""
from __future__ import annotations

import json

from audio_agent.project_state import SongProjectState


def _state(tmp_path):
    return SongProjectState.create(
        tmp_path / "song-1",
        brief={
            "intent": "江南雨夜，女声",
            "lyrics": "雨落在窗上\n灯还亮着",
            "style": "Mandarin, female vocal, 96 bpm, soft piano",
            "bpm": 96,
            "duration": 40.0,
            "target_voice": "",
        },
    )


def test_patch_only_changes_given_fields(tmp_path):
    state = _state(tmp_path)
    before = dict(state.brief)
    state.patch({"lyrics": "雨落在窗上\n灯还亮着\n风把门推开"}, reason="改副歌")

    assert state.version == 2
    assert state.brief["lyrics"].endswith("风把门推开")
    assert state.brief["style"] == before["style"]
    assert state.brief["bpm"] == before["bpm"]
    assert state.history[-1]["changed"] == {"lyrics": "雨落在窗上\n灯还亮着\n风把门推开"}


def test_locked_field_is_not_changed(tmp_path):
    state = _state(tmp_path)
    state.lock(["bpm"])
    state.patch({"bpm": 120, "duration": 50.0}, reason="只改时长")

    assert state.brief["bpm"] == 96
    assert state.brief["duration"] == 50.0
    assert state.version == 2


def test_compile_is_ace_only_and_syncs_style_bpm(tmp_path):
    state = _state(tmp_path)
    state.patch({"bpm": 80}, reason="放慢")
    payload = state.compile_ace()

    assert payload["engine"] == "ace-step-1.5"
    assert "YuE" not in payload["route"]
    assert "80 bpm" in payload["brief"]["style"]
    assert "96 bpm" not in payload["brief"]["style"]
    assert payload["nodes"]["render"]["seed"] == 20261128


def test_state_round_trips_from_disk(tmp_path):
    state = _state(tmp_path)
    state.patch({"lyrics": "新词"}, reason="改词")
    loaded = SongProjectState.load(tmp_path / "song-1", "song-1")

    assert loaded is not None
    assert loaded.version == state.version == 2
    assert loaded.brief["lyrics"] == "新词"


def test_legacy_distilled_nodes_migrate_to_sft_chain(tmp_path):
    state = _state(tmp_path)
    raw = json.loads(state.state_path.read_text(encoding="utf-8"))
    raw["nodes"]["render"] = {"steps": 8, "seed": 7, "guidance": 1.0}
    raw["nodes"]["codes"]["lm_model"] = "acestep-5Hz-lm-1.7B"
    state.state_path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = SongProjectState.load(tmp_path / "song-1", "song-1")

    assert loaded is not None
    # 预设固化之前的老状态：步数/CFG/shift 迁到契约值
    assert loaded.nodes["render"]["steps"] == 50
    assert loaded.nodes["render"]["guidance"] == 6.0
    assert loaded.nodes["render"]["shift"] == 3.0
    assert loaded.nodes["render"]["seed"] == 7
    assert loaded.nodes["codes"]["lm_model"] == "acestep-5Hz-lm-4B"


def test_preset_render_values_survive_reload(tmp_path):
    state = _state(tmp_path)
    state.apply_render_contract(
        {"steps": 48, "guidance": 6.5, "shift": 3.2, "cover_strength": 0.65},
        reason="preset: 摇滚",
    )
    loaded = SongProjectState.load(tmp_path / "song-1", "song-1")

    assert loaded is not None
    assert loaded.nodes["render"]["steps"] == 48
    assert loaded.nodes["render"]["shift"] == 3.2
    assert loaded.nodes["render"]["cover_strength"] == 0.65


def test_preset_render_values_land_and_stay_locked(tmp_path):
    # 渲染参数由 engine/model_profiles.json 契约给出（预设只锁风格/速度/编制），
    # 预设应用时把契约值经 apply_render_contract 落进 render 节点并锁死。
    state = _state(tmp_path)
    values = {"steps": 48, "guidance": 6.5, "shift": 3.2, "cover_strength": 0.65}
    state.apply_render_contract(values, reason="preset: 摇滚")

    assert state.nodes["render"]["steps"] == 48
    assert state.nodes["render"]["shift"] == 3.2
    assert state.nodes["render"]["cover_strength"] == 0.65
    # 预设写完之后，聊天层再想改这些键就不行
    assert state.patch({"steps": 8, "cover_strength": 0.3}, node="render") == {}
    assert state.nodes["render"]["steps"] == 48


def test_render_quality_params_cannot_be_tuned(tmp_path):
    state = _state(tmp_path)
    before = dict(state.nodes["render"])
    applied = state.patch(
        {"steps": 8, "guidance": 4.0, "shift": 3.0, "cover_strength": 0.3, "seed": 7},
        node="render", reason="AI 试图改质量参数",
    )

    assert applied == {"seed": 7}
    assert state.nodes["render"]["steps"] == before["steps"]
    assert state.nodes["render"]["guidance"] == before["guidance"]
    assert state.nodes["render"]["shift"] == before["shift"]
    assert state.nodes["render"]["cover_strength"] == before["cover_strength"]
