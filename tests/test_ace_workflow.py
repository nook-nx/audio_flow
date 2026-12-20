"""ACE node pipeline: cache, invalidation, and single-node reruns.

These tests use a fake engine on purpose. The real engine has its own smoke
test; these assertions are about the graph contract, not about waiting six
minutes for a 193s song.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from audio_agent.ace_workflow import AceWorkflow, NODES


class FakeEngine:
    def __init__(self) -> None:
        self.render_calls = 0
        self.codes_calls = 0
        self.stop_calls = 0

    def codes(self, **kwargs):
        self.codes_calls += 1
        return {
            "lm_model": "acestep-5Hz-lm-4B",
            "audio_codes": "<|audio_code_1|>" * 8,
            "codes_len": 8 * 16,
            "codes_count": 8,
        }

    def render(self, **kwargs):
        self.render_calls += 1
        out = Path(kwargs["output_dir"]) / "render.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out), np.zeros(48000, dtype=np.float32), 48000)
        return {
            "audio": str(out), "duration_s": 1.0,
            "model": "acestep-v15-xl-sft-bf16",
        }

    def stop(self):
        self.stop_calls += 1


def _workflow(tmp_path: Path) -> tuple[AceWorkflow, FakeEngine]:
    engine = FakeEngine()
    workflow = AceWorkflow(
        tmp_path, engine=engine,
        asr=object(), stems=object(), delivery=object(), master_eq=object(),
    )
    return workflow, engine


def _render(workflow: AceWorkflow):
    return workflow.run(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        style="Mandarin, female vocal, 96 bpm", bpm=96, seed=11,
        stop_after="render",
    )


def test_same_inputs_reuse_codes_and_render(tmp_path):
    workflow, engine = _workflow(tmp_path)
    first = _render(workflow)
    second = _render(workflow)
    assert first.audio == second.audio
    # The LM now runs inside render; the codes node is a cached manifest seam.
    assert engine.render_calls == 1


def test_render_seed_only_reruns_render(tmp_path):
    workflow, engine = _workflow(tmp_path)
    _render(workflow)
    result = workflow.tune(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        node="render", params={"seed": 12}, rerun_downstream=False,
    )
    assert result["status"] == "approved"
    assert engine.render_calls == 2
    assert result["audio"].endswith(".wav")


def test_codes_temperature_invalidates_render_on_next_run(tmp_path):
    workflow, engine = _workflow(tmp_path)
    _render(workflow)
    workflow.tune(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        node="codes", params={"temperature": 1.0}, rerun_downstream=False,
    )
    _render(workflow)
    rows = workflow.node_rows(next(tmp_path.iterdir()))
    codes_row = next(row for row in rows if row["name"] == "codes")
    assert codes_row["params"]["temperature"] == 1.0
    assert engine.render_calls == 2


def test_brief_bpm_invalidates_both_nodes(tmp_path):
    workflow, engine = _workflow(tmp_path)
    _render(workflow)
    workflow.tune(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        node="brief", params={"bpm": 100}, rerun_downstream=False,
    )
    _render(workflow)
    assert engine.render_calls == 2


def test_node_rows_exposes_all_nodes(tmp_path):
    workflow, _ = _workflow(tmp_path)
    _render(workflow)
    song = next((tmp_path).iterdir())
    rows = workflow.node_rows(song)
    assert [row["name"] for row in rows] == list(NODES)
    assert all("params" in row and "status" in row for row in rows)
    assert rows[0]["status"] in {"approved", "cached"}
    assert rows[1]["status"] in {"approved", "cached"}
    assert rows[2]["status"] in {"approved", "cached"}


def test_snapshot_exposes_nodes_and_two_takes(tmp_path):
    workflow, _ = _workflow(tmp_path)
    _render(workflow)
    workflow.tune(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        node="render", params={"seed": 12}, rerun_downstream=False,
    )
    song = next((tmp_path).iterdir())
    snap = workflow.snapshot(song)
    assert [row["name"] for row in snap["nodes"]] == list(NODES)
    assert len(snap["candidates"]) == 2
    assert snap["candidates"][0]["label"] == "A"
    assert snap["candidates"][1]["label"] == "B"
    assert snap["stage"] == "render"


class _FakeStems:
    def execute(self, state, args, events):
        out = Path(args["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        vocal = out / "vocal_stem.wav"
        accompaniment = out / "accompaniment_stem.wav"
        sf.write(str(vocal), np.ones(48000, dtype=np.float32) * 0.01, 48000)
        sf.write(str(accompaniment), np.ones(48000, dtype=np.float32) * 0.01, 48000)
        return {"vocal_path": str(vocal), "accompaniment_path": str(accompaniment)}


class _FakeAsr:
    def execute(self, state, args, events):
        return {"lyric_clarity": 0.8, "lyric_report": {"test": True}}


class _FakeDelivery:
    def execute(self, state, args, events):
        return {"delivery_report": {"measurable": False, "reason": "test"}}


def test_review_path_does_not_require_a_score(tmp_path):
    engine = FakeEngine()
    workflow = AceWorkflow(
        tmp_path, engine=engine, asr=_FakeAsr(),
        stems=_FakeStems(), delivery=_FakeDelivery(), master_eq=object(),
    )
    result = workflow.run(
        intent="暗恋，夏天，女声", lyrics="[Verse]\n教室最后一排 风把试卷吹开",
        bpm=96, duration=20.0, seed=11, stop_after="review",
    )
    assert result.stage == "review"
    assert result.report["schema"] == "audioflow.ace-review.v1"
    assert "pitch" not in result.report["measured"] or result.report["measured"]["pitch"] is False
    assert result.report["next_action"] is not None


def test_node_callback_reports_progress(tmp_path):
    """节点落盘要通知上层：界面靠它显示跑到哪一步。"""
    workflow, _engine = _workflow(tmp_path)
    seen: list[str] = []
    workflow.on_node = seen.append
    _render(workflow)
    assert "brief" in seen
    assert "codes" in seen
    assert "render" in seen
