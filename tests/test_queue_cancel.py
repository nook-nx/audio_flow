"""「中断正在跑的任务」回归：JobQueue 置信号/收尾 + 引擎子进程真被杀掉。"""
from __future__ import annotations

import sys
import threading
import time

import pytest

from audio_agent.ace_workflow import AceEngine
from core import EventBus, JobCancelled, JobQueue


def _wait_until(pred, timeout: float = 4.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_cancel_running_job_signals_executor_and_marks_cancelled(tmp_path):
    bus = EventBus()
    started = threading.Event()
    queue = JobQueue(bus, keep=20, persist_dir=tmp_path / "jobs")

    def executor(job, report):
        started.set()
        report("codes")
        event = job.cancel_event
        if event.wait(3.0):
            raise JobCancelled("用户中断")
        return {"audio": "should-not-deliver.wav"}

    queue.set_executor(executor)
    job = queue.submit("start", "s1", "p1", {"title": "测试"})
    assert started.wait(2.0)
    assert _wait_until(lambda: (queue.snapshot().get("running") or {}).get("id") == job.id)

    got = queue.cancel(job_id=job.id)
    assert got is not None and got.id == job.id
    assert got.cancel_requested is True
    # 还没收尾时，快照里的 running 必须带着「正在中断」标记给界面
    snap = queue.snapshot()
    if snap["running"] is not None:
        assert snap["running"]["cancel_requested"] is True

    assert _wait_until(lambda: queue.job(job.id).status == "cancelled")
    assert _wait_until(lambda: queue.snapshot()["running"] is None)
    assert _wait_until(lambda: any(e["type"] == "job.cancelled" for e in bus.since(0)))
    final = queue.job(job.id)
    assert final.error == ""
    assert final.result == {}

    events = bus.since(0)
    assert any(e["type"] == "job.cancelling" for e in events)
    cancelled = [e for e in events if e["type"] == "job.cancelled"]
    assert cancelled and cancelled[-1].get("interrupted") is True
    assert not any(e["type"] == "job.done" for e in events)


def test_cancel_without_job_id_interrupts_running_and_drops_queued(tmp_path):
    bus = EventBus()
    started = threading.Event()
    queue = JobQueue(bus, keep=20, persist_dir=tmp_path / "jobs")

    def executor(job, report):
        started.set()
        if job.cancel_event.wait(3.0):
            raise JobCancelled("用户中断")
        return {}

    queue.set_executor(executor)
    running = queue.submit("start", "s1", "p1", {})
    queued = queue.submit("tune", "s2", "p1", {})
    assert started.wait(2.0)
    assert _wait_until(lambda: (queue.snapshot().get("running") or {}).get("id") == running.id)

    # 「停下/别做了」：在跑的那单被中断，排队的也不让它接着开工
    got = queue.cancel(project_id="p1")
    assert got is not None and got.id == running.id
    assert queue.job(queued.id).status == "cancelled"
    assert _wait_until(lambda: queue.job(running.id).status == "cancelled")
    assert queue.snapshot()["queue_len"] == 0


def test_cancel_pending_job_still_works(tmp_path):
    bus = EventBus()
    gate = threading.Event()
    started = threading.Event()
    queue = JobQueue(bus, keep=20)

    def executor(job, report):
        started.set()
        gate.wait(3.0)  # 占住通道，让第二条留在排队里
        return {}

    queue.set_executor(executor)
    first = queue.submit("start", "s1", "p1", {})
    second = queue.submit("tune", "s1", "p1", {})
    assert started.wait(2.0)
    assert _wait_until(lambda: (queue.snapshot().get("running") or {}).get("id") == first.id)

    removed = queue.cancel(job_id=second.id)
    assert removed is not None and removed.status == "cancelled"
    assert queue.job(second.id).status == "cancelled"
    gate.set()
    assert _wait_until(lambda: queue.job(first.id).status == "done")


def test_engine_run_stream_kills_child_process_on_cancel(tmp_path):
    engine = AceEngine(tmp_path)
    script = "import time\nwhile True:\n    print('tick', flush=True)\n    time.sleep(0.05)\n"
    cancel = threading.Event()
    timer = threading.Timer(0.35, cancel.set)
    timer.start()
    started = time.perf_counter()
    try:
        with pytest.raises(JobCancelled):
            engine._run_stream([sys.executable, "-u", "-c", script], 30, cancel=cancel)
    finally:
        timer.cancel()
    # 不是等 30s 超时：信号一到就 kill 掉子进程
    assert time.perf_counter() - started < 8


def test_demo_inner_job_carries_cancel_event(monkeypatch, tmp_path):
    """小样内部另造的 start job 必须挂同一个中断信号，否则渲染阶段按中断杀不掉引擎。"""
    from core import Store
    from core.domain import make_job
    from interface import core_api

    store = Store(tmp_path / "data")
    project = store.create_project("t")
    song = store.create_song(project.id, "小样")
    folder = store.song_dir(song.id)
    store.write_json(folder / "brief.json", {
        "lyrics": "[Verse 1]\n一句词", "title": "小样", "style": "民谣", "bpm": 96,
    })

    captured: list = []

    class FakeBridge:
        def execute(self, job, report):
            captured.append(job)
            return {"audio": ""}

    monkeypatch.setattr(core_api, "store", store)
    monkeypatch.setattr(core_api, "bridge", FakeBridge())
    job = make_job("demo", song.id, project.id, {"duration": 30})
    event = threading.Event()
    job.cancel_event = event
    core_api._run_demo(job, lambda *a, **k: None)
    assert captured and captured[0].action == "start"
    assert getattr(captured[0], "cancel_event", None) is event