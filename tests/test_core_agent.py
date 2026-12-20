"""Agent 对话层的合同测试：自主思考、自主调用、自主答复，回复只说事实。"""
from __future__ import annotations

import json
import time

import pytest

from core import agent as agent_layer
from core.store import Store


class _Config:
    base_url = "https://api.test/v1"
    model = "test-model"
    api_key = "sk-test"
    timeout = 5.0


class _Job:
    _n = 0

    def __init__(self, action: str, sid: str, params: dict):
        _Job._n += 1
        self.id = f"j_{_Job._n}"
        self.action = action
        self.song_id = sid
        self.project_id = ""
        self.params = params
        self.status = "queued"
        self.result: dict = {}

    def to_dict(self):
        return {"id": self.id, "action": self.action, "song_id": self.song_id,
                "status": self.status, "params": self.params}


class _Queue:
    def __init__(self):
        self.submitted: list[_Job] = []

    def submit(self, action, sid, project_id, params):
        job = _Job(action, sid, params)
        job.project_id = project_id
        self.submitted.append(job)
        return job

    def cancel(self, project_id="", song_id="", job_id=""):
        return None

    def snapshot(self):
        return {"running": None, "queue": [], "queue_len": 0, "recent": []}


def _msg(content="", tool_calls=None):
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


def _call(name: str, args: dict, call_id: str = "c1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


@pytest.fixture()
def fake_model(monkeypatch):
    """脚本化的对话模型：按顺序吐出预设响应。"""
    script: list[dict] = []

    def _post(url, payload, headers, timeout):
        if not script:
            raise AssertionError("模型被多调用了一次")
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(agent_layer, "_post", _post)
    monkeypatch.setattr(agent_layer, "deepseek_config", lambda required=False: _Config())
    return script


@pytest.fixture()
def env(tmp_path):
    store = Store(tmp_path / "data")
    project = store.create_project("夏天的歌")
    return store, project.id, _Queue()


def test_agent_thinks_calls_tools_and_answers_from_facts(fake_model, env):
    store, pid, queue = env
    fake_model.append(_msg(tool_calls=[
        _call("think", {"note": "用户要一首夏天的歌，带词直接开唱"}),
        _call("create_song", {"title": "知了在叫", "lyrics": "知了在叫，夏天没说完",
                              "bpm": 96, "start": True}),
    ]))
    fake_model.append(_msg("《知了在叫》排上了，整版在跑。"))

    out = agent_layer.run_turn("写一首夏天的歌，词是知了在叫，直接唱",
                               store=store, project_id=pid, queue=queue)
    assert out is not None
    assert out["plan"]["intent"] == "agent"
    # 自主调用：think + create_song 都真的执行过
    tools = [row["tool"] for row in out["trace"]]
    assert tools == ["think", "create_song"]
    assert out["thoughts"] and "夏天" in out["thoughts"][0]
    # 自主答复：话是模型说的，事实是 job 背书的
    assert out["jobs"] and out["jobs"][0]["action"] == "start"
    assert out["reply"]["job_id"] == out["jobs"][0]["id"]
    assert out["reply"]["status"] in {"queued", "running"}
    assert "排上了" in out["reply"]["text"]
    # 同工程第二首是并列，不是覆盖
    first = store.create_song(pid, "先来的")
    again = store.create_song(pid, "后来的")
    project = store.get_project(pid)
    assert {first.id, again.id} <= set(project.songs)


def test_reply_claims_without_jobs_are_stripped(fake_model, env):
    store, pid, queue = env
    fake_model.append(_msg("已经开工了，马上就出完了。"))
    out = agent_layer.run_turn("在吗", store=store, project_id=pid, queue=queue)
    assert out is not None
    assert out["jobs"] == []
    # 没派活就不许说「开工/出完」
    assert "开工" not in out["reply"]["text"]
    assert "出完" not in out["reply"]["text"]
    assert out["reply"]["status"] == "chat"


def test_agent_can_ask_one_question(fake_model, env):
    store, pid, queue = env
    fake_model.append(_msg(tool_calls=[_call("write_lyrics", {"prompt": "夏天"}, "c1")]))
    fake_model.append(_msg(tool_calls=[
        _call("ask_user", {"question": "先建一首新歌，还是接着改现在这首？",
                           "options": ["建新歌", "改现在这首"]}, "c2")]))
    fake_model.append(_msg(""))
    out = agent_layer.run_turn("帮我写词", store=store, project_id=pid, queue=queue)
    assert out is not None
    assert out["reply"]["status"] == "ask"
    assert "先建一首新歌" in out["reply"]["text"]
    assert [item["label"] for item in out["reply"]["options"]] == ["建新歌", "改现在这首"]
    # 没歌可写词时工具如实拒绝，模型才会去问
    blocked = [row for row in out["trace"] if row["tool"] == "write_lyrics"]
    assert blocked and blocked[0]["result"]["ok"] is False


def test_model_failure_falls_back_to_rules(fake_model, env):
    store, pid, queue = env
    fake_model.append(ConnectionError("断网"))
    assert agent_layer.run_turn("你好", store=store, project_id=pid, queue=queue) is None


def test_start_params_fill_from_brief(fake_model, env):
    store, pid, queue = env
    song = store.create_song(pid, "走廊尽头")
    store.write_json(store.song_dir(song.id) / "brief.json",
                     {"title": "走廊尽头", "style": "华语流行", "bpm": 88,
                      "target_voice": "女声", "lyrics": "旧词"})
    params = agent_layer.start_params(store, song.id, {"lyrics": "新词"})
    # 显式给的优先，缺的从 brief 补齐——不许只带歌词开工
    assert params["lyrics"] == "新词"
    assert params["title"] == "走廊尽头"
    assert params["style"] == "华语流行"
    assert params["bpm"] == 88
    assert params["target_voice"] == "女声"


def test_tune_before_any_work_is_refused(fake_model, env):
    store, pid, queue = env
    song = store.create_song(pid, "空壳")
    fake_model.append(_msg(tool_calls=[_call("tune_song", {"node": "brief", "params": {"bpm": 88}}, "c1")]))
    fake_model.append(_msg("这首还没出过东西，先出一版才有的改。"))
    out = agent_layer.run_turn("把速度改到 88", store=store, project_id=pid, queue=queue,
                               song_id=song.id)
    assert out is not None
    assert out["jobs"] == []
    assert out["reply"]["status"] == "blocked"
    assert out["trace"][0]["result"]["ok"] is False


def test_finish_turn_lets_model_remedy_once(fake_model, env):
    """回执轮：模型看到失败原因后可以自主补一单。"""
    store, pid, queue = env
    song = store.create_song(pid, "走廊尽头")
    store.write_json(store.song_dir(song.id) / "dirkey.json", {})
    job = _Job("start", song.id, {})
    job.project_id = pid
    job.status = "failed"
    job.error = "显存不够"
    job.result = {}
    fake_model.append(_msg(tool_calls=[_call("tune_song", {"node": "render", "params": {"seed": 7}}, "c1")]))
    fake_model.append(_msg("刚才显存不够，换了个种子重新排了一版。"))
    out = agent_layer.run_finish(job, store=store, queue=queue)
    assert out is not None
    assert out["jobs"] and out["jobs"][0]["action"] == "tune"
    assert out["reply"]["status"] == "queued"
    assert out["reply"]["job_id"] == out["jobs"][0]["id"]
    assert "重" in out["reply"]["text"]


def test_finish_turn_at_most_one_remedy(fake_model, env):
    """回执轮最多补一单：第二个派活请求被如实拒绝。"""
    store, pid, queue = env
    song = store.create_song(pid, "走廊尽头")
    store.write_json(store.song_dir(song.id) / "dirkey.json", {})
    job = _Job("start", song.id, {})
    job.project_id = pid
    job.status = "failed"
    job.error = "超时了"
    job.result = {}
    fake_model.append(_msg(tool_calls=[
        _call("tune_song", {"node": "render", "params": {"seed": 1}}, "c1"),
        _call("tune_song", {"node": "render", "params": {"seed": 2}}, "c2"),
    ]))
    fake_model.append(_msg("重试了一版。"))
    out = agent_layer.run_finish(job, store=store, queue=queue)
    assert out is not None
    assert len(out["jobs"]) == 1
    rejected = [row for row in out["trace"] if row["result"].get("error") == "no_more"]
    assert rejected, "第二单必须被 no_more 拦下"


def test_finish_turn_reports_facts_without_jobs(fake_model, env):
    """回执轮没补活时，模型只报事实，不产生新 job。"""
    store, pid, queue = env
    song = store.create_song(pid, "走廊尽头")
    job = _Job("demo", song.id, {"duration": 30})
    job.project_id = pid
    job.status = "done"
    job.result = {"audio": "E:/data/out.wav", "duration": 30, "integrated_lufs": -14.2}
    fake_model.append(_msg("小样出来了，30 秒，响度 -14.2 LUFS。"))
    out = agent_layer.run_finish(job, store=store, queue=queue)
    assert out is not None
    assert out["jobs"] == []
    assert "-14.2" in out["reply"]["text"]


def test_first_idea_does_not_produce_until_user_says_go(fake_model, env):
    """第一句话只是想法：create_song(start=true) / produce 都被闸拦下，不排活。"""
    store, pid, queue = env
    fake_model.append(_msg(tool_calls=[
        _call("think", {"note": "想直接出歌"}, "c0"),
        _call("create_song", {"title": "夏天", "lyrics": "知了在叫", "start": True}, "c1"),
        _call("produce", {"form": "demo"}, "c2"),
    ]))
    fake_model.append(_msg("夏天想往哪个方向做？"))
    out = agent_layer.run_turn("写一首夏天的歌", store=store, project_id=pid, queue=queue)
    assert out is not None
    assert out["jobs"] == [] and queue.submitted == []
    by_tool = {row["tool"]: row["result"] for row in out["trace"]}
    # 歌可以建好放着，但不出歌
    assert by_tool["create_song"].get("started") is False
    assert by_tool["create_song"].get("error") == "not_aligned"
    assert by_tool["produce"]["error"] == "not_aligned"
    assert out["reply"]["status"] == "chat"
    assert "排上了" not in out["reply"]["text"]


def test_confirming_question_unlocks_demo(fake_model, env):
    """上一句在问方向，用户回「先出 30 秒小样」→ 放行 produce。"""
    store, pid, queue = env
    song = store.create_song(pid, "夏天")
    history = [
        {"role": "user", "text": "写一首夏天的歌"},
        {"role": "assistant", "text": "想偏民谣还是 city pop？",
         "options": [{"label": "先出 30 秒小样", "say": "先出 30 秒小样"}]},
    ]
    fake_model.append(_msg(tool_calls=[_call("produce", {"form": "demo", "duration": 30}, "c1")]))
    fake_model.append(_msg("好，先出 30 秒小样。"))
    out = agent_layer.run_turn("先出 30 秒小样", store=store, project_id=pid, queue=queue,
                               song_id=song.id, history=history)
    assert out is not None and out["jobs"] and out["jobs"][0]["action"] == "demo"


def test_short_yes_only_counts_when_assistant_asked():
    sig = agent_layer.produce_go_signal
    assert sig("可以", [{"role": "assistant", "text": "要现在出整版吗？"}]) is True
    assert sig("可以", [{"role": "assistant", "text": "这是现在的版本。"}]) is False
    # 回答「偏哪种风格」的短句不是开工信号
    assert sig("民谣，怀旧一点", [{"role": "assistant", "text": "想偏民谣还是 city pop？"}]) is False
    assert sig("先别出，再聊聊词", [{"role": "assistant", "text": "要现在出吗？"}]) is False


def test_ask_user_keeps_the_direction_prose(fake_model, env):
    """模型一边给方向一边 ask_user：方案正文不能被一句问题顶掉。

    这条用例测的是正文保留，所以把对齐进度设到「已聊够轮数」——
    聊方向前两轮的出歌选项拦截另有专门用例。"""
    store, pid, queue = env
    store.set_align(pid, {"depth": 2, "at": time.time()})
    fake_model.append({"choices": [{"message": {
        "role": "assistant",
        "content": "我建议做 95 BPM 的温暖民谣，木吉他加口琴。",
        "tool_calls": [_call("ask_user", {
            "question": "这个方向你认吗？",
            "options": ["先出 30 秒小样", "直接出整版"],
        })],
    }}]})
    fake_model.append(_msg(""))
    out = agent_layer.run_turn("写一首关于夏天的歌", store=store, project_id=pid, queue=queue)
    assert out is not None and out["reply"]["status"] == "ask"
    assert "木吉他" in out["reply"]["text"] and "这个方向你认吗" in out["reply"]["text"]
    assert [o["say"] for o in out["reply"]["options"]] == ["先出 30 秒小样", "直接出整版"]


def test_go_signal_phrases():
    sig = agent_layer.produce_go_signal
    assert sig("写一首夏天的歌") is False
    assert sig("用这段词做首歌") is False
    assert sig("想要女声，副歌高一点") is False
    assert sig("不急，先聊聊副歌") is False
    assert sig("直接唱") is True
    assert sig("直接出整版，别问了") is True
    assert sig("出吧") is True
    assert sig("就按这个来") is True
    assert sig("先来个 30 秒小样") is True
    assert sig("可以出了") is True


def test_short_yes_to_creative_question_is_not_a_go_signal():
    """「可以」只认上一句问的是「要不要出歌」；问曲风时回「可以」只是认方向。"""
    sig = agent_layer.produce_go_signal
    creative = [{"role": "assistant", "text": "想偏民谣还是 city pop？",
                 "options": [{"label": "民谣", "say": "民谣一点"},
                             {"label": "city pop", "say": "city pop 一点"}]}]
    assert sig("可以", creative) is False
    offer = [{"role": "assistant", "text": "要不要先出 30 秒小样听听？",
              "options": [{"label": "先出 30 秒小样听听", "say": "先出 30 秒小样听听"}]}]
    assert sig("可以", offer) is True


def test_user_wants_lyrics_phrases():
    want = agent_layer.user_wants_lyrics
    assert want("帮我写段词") is True
    assert want("词先给我看看") is True
    assert want("把歌词发我") is True
    assert want("写一首夏天的歌") is False
    assert want("用这段词做首歌") is False


def test_first_idea_cannot_offer_produce_options(fake_model, env):
    """第 1 句想法：ask_user 里出现「先出小样/直接出整版」→ 整条打回 too_early；改成创作向才通过。"""
    store, pid, queue = env
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "这个方向对味吗？想先从哪一步开始？",
        "options": ["先把词写出来给我改", "先出 30 秒小样听听", "直接出整版"],
    }, "c1")]))
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "这首歌想要哪种画面感？",
        "options": ["夏夜街头的告别", "午后蝉鸣的老院子"],
    }, "c2")]))
    fake_model.append(_msg(""))
    out = agent_layer.run_turn("写一首关于夏天的歌", store=store, project_id=pid, queue=queue)
    assert out is not None
    first, second = [row["result"] for row in out["trace"] if row["tool"] == "ask_user"]
    assert first["ok"] is False and first["error"] == "too_early"
    assert second["ok"] is True
    assert out["reply"]["status"] == "ask"
    assert [o["say"] for o in out["reply"]["options"]] == ["夏夜街头的告别", "午后蝉鸣的老院子"]
    assert out["jobs"] == [] and queue.submitted == []


def test_first_idea_cannot_write_lyrics_unless_user_asked(fake_model, env):
    """第 1 轮只是抛想法：write_lyrics 被拦；用户明说要词才放行。"""
    store, pid, queue = env
    song = store.create_song(pid, "夏天")
    fake_model.append(_msg(tool_calls=[_call("write_lyrics", {"song_id": song.id, "prompt": "夏天"}, "c1")]))
    fake_model.append(_msg("夏天想从哪个画面写起？"))
    out = agent_layer.run_turn("写一首夏天的歌", store=store, project_id=pid, queue=queue, song_id=song.id)
    assert out is not None and out["jobs"] == [] and queue.submitted == []
    assert out["trace"][0]["result"]["error"] == "too_early"

    # 另一条全新的想法，用户第一句就明说要词 → 放行
    pid2 = store.create_project("另一首").id
    song2 = store.create_song(pid2, "冬天")
    fake_model.append(_msg(tool_calls=[_call("write_lyrics", {"song_id": song2.id, "prompt": "冬天"}, "c2")]))
    fake_model.append(_msg("词在写了。"))
    out2 = agent_layer.run_turn("先帮我写段词看看", store=store, project_id=pid2, queue=queue, song_id=song2.id)
    assert out2 is not None and out2["jobs"] and out2["jobs"][0]["action"] == "lyrics"


def test_second_turn_cannot_offer_demo_until_enough_talk(fake_model, env):
    """第 2 轮（答过一个问题）仍不许摆出歌选项；聊够两轮后才可以摆，但用户没点仍不 produce。"""
    store, pid, queue = env
    store.set_align(pid, {"depth": 1, "at": time.time()})
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "要不要我先出 30 秒小样听听？",
        "options": ["先出 30 秒小样听听", "先把词写出来给我改"],
    }, "c1")]))
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "想偏民谣还是更流行一点？",
        "options": ["民谣，木吉他打底", "流行一点，带点鼓"],
    }, "c2")]))
    fake_model.append(_msg(""))
    out = agent_layer.run_turn("想要怀旧一点", store=store, project_id=pid, queue=queue)
    first, second = [row["result"] for row in out["trace"] if row["tool"] == "ask_user"]
    assert first["ok"] is False and first["error"] == "too_early"
    assert second["ok"] is True and out["reply"]["status"] == "ask"
    assert [o["say"] for o in out["reply"]["options"]] == ["民谣，木吉他打底", "流行一点，带点鼓"]

    # 聊够两轮之后，才允许把「先出小样」摆出来
    store.set_align(pid, {"depth": 2, "at": time.time()})
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "方向差不多定了，要先听个 30 秒小样吗？",
        "options": ["先出 30 秒小样听听", "先把词写出来给我改"],
    }, "c3")]))
    fake_model.append(_msg(""))
    out2 = agent_layer.run_turn("民谣，木吉他打底", store=store, project_id=pid, queue=queue)
    assert out2["reply"]["status"] == "ask"
    assert [o["say"] for o in out2["reply"]["options"]] == ["先出 30 秒小样听听", "先把词写出来给我改"]
    assert out2["jobs"] == []  # 这一轮还不许自己 produce

    # 用户点了「先出 30 秒小样听听」→ 明确开工，才放行
    song = store.create_song(pid, "夏天")
    history = [
        {"role": "user", "text": "民谣，木吉他打底"},
        {"role": "assistant", "text": out2["reply"]["text"], "options": out2["reply"]["options"]},
    ]
    fake_model.append(_msg(tool_calls=[_call("produce", {"form": "demo", "duration": 30, "song_id": song.id}, "c4")]))
    fake_model.append(_msg("好，先出 30 秒小样。"))
    out3 = agent_layer.run_turn("先出 30 秒小样听听", store=store, project_id=pid, queue=queue,
                                song_id=song.id, history=history)
    assert out3["jobs"] and out3["jobs"][0]["action"] == "demo"
    # 开工后对齐进度清零，下一首从头聊
    assert int(store.get_align(pid).get("depth") or 0) == 0


def test_align_depth_advances_across_turns_and_expires(fake_model, env):
    store, pid, queue = env
    assert agent_layer._align_depth(store, pid) == 0
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "想要哪种画面感？", "options": ["夏夜街头", "午后老院子"]}, "c1")]))
    fake_model.append(_msg(""))
    agent_layer.run_turn("写一首夏天的歌", store=store, project_id=pid, queue=queue)
    assert agent_layer._align_depth(store, pid) == 1
    fake_model.append(_msg(tool_calls=[_call("ask_user", {
        "question": "人声想偏男声还是女声？", "options": ["男声，沙哑一点", "女声，气声多一点"]}, "c2")]))
    fake_model.append(_msg(""))
    agent_layer.run_turn("夏夜街头", store=store, project_id=pid, queue=queue)
    assert agent_layer._align_depth(store, pid) == 2
    # 放太久就当作新一轮从头聊
    store.set_align(pid, {"depth": 5, "at": time.time() - agent_layer.ALIGN_TTL - 5})
    assert agent_layer._align_depth(store, pid) == 0
