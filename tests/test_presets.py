from audio_agent import presets


CORE = set(presets.CORE_FIELDS)


def test_builtin_presets_expose_only_style_bpm_instruments():
    builtins = [item for item in presets.list_presets() if item["source"] == "builtin"]
    # 目录 8 → 21 条是产品决策（风格卡扩容），这里只钉「只暴露核心维度」的契约。
    assert len(builtins) == 21
    for item in builtins:
        # 只允许在核心四维（style/bpm/instruments/mood）里取子集，不许长出别的字段
        assert set(item["params"]) <= CORE
        assert set(item["params"]) & {"style", "bpm"}  # 至少锁一个维度
        assert "duration" not in item["prompt"]
        assert "CFG" not in item["prompt"]

        brief = presets.to_brief(item["params"])
        assert set(brief) <= {"style", "bpm"}
        assert "target_voice" not in brief
        assert "duration" not in brief
        # 渲染参数走 engine/model_profiles.json 的契约，不固化进预设
        assert presets.to_nodes(item["params"]) == {}


def test_partial_params_do_not_get_defaults_filled_in():
    prompt = presets.compose_prompt({
        "style": "indie-folk",
        "bpm": 74,
        "instruments": ["piano", "harmonica"],
    })
    assert "独立民谣" in prompt
    assert "74 BPM" in prompt
    assert "钢琴、口琴" in prompt
    for omitted in ("女声", "情绪", "结构", "CFG", "秒"):
        assert omitted not in prompt
