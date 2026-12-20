"""ACE-Step 1.5 渲染入口：AudioFlow 的 VocalRender 通过它真的出声。

调用约定（宿主发现的渲染脚本，必须守）：
    python scripts/render_standalone.py <request.json>
成功时 stdout 打印一行 `AUDIOFLOW_RENDER={...}`，失败非零退出并带上原因。

## 这个脚本"控制"什么、不控制什么

控制：曲风/人声/乐器（来自方案定稿的 caption）、BPM、调性、拍号、时长、
演唱语言、声学种子。
不控制：逐字音高。ACE-Step 1.5 是 text2music，没有 F0/谱面通道；音符信息只能
作为提示词里的走向描述。报告里写 `melody_control: "prompt-only"`，测量层据此
知道"音高偏差"里有一部分是引擎能力边界，不是方案写错了。

## 完整链路

16.5GiB 的卡装不下 4B LM（7.9G）和 XL SFT（9.3G）同时驻留，所以链路拆成两段，
每一段都独占 XPU：

1. `scripts/lm_codes.py`：4B LM 在 XPU 上出 audio codes；
2. 本脚本：XL SFT DiT 在 XPU 上吃这些 codes 出整曲。

渲染阶段不接受"没有 codes、让 LM 现场补"的请求。steps/guidance/shift/cover
按风格固化在风格预设里，`engine/model_profiles.json` 只做兜底与取值域校验；
聊天层/LLM 两条路都改不到。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model_contract import active_profile, active_profile_name  # noqa: E402
from start_engine import ensure_server, server_health, stop_server  # noqa: E402

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PROFILE_PATH = Path(__file__).resolve().parents[1] / "model_profiles.json"


def _profile_render(profile: str) -> dict:
    """读 profile 的质量参数；存在这里就是唯一来源，请求不能覆盖。

    steps/guidance/shift/cover 不是创作参数，是模型契约。把它们交给请求层，
    等于让任何调用方（包括 LLM）有机会把同一首歌的参数改掉；这里直接封死。
    """
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"读不到模型 profile：{PROFILE_PATH}（{exc}）") from exc
    block = ((data.get("profiles") or {}).get(profile) or {}).get("render") or {}
    if not block:
        raise RuntimeError(f"profile {profile} 没有 render 质量参数，拒绝猜默认值")
    return block



def _melody_hint(notes: list[dict], keyscale: str, bpm: int) -> str:
    """把音符压成一句人话。压不成就不写——不编没有的信息。"""
    pitches = [int(n.get("pitch") or 0) for n in notes if n.get("pitch")]
    if not pitches:
        return ""
    low, high = min(pitches), max(pitches)
    span = high - low
    if span <= 2:
        shape = "narrow, almost recitative melody"
    elif span <= 7:
        shape = "stepwise singable melody"
    elif span <= 12:
        shape = "melody with moderate leaps"
    else:
        shape = "wide-ranging melody with large leaps"
    first, last = pitches[0], pitches[-1]
    if last > first + 2:
        contour = "rising overall"
    elif last < first - 2:
        contour = "falling overall"
    else:
        contour = "arch-like contour"
    return (
        f"vocal melody in {keyscale or 'C major'} at {int(bpm)} BPM, {shape}, "
        f"{contour}, range {NOTE_NAMES[low % 12]}{low // 12 - 1}-"
        f"{NOTE_NAMES[high % 12]}{high // 12 - 1}, one syllable per note"
    )


def _post(path: str, payload: dict, base: str, timeout: float) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base}{path}", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:800]
        raise RuntimeError(f"{path} 返回 HTTP {exc.code}：{detail}") from exc
    if data.get("code") not in (200, None):
        raise RuntimeError(f"{path} 返回 code={data.get('code')} error={data.get('error')}")
    return data


def _task_state(base: str, task_id: str) -> tuple[int, list]:
    data = _post("/query_result", {"task_id_list": json.dumps([task_id])}, base, 30)
    items = data.get("data") or []
    if not items:
        return 0, []
    first = items[0]
    raw = first.get("result") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = []
    if isinstance(raw, dict):
        raw = [raw]
    return int(first.get("status", 0)), list(raw)


def _audio_path_from_field(base: str, field: str) -> str:
    """查询结果里的 `file` 可能是直链、也是可能是 API 的相对下载地址。"""
    from urllib.parse import unquote, urlparse, parse_qs

    if not field:
        return ""
    if field.startswith("http"):
        return field
    parsed = urlparse(field)
    if parsed.path.startswith("/v1/audio"):
        params = parse_qs(parsed.query)
        raw = (params.get("path") or [""])[0]
        path = Path(unquote(raw))
        if path.is_file():
            return str(path)
        return f"{base}{field}"
    return field


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as resp, open(target, "wb") as out:
        out.write(resp.read())


def main() -> int:
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    plan = dict(req.get("plan") or {})
    notes = list(req.get("notes") or [])
    output_dir = Path(req["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    bpm = int(plan.get("bpm") or 92)
    duration = float(plan.get("duration") or 30)
    keyscale = str(plan.get("keyscale") or "C major")
    caption = str(plan.get("caption") or "").strip()
    lyrics = str(plan.get("lyrics") or "").strip()
    if not lyrics:
        raise RuntimeError("请求里没有歌词：ACE-Step 无法产出人声")

    # 显示歌词与演唱歌词分离：ACE 只吃文本 token，没有音素/拼音通道。
    # 多音字靠“同音字替换”强制读音，字幕/元数据仍保留原字。
    singing_lyrics = str(plan.get("singing_lyrics") or "").strip()
    if not singing_lyrics:
        singing_lyrics = lyrics
        for item in plan.get("pronunciation_overrides") or []:
            if not isinstance(item, dict):
                continue
            source = str(item.get("from") or "")
            target = str(item.get("to") or "")
            if source and target:
                singing_lyrics = singing_lyrics.replace(source, target)
    if singing_lyrics.count("\n") != lyrics.count("\n"):
        raise RuntimeError("演唱歌词换行数与显示歌词不一致，拒绝提交以免错位")
    if not caption:
        raise RuntimeError("请求里没有 caption：不在渲染层临时编曲风")

    seed = req.get("seed")
    seed = int(seed) if seed is not None else int(time.time() * 1000) % (2**31 - 1)

    # codes 必须在 LM 阶段生成好再送进来：渲染阶段不再临时补 codes，
    # 否则同一份"固定参数"会因为 LM 现场重抽而变成另一首歌。
    # 局部重绘（repaint）走源音频 latent，不需要 codes。
    repaint = dict(req.get("repaint") or {})
    audio_codes = str(req.get("audio_code_string") or "").strip()
    if not audio_codes:
        name = req.get("codes_path")
        if name:
            path = Path(str(name))
            if not path.is_file():
                raise RuntimeError(f"codes 文件不存在：{path}")
            audio_codes = path.read_text(encoding="utf-8").strip()
    if not repaint and not audio_codes.startswith("<|audio_code_"):
        raise RuntimeError("请求里没有 audio_code_string / codes_path：先用 lm_codes.py 出 codes 再渲染。")

    def _emit_progress(progress, stage: str) -> None:
        """把当前阶段/引擎进度打印给 AudioFlow（它逐行读 stdout，实时写进任务的 stage/progress）。
        progress=None 表示这一步只有阶段没有百分比（例如加载模型），界面显示无限进度。"""
        print("AUDIOFLOW_PROGRESS=" + json.dumps(
            {"progress": progress, "stage": stage}, ensure_ascii=False,
        ), flush=True)

    _emit_progress(None, "检查引擎服务")
    current = server_health()
    # 参数只认契约：请求里带 profile 或质量参数一律不生效。
    profile = active_profile_name()
    contract_profile = str(req.get("profile") or "").strip()
    if contract_profile and contract_profile != profile:
        raise RuntimeError(
            f"请求指定的 profile={contract_profile!r}，契约只认 {profile!r}；拒绝换模型渲染。"
        )
    base_contract = _profile_render(profile)
    # 按风格固化的渲染参数由风格预设给出（工作流逐层落到 render 节点），
    # 契约只做兜底与取值域校验；聊天层/LLM 没有这条路。
    preset_render = dict(req.get("render") or {})

    def _pick(key: str, cast, low: float, high: float) -> float:
        raw = preset_render.get(key, base_contract.get(key))
        try:
            value = float(cast(raw))
        except (TypeError, ValueError):
            value = float(cast(base_contract[key]))
        return min(high, max(low, value))

    render_contract = {
        "steps": int(_pick("steps", int, 20, 100)),
        "guidance": round(_pick("guidance", float, 1.0, 15.0), 1),
        "shift": round(_pick("shift", float, 0.5, 6.0), 2),
        "use_adg": bool(preset_render.get("use_adg", base_contract.get("use_adg", False))),
        "cover_strength": round(_pick("cover_strength", float, 0.3, 1.0), 2),
        "cover_noise_strength": round(_pick("cover_noise_strength", float, 0.0, 1.0), 2),
    }
    expected_model = str((active_profile().get("dit") or {}).get("checkpoint") or "")
    if current and str(current.get("loaded_model") or "") != expected_model:
        stop_server()
    os.environ["ACESTEP_MODEL_PROFILE"] = profile
    _emit_progress(None, "加载 DiT 模型")
    server = ensure_server()
    base = server["base_url"]
    loaded_model = ""
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        data = health.get("data") or {}
        loaded_model = str(data.get("loaded_model") or "")
    except Exception:
        loaded_model = ""
    if loaded_model and expected_model and loaded_model != expected_model:
        raise RuntimeError(f"服务里加载的是 {loaded_model!r}，契约要求 {expected_model!r}。")
    thinking = False

    # 旋律走向只作为提示词里的描述；SFT 没有逐字 F0 通道，
    # 不给它无法执行的指令，乐谱仍然保留，用于事后对齐与测量。
    melody_hint = _melody_hint(
        notes, str(plan.get("keyscale") or ""), int(plan.get("bpm") or 0),
    )
    prompt = caption + (f". {melody_hint}" if melody_hint else "")

    # 歌词自带 [Verse]/[Chorus] 等结构标签时不要再套一层 [Verse]，
    # 否则模型会把整首当成一个 verse，副歌/桥段做不出该有的动态。
    lyrics_payload = singing_lyrics if singing_lyrics.lstrip().startswith("[") else "[Verse]\n" + singing_lyrics
    payload = {
        "prompt": prompt,
        "lyrics": lyrics_payload,
        "thinking": thinking,
        "bpm": bpm,
        "key_scale": keyscale,
        "time_signature": str(plan.get("timesignature") or "4"),
        "vocal_language": str(plan.get("language") or "zh"),
        "inference_steps": int(render_contract["steps"]),
        "guidance_scale": float(render_contract["guidance"]),
        # shift / ADG 是模型契约的一部分，不在请求层暴露。
        "shift": float(render_contract["shift"]),
        "use_adg": bool(render_contract.get("use_adg", False)),
        "use_random_seed": False,
        "seed": seed,
        "audio_duration": duration,
        "audio_format": "wav",
        # 不在这里写死模型名：服务当前加载的是契约指定的 DiT，请求就跟着它走。
        # 空字符串表示“用主模型”，不会因为这里漏改把请求打回旧模型。
        "model": loaded_model,
    }
    # 单曲交付固定 batch=1、关 CoT：batch 和 CoT 都会改变人声/结构，
    # 不属于“换一版”的旋钮。需要实验时改 profile，不在请求里散传。
    payload["batch_size"] = 1
    payload["use_cot_caption"] = False
    payload["use_cot_language"] = False
    # codes 直喂 DiT：旋律由 LM 阶段定下的 codes 决定，渲染阶段不再重写。
    # cover 强度同样来自契约（0.7），请求不能改。
    payload["thinking"] = False
    if not repaint:
        payload["audio_code_string"] = audio_codes
        payload["audio_cover_strength"] = float(render_contract.get("cover_strength", 0.7))
        payload["cover_noise_strength"] = float(render_contract.get("cover_noise_strength", 0.0))
    # 可选参考音频：给 text2music 一个音色/编曲参考。强度是契约值，不开放给请求。
    reference_audio = str(req.get("reference_audio") or "").strip()
    if reference_audio:
        ref = Path(reference_audio)
        temp_ref = Path(tempfile.gettempdir()) / f"audioflow_ref_{os.getpid()}_{int(time.time())}{ref.suffix}"
        shutil.copy2(ref, temp_ref)
        payload["reference_audio_path"] = str(temp_ref)
        payload["audio_cover_strength"] = float(render_contract.get("cover_strength", 0.7))
    if repaint:
        # 局部重绘：只重生成指定时间段，其余部分用源音频 latent 保住。
        # 用于修某一句的音高/咬字，避免整首重抽把已经满意的段落一起换掉。
        # 引擎只接受临时目录里的绝对路径，先把源音频复制进 temp 再提交。
        src = Path(repaint["src"])
        temp_src = Path(tempfile.gettempdir()) / f"audioflow_repaint_{os.getpid()}_{int(time.time())}{src.suffix}"
        shutil.copy2(src, temp_src)
        payload.update({
            "task_type": "repaint",
            "src_audio_path": str(temp_src),
            "repainting_start": float(repaint.get("start") or 0.0),
            "repainting_end": float(repaint["end"]),
            "repaint_mode": str(repaint.get("mode") or "conservative"),
            "repaint_strength": float(repaint.get("strength") or 0.0),
            "repaint_wav_crossfade_sec": float(repaint.get("crossfade") or 0.15),
            "batch_size": 1,
            "thinking": bool(repaint.get("thinking", False)),
        })
    _emit_progress(0.01, "提交渲染任务")
    created = _post("/release_task", payload, base, 60)
    task_id = str((created.get("data") or {}).get("task_id") or "")
    if not task_id:
        raise RuntimeError(f"release_task 没返回 task_id：{created}")
    if os.getenv("AUDIOFLOW_DEBUG_CODES") == "1":
        print("AUDIOFLOW_TASK=" + task_id, flush=True)

    wait_s = max(900.0, duration * 12)
    deadline = time.time() + wait_s
    audio_path = ""
    failure = ""
    generated_codes = ""
    last_sent = {"progress": -1.0, "stage": "", "at": 0.0}
    while time.time() < deadline:
        status, result = _task_state(base, task_id)
        if status == 1:
            if os.getenv("AUDIOFLOW_DEBUG_CODES") == "1":
                print("AUDIOFLOW_DEBUG_RESULT=" + json.dumps([
                    {
                        "keys": sorted(item.keys()) if isinstance(item, dict) else type(item).__name__,
                        "codes_len": len(str(item.get("audio_codes") or "")) if isinstance(item, dict) else 0,
                        "file": item.get("file") if isinstance(item, dict) else "",
                    }
                    for item in result
                ], ensure_ascii=False), flush=True)
            for item in result:
                if isinstance(item, dict) and str(item.get("audio_codes") or "").strip():
                    generated_codes = str(item["audio_codes"])
                    break
            files = [str(item.get("file") or "") for item in result if isinstance(item, dict)]
            for raw in files:
                audio_path = _audio_path_from_field(base, raw)
                if audio_path:
                    break
            if not audio_path:
                raise RuntimeError(f"任务成功但没有可读音频文件：{files}")
            break
        if status == 2:
            failure = json.dumps(result, ensure_ascii=False)[:600]
            break
        # 还在生成：把 ACE 自己的 job.progress / stage 转出去（排队或刚启动时可能是 0）。
        item = result[0] if result and isinstance(result[0], dict) else {}
        try:
            progress_now = float(item.get("progress"))
        except (TypeError, ValueError):
            progress_now = 0.0
        stage_now = str(item.get("stage") or "")
        now = time.time()
        if (
            abs(progress_now - last_sent["progress"]) >= 0.01
            or stage_now != last_sent["stage"]
            or now - last_sent["at"] >= 4.0
        ):
            last_sent = {"progress": progress_now, "stage": stage_now, "at": now}
            _emit_progress(progress_now, stage_now)
        time.sleep(1.5)
    else:
        raise RuntimeError(f"渲染超时：{duration:g}s 的片段等了 {wait_s:.0f}s 仍未完成")

    if failure:
        raise RuntimeError(f"渲染失败：{failure}")

    if audio_path.startswith("http"):
        stem = f"repaint_{seed}" if repaint else f"ace_{seed}"
        target = output_dir / f"{stem}.wav"
        _download(audio_path, target)
    else:
        target = output_dir / f"{Path(audio_path).stem}.wav"
        if Path(audio_path).resolve() != target.resolve():
            shutil.copy2(audio_path, target)

    if generated_codes:
        (output_dir / f"{target.stem}_codes.txt").write_text(generated_codes, encoding="utf-8")

    print("AUDIOFLOW_MEMORY=" + json.dumps({
        "device": server["device"], "server": base,
    }, ensure_ascii=False), flush=True)
    print("AUDIOFLOW_RENDER=" + json.dumps({
        "audio": str(target),
        "seed": seed,
        "model": loaded_model,
        "caption": caption,
        "notes": len(notes),
        "melody_control": "prompt-only",
        "engine": "ace-step-1.5",
        "device": server["device"],
        "audio_codes_chars": len(generated_codes),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
