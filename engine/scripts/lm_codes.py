"""LM 阶段：只起 4B LM，在 XPU 上把歌词出成 audio codes 后退出。

存在的理由：16.5GiB 的卡装不下 4B LM（7.9G）和 XL SFT（9.3G）同时驻留，
所以链路拆成两段，两段各自独占 XPU：

    lm_codes.py  →  audio codes  →  render_standalone.py（DiT only）

调用约定：
    python scripts/lm_codes.py <request.json>
成功时 stdout 打印一行 `AUDIOFLOW_CODES={...}`，失败非零退出。

请求字段（除 temperature 外都是歌词/编曲事实，不能由渲染层改）：
    lyrics, caption, duration, bpm, keyscale, timesignature, language,
    seed, temperature(可选，默认读模型契约), output(可选，落盘路径)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

PROFILE_PATH = ENGINE / "model_profiles.json"


def _log(msg: str) -> None:
    print(f"[lm_codes] {msg}", file=sys.stderr, flush=True)


def _progress(stage: str) -> None:
    """阶段提示（这一步没有百分比）：AudioFlow 逐行读 stdout，实时显示当前环节。"""
    print("AUDIOFLOW_PROGRESS=" + json.dumps(
        {"progress": None, "stage": stage}, ensure_ascii=False,
    ), flush=True)


def _contract_codes_block() -> dict:
    try:
        data = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"读不到模型 profile：{PROFILE_PATH}（{exc}）") from exc
    name = data.get("active_profile")
    block = ((data.get("profiles") or {}).get(name) or {}).get("codes") or {}
    if not block:
        raise RuntimeError(f"profile {name} 没有 codes 参数，拒绝猜默认值")
    return block


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: lm_codes.py <request.json>", file=sys.stderr)
        return 2

    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    lyrics = str(req.get("lyrics") or "").strip()
    caption = str(req.get("caption") or "").strip()
    duration = float(req.get("duration") or 0)
    if not lyrics or not caption or duration <= 0:
        raise RuntimeError("请求缺少 lyrics / caption / duration")

    contract = _contract_codes_block()
    lm_model = str(contract.get("lm_model") or "acestep-5Hz-lm-4B")
    temperature = float(req.get("temperature") or contract.get("temperature") or 0.85)
    seed = int(req.get("seed") or 0)
    metadata = {
        "bpm": str(int(req.get("bpm") or 92)),
        "keyscale": str(req.get("keyscale") or "C major"),
        "timesignature": str(req.get("timesignature") or "4"),
        "language": str(req.get("language") or "zh"),
        "duration": str(int(round(duration))),
    }

    from acestep.llm_inference import LLMHandler
    from start_engine import stop_server

    # LM 要独占 XPU：先把可能还驻留的 DiT 服务停掉。
    stop_server()

    import torch

    def wait_xpu(free_gb: float = 15.0, seconds: float = 20.0) -> None:
        # terminate 只是发信号，XPU 上的页要几秒才真正回收。抢在这之前加载，
        # 会撞上"还剩 12.85GiB 却连 48MiB 都分配不出来"的假 OOM。
        deadline = time.time() + seconds
        while time.time() < deadline:
            try:
                torch.xpu.empty_cache()
                free, total = torch.xpu.mem_get_info(0)
            except Exception:
                return
            if free >= free_gb * 2 ** 30:
                _log(f"xpu free {free / 2 ** 30:.1f}GiB / {total / 2 ** 30:.1f}GiB")
                return
            time.sleep(1.0)
        _log("xpu 显存回收偏慢，直接尝试加载")

    _progress("等待 XPU 显存")
    wait_xpu()
    _progress("加载 4B LM")
    handler = LLMHandler()
    _log(f"loading LM {lm_model} on xpu")
    started = time.time()
    status, ok = "", False
    for attempt in range(1, 3):
        status, ok = handler.initialize(
            checkpoint_dir=str(ENGINE / "checkpoints"),
            lm_model_path=lm_model,
            backend="pt",
            device="xpu",
            offload_to_cpu=False,
        )
        if ok:
            break
        _log(f"LM 初始化第 {attempt} 次失败：{str(status)[:300]}")
        if "memory" not in str(status).lower():
            break
        wait_xpu(15.0, 10.0)
        handler = LLMHandler()
    if not ok:
        raise RuntimeError(f"LM 初始化失败：{status}")
    _log(f"LM ready in {time.time() - started:.1f}s")

    _progress("生成 audio codes")
    _log(f"generating codes for {duration:g}s (temperature={temperature}, seed={seed or 'random'})")
    result = handler.generate_with_stop_condition(
        caption=caption,
        lyrics=lyrics,
        infer_type="llm_dit",
        temperature=temperature,
        use_constrained_decoding=True,
        target_duration=duration,
        user_metadata=metadata,
        use_cot_metas=True,
        use_cot_caption=False,
        use_cot_language=False,
        batch_size=1,
        seeds=[seed] if seed else None,
    )
    codes = str(result.get("audio_codes") or "")
    if not result.get("success") or not codes:
        raise RuntimeError(f"codes 生成失败：{result.get('error') or result}")

    payload = {
        "lm_model": lm_model,
        "device": "xpu",
        "temperature": temperature,
        "seed": seed,
        "target_duration": duration,
        "audio_codes": codes,
        "codes_len": len(codes),
        "codes_count": codes.count("<|audio_code_"),
        "metadata": result.get("metadata") or metadata,
    }
    output = req.get("output")
    if output:
        out_path = Path(str(output))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        _log(f"wrote {out_path}")

    handler.unload()
    print("AUDIOFLOW_CODES=" + json.dumps(payload, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - CLI 边界
        print(f"[lm_codes] failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
