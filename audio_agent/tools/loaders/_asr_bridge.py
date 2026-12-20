"""ASR 回读桥：在**引擎解释器**里跑 faster-whisper，把成品唱词转写回来。

为什么不能在新项目解释器里直接 import：
`faster-whisper` 只装在旧项目的 XPU 环境里，新项目解释器没有这个包。
在第二个环境里再装一份不是"多一条路"，而是多一份会漂移的依赖——同一段音频
在两套 ctranslate2 版本上转写的错字位置会不同，而"相似度"是要跨 take 比较的。

所以这里沿用渲染桥的同一种做法：用宿主探测发现的解释器执行本文件，
本文件自己把旧项目根注入 sys.path，再调它已经验证过的
`server.audio.asr_check.check_pronunciation`。

调用约定：python _asr_bridge.py <request.json>
成功时 stdout 打印一行 AUDIOFLOW_ASR={...}，失败原样抛错（不返回空结果）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# 权重走镜像：huggingface.co 直连超时会让转写退回空结果/报错。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 引擎的 5Hz LM 与 DiT 同时驻留时系统提交额度很紧：MKL 默认按核数开线程，
# 会一次要一大块内存并报 mkl_malloc。单线程足够转写，且不会再打爆内存。
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("用法: _asr_bridge.py <request.json>", file=sys.stderr)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))

    audio = Path(str(request.get("audio") or ""))
    lyrics = str(request.get("lyrics") or "")
    engine_root = Path(str(request.get("engine_root") or ""))
    language = str(request.get("language") or "zh")
    if not audio.is_file():
        raise SystemExit(f"ASR 桥接失败：音频不存在 {audio}")
    if not lyrics.strip():
        raise SystemExit("ASR 桥接失败：目标歌词为空，无法比对")
    if not (engine_root / "server" / "audio" / "asr_check.py").is_file():
        raise SystemExit(f"ASR 桥接失败：引擎根目录里找不到 asr_check.py：{engine_root}")

    sys.path.insert(0, str(engine_root))
    from server.audio.asr_check import check_pronunciation

    report = check_pronunciation(audio, lyrics, language=language)
    # words 逐字时间戳动辄上万条，喂给决策层没有用处，只会把事件流撑爆。
    # 真正要用的是"像不像"和"差在哪几个字"。
    payload = {
        "similarity": float(report.get("similarity") or 0.0),
        "ok": bool(report.get("ok")),
        "expected_chars": int(report.get("expected_chars") or 0),
        "heard_chars": int(report.get("heard_chars") or 0),
        "transcript": str(report.get("transcript") or ""),
        "suspicious_count": int(report.get("suspicious_count") or 0),
        "suspicious": list(report.get("suspicious") or [])[:20],
        "warnings": list(report.get("warnings") or []),
    }
    print("AUDIOFLOW_ASR=" + json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
