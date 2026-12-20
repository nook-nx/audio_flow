"""常驻 ASR 进程：模型只加载一次，之后按行收请求。

为什么需要它：渲染刚结束时引擎的 5Hz LM 与 DiT 还占着提交额度，临时
起一个 faster-whisper 子进程常在模型初始化时 `mkl_malloc: failed`。
重试三次仍可能连续失败（实测一整轮 10 次迭代都没拿到咬字读数）。
把模型提前加载好、进程常驻，后续每次转写只做推理，不再申请大块内存。

调用约定：stdin 每行一个 JSON 请求；成功时 stdout 回一行
`AUDIOFLOW_ASR={...}`；模型加载完成先回 `AUDIOFLOW_ASR_READY`。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
# Intel MKL 默认线程层在提交额度紧张时会一次申请大块内存并
# `mkl_malloc: failed`；GNU 线程层按单线程分配，实测可在同样余量下加载。
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

# 父进程用 UTF-8 写 JSON，子进程默认按 Windows 本地代码页读 stdin：中文歌词
# 会被解成乱码，ASR 于是“听不到目标词”，相似度恒为 0.0。实测同一段音频
# 手工用 UTF-8 桥接是 0.28，常驻进程却是 0.0。管道两端必须钉死同一编码。
for stream in (sys.stdin, sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001 - 没有 reconfigure 的环境不阻断转写
        pass


def _payload(report: dict) -> dict:
    return {
        "similarity": float(report.get("similarity") or 0.0),
        "ok": bool(report.get("ok")),
        "expected_chars": int(report.get("expected_chars") or 0),
        "heard_chars": int(report.get("heard_chars") or 0),
        "transcript": str(report.get("transcript") or ""),
        "suspicious_count": int(report.get("suspicious_count") or 0),
        "suspicious": list(report.get("suspicious") or [])[:20],
        "warnings": list(report.get("warnings") or []),
    }


def main() -> int:
    engine_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("")
    if not (engine_root / "server" / "audio" / "asr_check.py").is_file():
        print(f"ASR server: engine_root 无效 {engine_root}", file=sys.stderr, flush=True)
        return 2
    sys.path.insert(0, str(engine_root))
    from server.audio.asr_check import _model, check_pronunciation

    # 先把权重和 MKL 工作区一次性分配好；这一步失败就明确退出，
    # 由父进程退回一次性桥接（并记录失败原因），不在这里假装就绪。
    _model()
    print("AUDIOFLOW_ASR_READY", flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            audio = Path(str(request.get("audio") or ""))
            lyrics = str(request.get("lyrics") or "")
            if not audio.is_file():
                raise FileNotFoundError(f"音频不存在 {audio}")
            if not lyrics.strip():
                raise ValueError("目标歌词为空")
            report = check_pronunciation(
                audio, lyrics, language=str(request.get("language") or "zh")
            )
            print("AUDIOFLOW_ASR=" + json.dumps(_payload(report), ensure_ascii=False),
                  flush=True)
        except Exception as exc:  # noqa: BLE001 - 单次请求失败不能杀常驻进程
            print("AUDIOFLOW_ASR_ERROR=" + json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False,
            ), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
