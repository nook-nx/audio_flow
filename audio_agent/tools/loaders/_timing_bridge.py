"""逐字时间轴桥：在引擎解释器里跑 faster-whisper，带回每个词的起止时间。

为什么另起一个桥，而不复用 `_asr_bridge.py`：
那个桥只回答"咬字像不像"，返回体里没有时间；逐字歌词要的是
`words=[{w,start,end}]`。同一份权重、同一段音频，只是把
`word_timestamps=True` 打开，不必再标定一套新模型。

调用约定：python _timing_bridge.py <request.json>
成功时 stdout 打印一行 AUDIOFLOW_TIMING={...}，失败原样抛错。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("用法: _timing_bridge.py <request.json>", file=sys.stderr)
        return 2
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    audio = Path(str(request.get("audio") or ""))
    engine_root = Path(str(request.get("engine_root") or ""))
    language = str(request.get("language") or "zh")
    if not audio.is_file():
        raise SystemExit(f"逐字桥失败：音频不存在 {audio}")
    sys.path.insert(0, str(engine_root))

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # noqa: F841 - 缺能力就明说，别演出空结果
        raise SystemExit(f"逐字桥失败：这个解释器没有 faster_whisper（{exc}）")

    # 与 asr_check 同一份 small/int8 标定；单线程避免和驻留的 LM/DiT 抢内存。
    model = WhisperModel(
        "small", device="cpu", compute_type="int8", cpu_threads=1, num_workers=1,
    )
    segments, info = model.transcribe(
        str(audio), language=language or "zh", beam_size=1,
        vad_filter=False, condition_on_previous_text=False,
        word_timestamps=True,
        # 歌词是已知的：把开头几十个字作为 initial_prompt 喂进去，等于告诉
        # whisper "这段歌大概在唱什么"。歌唱咬字含糊时这一步能把命中率翻一倍。
        initial_prompt=str(request.get("hint") or "") or None,
    )
    words: list[dict[str, object]] = []
    for segment in segments:
        for word in (getattr(segment, "words", None) or []):
            text = str(getattr(word, "word", "") or "").strip()
            if not text:
                continue
            words.append({
                "w": text,
                "start": round(float(getattr(word, "start", 0.0) or 0.0), 3),
                "end": round(float(getattr(word, "end", 0.0) or 0.0), 3),
            })
    payload = {
        "words": words,
        "duration_s": round(float(getattr(info, "duration", 0.0) or 0.0), 3),
        "language": str(getattr(info, "language", language) or language),
    }
    print("AUDIOFLOW_TIMING=" + json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
