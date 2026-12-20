"""Build SoulX-Singer metadata for 诺可 and the short audition target.

The prompt is a real, dry vocal clip from the user. The target is a score-mode
phrase with the same melody timing as the existing audition source. No generated
audio is used as training or reference data.
"""
from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REF = PROJECT / "data" / "voice_ref" / "user_ref.wav"
SOURCE = PROJECT / "tools" / "rvc" / "audition" / "source.wav"
OUT = PROJECT / "data" / "voice_ref" / "诺可"
SR = 24000

# Relative timings in the trimmed 1.0-5.9 s prompt. The source recording was
# transcribed with faster-whisper word timestamps; split "我在" evenly.
PROMPT_TEXT = ["<SP>", "我", "在", "二", "环", "路", "的", "里", "边",
               "<SP>", "想", "着", "你", "<SP>"]
PROMPT_PHON = ["<SP>", "zh_wo3", "zh_zai4", "zh_er4", "zh_huan2", "zh_lu4",
               "zh_de5", "zh_li3", "zh_bian1", "<SP>", "zh_xiang3",
               "zh_zhe5", "zh_ni3", "<SP>"]
PROMPT_DUR = [0.07, 0.40, 0.40, 0.50, 0.32, 0.60, 0.22, 0.22, 0.72,
              0.18, 0.20, 0.40, 0.60, 0.07]

# The source phrase is 0.02-5.36 s in tools/rvc/audition/source.wav.
TARGET_TEXT = ["<SP>", "我", "假", "装", "看", "窗", "外", "<SP>",
               "其", "实", "在", "看", "你", "发", "呆", "<SP>"]
TARGET_PHON = ["<SP>", "zh_wo3", "zh_jia3", "zh_zhuang1", "zh_kan4",
               "zh_chuang1", "zh_wai4", "<SP>", "zh_qi2", "zh_shi2",
               "zh_zai4", "zh_kan4", "zh_ni3", "zh_fa1", "zh_dai1", "<SP>"]
TARGET_DUR = [0.15, 0.58, 0.28, 0.38, 0.24, 0.26, 0.34, 0.22,
              0.11, 0.11, 0.58, 0.26, 0.64, 0.42, 0.92, 0.15]
# Character intervals in the source, aligned from ASR word timestamps.
TARGET_INTERVALS = [
    (0.02, 0.60), (0.60, 0.88), (0.88, 1.26), (1.26, 1.50),
    (1.50, 1.76), (1.76, 2.10), (2.32, 2.43), (2.43, 2.54),
    (2.54, 3.12), (3.12, 3.38), (3.38, 4.02), (4.02, 4.44),
    (4.44, 5.36),
]


def _midi_median(y: np.ndarray, sr: int, start: float, end: float, fallback: float) -> int:
    seg = y[int(start * sr):int(end * sr)]
    if len(seg) < 2048:
        return int(round(fallback))
    f0, voiced, _ = librosa.pyin(
        seg, fmin=65, fmax=1000, sr=sr, frame_length=1024, hop_length=240
    )
    vals = f0[voiced & np.isfinite(f0)]
    if vals.size == 0:
        return int(round(fallback))
    hz = float(np.median(vals))
    midi = float(librosa.hz_to_midi(hz))
    return int(round(midi))


def _meta(text, phon, dur, pitches, times, note_types, total_ms):
    return {
        "index": "noke_prompt" if text is PROMPT_TEXT else "noke_target",
        "language": "Mandarin",
        "time": [0, int(total_ms)],
        "duration": " ".join(f"{x:.2f}" for x in dur),
        "text": " ".join(text),
        "phoneme": " ".join(phon),
        "note_pitch": " ".join(str(x) for x in pitches),
        "note_type": " ".join(str(x) for x in note_types),
        "f0": "",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(str(REF), always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        sr = SR

    prompt_y = y[int(1.0 * SR):int(5.9 * SR)]
    sf.write(str(OUT / "prompt.wav"), prompt_y, SR, subtype="PCM_16")

    # Prompt pitch: estimate each character from the real user recording.
    prompt_pitches = []
    t = 0.0
    for text, d in zip(PROMPT_TEXT, PROMPT_DUR):
        if text == "<SP>":
            prompt_pitches.append(0)
        else:
            prompt_pitches.append(_midi_median(prompt_y, SR, t, t + d, 60))
        t += d
    # note_type 3 means "continuation of the previous note" and requires a
    # duplicated phoneme entry. Every character here is a single note.
    prompt_types = [1 if x == "<SP>" else 2 for x in PROMPT_TEXT]
    prompt = _meta(PROMPT_TEXT, PROMPT_PHON, PROMPT_DUR, prompt_pitches,
                   None, prompt_types, sum(PROMPT_DUR) * 1000)

    # Target pitch: use the actual melody of the existing audition source.
    sy, ssr = sf.read(str(SOURCE), always_2d=False)
    if sy.ndim > 1:
        sy = sy.mean(axis=1)
    if ssr != SR:
        sy = librosa.resample(sy, orig_sr=ssr, target_sr=SR)
        ssr = SR
    target_pitches = [0]
    for i, (start, end) in enumerate(TARGET_INTERVALS):
        if i == 6:
            target_pitches.append(0)  # phrase break between 外 and 其实
        target_pitches.append(_midi_median(sy, ssr, start, end, target_pitches[-1] or 60))
    target_pitches.append(0)
    # 16 entries: SP + 6 chars + SP + 7 chars + SP
    target_types = [1] + [2] * 6 + [1] + [2] * 7 + [1]
    target = _meta(TARGET_TEXT, TARGET_PHON, TARGET_DUR, target_pitches,
                   None, target_types, sum(TARGET_DUR) * 1000)

    (OUT / "prompt.json").write_text(
        json.dumps([prompt], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "target.json").write_text(
        json.dumps([target], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "voice.json").write_text(
        json.dumps({
            "name": "诺可",
            "engine": "soulx-singer",
            "reference": "prompt.wav",
            "transcript": "我在二环路的里边 想着你",
            "source": "user-upload",
            "note": "用户真人清唱，仅本地使用；不用于训练/分发，除非用户另行授权。",
        }, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("prompt pitches", prompt_pitches)
    print("target pitches", target_pitches)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
