"""AudioFlow 内置 SoulX-Singer-SVC 换声入口（参考声线整首换声）。

和 RVC 的区别：
- RVC 需要一个训练好的 `<name>.pth`；
- 这里的音色只有 `reference.wav`（参考声线），用 SoulX-Singer-SVC 做零样本换声，
  不需要歌词 / MIDI，只靠参考音频的音色 + 目标人声的 F0 轮廓。

用法与 interface/voice.py 的 `_build_svc_cmd` 对齐：
  python tools/soulx_svc/convert.py --reference xx/reference.wav --input vocals.wav \
      --output out.wav --backing instrumental.wav --pitch 0 --steps 32 [--device xpu|cpu]

进度协议沿用 RVC 那套（`stage=` / `progress=`），后端逐行解析。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
SOULX = TOOLS / "soulx_singer"
PRETRAINED = SOULX / "pretrained_models" / "SoulX-Singer"
SVC_WEIGHT = PRETRAINED / "model-svc.pt"
SVC_CONFIG = SOULX / "soulxsinger" / "config" / "soulxsinger.yaml"
RMVPE_WEIGHT = TOOLS / "rvc" / "runtime" / "base_model" / "rmvpe.pt"

SAMPLE_RATE = 24000
HOP = 480
F0_RATE = SAMPLE_RATE // HOP  # 50 fps


def _stage(text: str, progress: int | None = None) -> None:
    print(f"stage={text}", flush=True)
    if progress is not None:
        print(f"progress={max(0, min(100, progress))}", flush=True)


def _pick_device(prefer: str) -> str:
    if prefer != "auto":
        return prefer
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():  # type: ignore[attr-defined]
            return "xpu"
    except Exception:  # noqa: BLE001 - XPU 探测失败就退回 CPU
        pass
    return "cpu"


def _load_audio(path: Path) -> np.ndarray:
    """统一成 24k 单声道 float32；不走 ffmpeg，WAV/FLAC 都够用。"""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(wav.astype(np.float32))


class _F0Extractor:
    """复用 RVC 自带的 RMVPE 权重，避免再下一份 F0 模型。"""

    def __init__(self, device: str) -> None:
        import types

        # rvc_python/__init__ 会连带 import 带 fairseq 的 VC 模块，这里给个空壳绕开
        if "fairseq" not in sys.modules:
            fairseq = types.ModuleType("fairseq")
            checkpoint_utils = types.ModuleType("fairseq.checkpoint_utils")
            fairseq.checkpoint_utils = checkpoint_utils  # type: ignore[attr-defined]
            sys.modules["fairseq"] = fairseq
            sys.modules["fairseq.checkpoint_utils"] = checkpoint_utils
        from rvc_python.lib.rmvpe import RMVPE

        self.device = "cuda" if device.startswith("cuda") else "cpu"
        self.model = RMVPE(str(RMVPE_WEIGHT), is_half=False, device=self.device)

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        import librosa

        wav16 = librosa.resample(wav, orig_sr=SAMPLE_RATE, target_sr=16000) if SAMPLE_RATE != 16000 else wav
        f0_100 = np.asarray(self.model.infer_from_audio(wav16.astype(np.float32), thred=0.03), dtype=np.float32)
        total = max(1, int(round(len(wav) / HOP)))
        if f0_100.size == 0:
            return np.zeros(total, dtype=np.float32)
        # RMVPE 出的是 100 fps，按时间轴线性重采样到 50 fps
        src_t = np.arange(f0_100.size) / 100.0
        dst_t = np.arange(total) / float(F0_RATE)
        return np.interp(dst_t, src_t, f0_100).astype(np.float32)


def _build_model(device: str):
    sys.path.insert(0, str(SOULX))
    from soulxsinger.models.soulxsinger_svc import SoulXSingerSVC
    from soulxsinger.utils.file_utils import load_config

    if not SVC_WEIGHT.is_file():
        raise FileNotFoundError(
            f"缺少 SVC 权重：{SVC_WEIGHT}（hf download Soul-AILab/SoulX-Singer model-svc.pt）"
        )
    config = load_config(str(SVC_CONFIG))
    model = SoulXSingerSVC(config).to(device)
    checkpoint = torch.load(str(SVC_WEIGHT), weights_only=False, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model, config


def _mix(vocal: np.ndarray, backing: np.ndarray | None, src_len: int) -> np.ndarray:
    if backing is None:
        return vocal
    n = min(len(vocal), len(backing))
    mixed = vocal[:n] + backing[:n]
    peak = float(np.max(np.abs(mixed))) if mixed.size else 1.0
    if peak > 1.0:
        mixed = mixed / peak * 0.98
    # 换声结果比目标短/长时按原始人声长度收尾，避免尾巴被切
    if len(mixed) < src_len:
        mixed = np.pad(mixed, (0, min(src_len - len(mixed), len(backing) - len(mixed))))
    return mixed.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="音色参考音频（reference.wav）")
    parser.add_argument("--input", required=True, help="待换声的人声")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backing", default="", help="伴奏，给的话换声后混回去")
    parser.add_argument("--pitch", type=int, default=0)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="按参考声线与目标人声的 F0 中位数自动变调（默认关，靠 --pitch 手动控制）",
    )
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "xpu", "cuda"])
    args = parser.parse_args()

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    # 桌面端进程不一定带镜像变量；whisper-base 从 HF 走，直连会长时间挂住
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))

    reference = Path(args.reference).expanduser().resolve()
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    backing_path = Path(args.backing).expanduser().resolve() if args.backing else None
    for path in [reference, source] + ([backing_path] if backing_path else []):
        if not path.is_file():
            raise FileNotFoundError(f"输入不存在：{path}")

    device = _pick_device(args.device)
    _stage(f"读取音频（{device}）", 4)
    prompt_wav = _load_audio(reference)
    target_wav = _load_audio(source)
    backing = _load_audio(backing_path) if backing_path else None

    _stage("提取音高轮廓", 12)
    extract_f0 = _F0Extractor(device)
    prompt_f0 = extract_f0(prompt_wav)
    target_f0 = extract_f0(target_wav)
    voiced = float(np.count_nonzero(target_f0)) / max(1, target_f0.size)
    print(f"info=目标人声 voiced 比例 {voiced:.2%}", flush=True)

    _stage("加载 SVC 模型", 20)
    model, consts = _build_model(device)

    pt = torch.from_numpy(prompt_wav).unsqueeze(0).to(device)
    gt = torch.from_numpy(target_wav).unsqueeze(0).to(device)
    pt_f0 = torch.from_numpy(prompt_f0).unsqueeze(0).to(device)
    gt_f0 = torch.from_numpy(target_f0).unsqueeze(0).to(device)

    duration = len(target_wav) / float(SAMPLE_RATE)
    _stage(f"分段换声（{duration:.0f}s）", 26)
    started = time.time()
    # SVC 内部按 30s 一段串行跑，中间不打进度；给前端一条按时长估算的心跳
    stop_tick = threading.Event()
    estimate = max(40.0, duration * 8.0 + 60.0)

    def heartbeat() -> None:
        began = time.monotonic()
        while not stop_tick.wait(3.0):
            ratio = min(0.99, (time.monotonic() - began) / estimate)
            print(f"progress={min(90, 27 + int(ratio * 63))}", flush=True)

    ticker = threading.Thread(target=heartbeat, daemon=True, name="svc-progress")
    ticker.start()
    try:
        with torch.no_grad():
            generated, applied = model.infer(
                pt_wav=pt,
                gt_wav=gt,
                pt_f0=pt_f0,
                gt_f0=gt_f0,
                auto_shift=bool(args.auto),
                pitch_shift=int(args.pitch),
                n_steps=int(args.steps),
                cfg=float(args.cfg),
                use_fp16=False,
            )
    finally:
        stop_tick.set()
    vocal = generated.squeeze().float().cpu().numpy()
    print(
        f"info=换声完成 {round(time.time() - started, 1)}s 变调 {applied:+d} 半音"
        f"（{consts.audio.sample_rate} Hz）",
        flush=True,
    )

    _stage("混回伴奏", 92)
    mixed = _mix(vocal, backing, len(target_wav))
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), mixed, SAMPLE_RATE, subtype="PCM_24")
    _stage("完成", 100)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - 命令行入口要把真实原因带回后端
        print(f"error={exc}", file=sys.stderr, flush=True)
        raise
