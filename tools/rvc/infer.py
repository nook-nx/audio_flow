"""AudioFlow 内置 RVC 推理入口。

为什么不用官方 `rvc-python` 的 RVCInference：
- 它启动时会从 huggingface 下载 hubert_base.pt / rmvpe.pt，桌面端离线不可用；
- 它的 HuBERT 依赖 fairseq，Windows + Python 3.11 很难装。

这里做了两件事，仍然复用 rvc-python 的 RVC 声码器和切段逻辑：
1. 用 ONNX 版 ContentVec（vec-768-layer-12.onnx）替代 fairseq HuBERT；
2. rmvpe / 声码器仍走 PyTorch，模型目录由 AudioFlow 自己管理。

用法与 interface/voice.py 的 `_build_cmd` 完全对齐：
  python tools/rvc/infer.py --model xx.pth --input in.wav --output out.wav \
      --pitch 0 --index xx.index --index-rate 0.75 --f0 rmvpe
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "base"
RUNTIME = ROOT / "runtime"
VEC_MODEL = BASE / "vec-768-layer-12.onnx"


def _stage(text: str, progress: int | None = None) -> None:
    print(f"stage={text}", flush=True)
    if progress is not None:
        print(f"progress={max(0, min(100, progress))}", flush=True)


class OnnxContentVec:
    """最小化 fairseq HuBERT 替身，只实现 pipeline 用到的 extract_features。"""

    def __init__(self, path: Path, device: str = "cpu") -> None:
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def to(self, _device: str) -> "OnnxContentVec":
        return self

    def eval(self) -> "OnnxContentVec":
        return self

    def half(self) -> "OnnxContentVec":
        return self

    def float(self) -> "OnnxContentVec":
        return self

    def extract_features(self, source, padding_mask=None, output_layer: int = 12):
        del padding_mask, output_layer
        wav = source.detach().cpu().numpy().astype(np.float32, copy=False)
        if wav.ndim == 2:
            # pipeline 传进来的是 (1, N)，不是 (N, 2)；不要把时间轴平均掉。
            if wav.shape[0] == 1:
                wav = wav[0]
            else:
                wav = wav.mean(axis=-1)
        wav = np.ascontiguousarray(wav.reshape(1, 1, -1))
        out = self.session.run(None, {self.input_name: wav})[0]
        return (torch.from_numpy(np.ascontiguousarray(out)).float(),)


def _install_fairseq_stub() -> None:
    """rvc_python.modules.vc.utils 在 import 时会拉 fairseq；这里给一个空壳。"""
    if "fairseq" in sys.modules:
        return
    fairseq = types.ModuleType("fairseq")
    checkpoint_utils = types.ModuleType("fairseq.checkpoint_utils")
    fairseq.checkpoint_utils = checkpoint_utils  # type: ignore[attr-defined]
    sys.modules["fairseq"] = fairseq
    sys.modules["fairseq.checkpoint_utils"] = checkpoint_utils


def _load_hubert(_config, _lib_dir):
    if not VEC_MODEL.is_file():
        raise FileNotFoundError(f"缺少 ContentVec ONNX：{VEC_MODEL}")
    return OnnxContentVec(VEC_MODEL, device=getattr(_config, "device", "cpu"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pitch", type=int, default=0)
    parser.add_argument("--index", default="")
    parser.add_argument("--index-rate", type=float, default=0.75)
    parser.add_argument("--protect", type=float, default=0.33)
    parser.add_argument("--filter-radius", type=int, default=3)
    parser.add_argument("--f0", default="rmvpe", choices=["rmvpe", "crepe", "harvest", "pm"])
    args = parser.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"音色权重不存在：{model_path}")
    if not input_path.is_file():
        raise FileNotFoundError(f"输入音频不存在：{input_path}")

    os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) - 1)))
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    _install_fairseq_stub()

    _stage("加载音色", 6)
    from rvc_python.configs.config import Config
    from rvc_python.modules.vc import modules as vc_modules

    vc_modules.load_hubert = _load_hubert
    config = Config(str(RUNTIME), "cpu")
    vc = vc_modules.VC(str(RUNTIME), config)
    vc.get_vc(str(model_path), version="v2")

    _stage("读取音频", 12)
    index_path = str(Path(args.index).expanduser().resolve()) if args.index else ""
    # faiss 的 C++ 文件读取在 Windows 上不认中文路径，复制到临时 ASCII 路径再给索引。
    if index_path and not index_path.isascii():
        import shutil
        import tempfile

        ascii_index = Path(tempfile.gettempdir()) / f"af-rvc-{model_path.stem}.index"
        shutil.copyfile(index_path, ascii_index)
        index_path = str(ascii_index)
    _stage("推理", 18)
    # pipeline 本身不打进度；给前端一个按音频时长走的估算心跳，避免 20% 卡住。
    duration = max(0.1, sf.info(str(input_path)).duration)
    stop_tick = threading.Event()

    def heartbeat() -> None:
        began = time.monotonic()
        while not stop_tick.wait(2.0):
            ratio = min(1.0, (time.monotonic() - began) / max(duration * 1.2, 1.0))
            print(f"progress={min(86, 21 + int(ratio * 65))}", flush=True)

    ticker = threading.Thread(target=heartbeat, daemon=True, name="rvc-progress")
    ticker.start()
    try:
        result = vc.vc_single(
            sid=0,
            input_audio_path=str(input_path),
            f0_up_key=int(args.pitch),
            f0_method=args.f0,
            file_index=index_path,
            index_rate=float(args.index_rate),
            filter_radius=int(args.filter_radius),
            resample_sr=0,
            rms_mix_rate=1.0,
            protect=float(args.protect),
            f0_file="",
            file_index2="",
        )
    finally:
        stop_tick.set()
    if isinstance(result, tuple) or not isinstance(result, np.ndarray):
        raise RuntimeError(str(result))

    _stage("写入结果", 90)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), result, vc.tgt_sr, subtype="PCM_16")
    _stage("完成", 100)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - 命令行入口要把真实原因带回后端
        print(f"error={exc}", file=sys.stderr, flush=True)
        raise
