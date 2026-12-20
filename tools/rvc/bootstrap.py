"""补齐 AudioFlow 内置 RVC 音色。

只做三件事：下载基础模型、下载内置中文音色、生成试听。
模型权重不进 Git；在新机器上跑一次这个脚本，音色库就会恢复。

  python tools/rvc/bootstrap.py

默认走 hf-mirror.com，失败时自动回退 huggingface.co。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
VOICE_ROOT = PROJECT / "data" / "voice" / "models"
BASE = ROOT / "base"
RUNTIME = ROOT / "runtime"
AUDITION_SOURCE = ROOT / "audition" / "source.wav"
MIRRORS = ("https://hf-mirror.com", "https://huggingface.co")

BASE_FILES = {
    "vec-768-layer-12.onnx": "ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx",
    "rmvpe.pt": "Huxleyy/rvc_onnx_version/resolve/main/baseline/rmvpe.pt",
}

VOICES = [
    {
        "folder": "晴岚",
        "file": "qinglan",
        "pth": "FanFierik/MoQingxian/resolve/main/MoQingxian.zip",
        "index": "",
        "archive": True,
        "meta": {
            "name": "晴岚", "order": 2, "label": "女声 · 清亮",
            "gender": "female", "tone": "清晰、偏虚拟歌手、适合流行与古风",
            "source": "builtin", "builtin": True, "engine": "rvc-v2", "sample_rate": 40000,
            "index_rate": 0.25,
            "license": "模型来源：FanFierik/MoQingxian（HuggingFace）；仅本地使用，商用/分发需自行确认授权。",
            "note": "中文虚拟歌手模型，咬字清晰，检索比例 25%。",
        },
        "pitch": 0,
        "index_rate": 0.25,
    },
    {
        "folder": "晚星",
        "file": "wanxing",
        "pth": "dishen0129/GemT/resolve/main/GemT.pth",
        "index": "dishen0129/GemT/resolve/main/added_IVF923_Flat_nprobe_1_My-Voice_v2.index",
        "meta": {
            "name": "晚星", "order": 3, "label": "女声 · 成熟",
            "gender": "female", "tone": "厚实、有颗粒感、适合流行与摇滚",
            "source": "builtin", "builtin": True, "engine": "rvc-v2", "sample_rate": 40000,
            "index_rate": 0.25,
            "license": "模型来源：dishen0129/GemT（HuggingFace）；仅本地使用，商用/分发需自行确认授权。",
            "note": "中文女声，检索比例 25% 优先保留咬字。",
        },
        "pitch": 0,
        "index_rate": 0.25,
    },
]


def download(rel: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 1024 * 1024:
        print(f"  已存在 {dst.name}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    last: Exception | None = None
    for mirror in MIRRORS:
        url = f"{mirror}/{rel}"
        try:
            print(f"  下载 {dst.name} ← {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "AudioFlow/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, dst.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            return
        except Exception as exc:  # noqa: BLE001 - 换镜像重试
            last = exc
            dst.unlink(missing_ok=True)
    raise RuntimeError(f"{rel} 下载失败：{last}")


def ensure_runtime() -> None:
    (RUNTIME / "base_model").mkdir(parents=True, exist_ok=True)
    configs = RUNTIME / "configs"
    if not configs.is_dir():
        import rvc_python

        shutil.copytree(Path(rvc_python.__file__).parent / "configs", configs)
    shutil.copyfile(BASE / "rmvpe.pt", RUNTIME / "base_model" / "rmvpe.pt")


def install_voice(voice: dict) -> None:
    folder = VOICE_ROOT / voice["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    pth = folder / f"{voice['file']}.pth"
    index = folder / f"{voice['file']}.index"
    if voice.get("archive"):
        if not pth.is_file() or not index.is_file():
            import zipfile

            zip_path = folder / f"{voice['file']}.zip"
            download(voice["pth"], zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                for item in archive.namelist():
                    if item.endswith(".pth") and not pth.is_file():
                        with archive.open(item) as src, pth.open("wb") as out:
                            shutil.copyfileobj(src, out)
                    elif item.endswith(".index") and not index.is_file():
                        with archive.open(item) as src, index.open("wb") as out:
                            shutil.copyfileobj(src, out)
            zip_path.unlink(missing_ok=True)
    elif pth.is_file() and index.is_file():
        print(f"  已存在 {pth.name} / {index.name}")
    else:
        if not pth.is_file():
            download(voice["pth"], pth)
        if not index.is_file():
            download(voice["index"], index)
    (folder / "meta.json").write_text(
        json.dumps(voice["meta"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    audition = folder / "audition.wav"
    if audition.is_file() and audition.stat().st_mtime >= pth.stat().st_mtime:
        print(f"  已存在 {voice['folder']}/audition.wav")
        return
    if not AUDITION_SOURCE.is_file():
        print("  缺少 audition/source.wav，跳过试听生成")
        return
    index = folder / f"{voice['file']}.index"
    cmd = [
        sys.executable, str(ROOT / "infer.py"),
        "--model", str(pth), "--input", str(AUDITION_SOURCE),
        "--output", str(audition), "--pitch", str(voice["pitch"]),
        "--index-rate", str(voice.get("index_rate", 0.75)), "--f0", "rmvpe",
    ]
    if index.is_file():
        cmd += ["--index", str(index)]
    subprocess.run(cmd, check=True)


def main() -> int:
    print("[1/3] 基础模型")
    for name, rel in BASE_FILES.items():
        download(rel, BASE / name)

    print("[2/3] 运行时配置")
    ensure_runtime()

    print("[3/3] 内置音色")
    for voice in VOICES:
        print(f"  {voice['folder']}")
        install_voice(voice)

    print("完成。重启后端后，声音工坊会出现可试听的中文音色。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
