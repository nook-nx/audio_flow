"""音色替换（RVC）数据层：音色库 + 推理引擎探测 + 转换任务。

设计原则和 studio.py 一致——只报告机器上真实存在的东西：

* 音色库就是磁盘上的 `<voice_root>/<音色名>/xxx.pth`（可选 `*.index`），
  没有模型就返回空数组，不编造音色；
* 推理引擎不存在时 `engine.ready=false`，接口直接 501 说明缺什么，
  绝不假装转换成功；
* 真跑推理时，任务在后台线程里跑子进程，前端轮询 `GET /revoice/{id}`。

引擎接入点（优先级从上到下）：

1. 环境变量 `AUDIOFLOW_RVC_CMD`：命令模板，支持 `{input} {output} {model}
   {index} {pitch} {index_rate} {f0} {python}` 占位符，程序和参数用空格分隔，
   带空格的路径由后端自动加引号。子进程往 stdout 打印 `stage=xxx` /
   `progress=42` 就能把进度显示到界面上。
2. 项目内脚本 `tools/rvc/infer.py`：按固定参数调用
   `--model/--input/--output/--pitch/--index/--index-rate/--f0`。
"""
from __future__ import annotations

import json
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import soundfile as sf
import numpy as np
from fastapi import APIRouter, Body, HTTPException, Query, Request

from audio_agent.paths import PROJECT_ROOT, data_dir
from interface import studio as studio_api

router = APIRouter(prefix="/api/voice", tags=["voice"])

_PTH_EXT = ".pth"
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_TRAIN_LOCK = threading.Lock()
_JOB_LIMIT = 24
_PITCH_RANGE = (-24, 24)
_RVC_DIR = PROJECT_ROOT / "tools" / "rvc"
_RVC_VEC = _RVC_DIR / "base" / "vec-768-layer-12.onnx"
_RVC_RMVPE = _RVC_DIR / "runtime" / "base_model" / "rmvpe.pt"
_SVC_SCRIPT = PROJECT_ROOT / "tools" / "soulx_svc" / "convert.py"
_SVC_WEIGHT = (
    PROJECT_ROOT / "tools" / "soulx_singer" / "pretrained_models" / "SoulX-Singer" / "model-svc.pt"
)


def voice_root() -> Path:
    raw = os.environ.get("AUDIOFLOW_VOICE_DIR", "").strip()
    root = Path(raw).expanduser() if raw else data_dir() / "voice" / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _out_root() -> Path:
    root = data_dir() / "voice" / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _library_root() -> Path:
    """换声成品落地到这一层，曲库（studio 的 render 扫描）才看得见。

    以前结果只躺在换声输出目录（原 rvc_out），界面提示"去曲库试听"却查无此歌——
    成品必须落在被扫描的目录里，提示才算兑现。
    """
    root = data_dir() / "renders"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _library_name(track: dict[str, Any], model_name: str) -> str:
    stamp = time.strftime("%m%d-%H%M%S")
    title = re.sub(r"[\\/:*?\"<>|]+", " ", str(track.get("title") or "未命名")).strip()[:40]
    return f"{title}（{_slug(model_name)}）{stamp}.wav"


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def _slug(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_-]+", "-", text).strip("-")[:32] or "voice"


def _sample_rate_from_name(name: str) -> int | None:
    match = re.search(r"(\d{2})\s*[kK]", name)
    if match:
        value = int(match.group(1)) * 1000
        return value if value in (32000, 40000, 44100, 48000) else None
    return None


def _int_or(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _float_or(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _model_id(name: str) -> str:
    import hashlib

    return hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]


def _scan_models() -> list[dict[str, Any]]:
    root = voice_root()
    found: list[dict[str, Any]] = []

    def add(pth: Path | None, label: str, folder: Path | None = None) -> None:
        base = pth.parent if pth is not None else (folder or root / label)
        index = next(iter(sorted(base.glob("*.index"))), None) if pth is not None else None
        meta: dict[str, Any] = {}
        meta_path = base / "meta.json"
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, ValueError):
                meta = {}
        audition = base / "audition.wav"
        audition_s: float | None = None
        if audition.is_file():
            try:
                info = sf.info(str(audition))
                audition_s = round(info.frames / float(info.samplerate), 1) if info.samplerate else None
            except Exception:  # noqa: BLE001 - 试听文件坏了就当作没有
                audition = Path()
        try:
            weight = pth or audition
            size_mb = round(weight.stat().st_size / (1024 * 1024), 2)
            mtime = weight.stat().st_mtime
        except OSError:
            size_mb, mtime = 0.0, 0.0
        reference = base / str(meta.get("reference") or "reference.wav")
        found.append(
            {
                "id": _model_id(label),
                "name": str(meta.get("name") or label),
                "pth": str(pth.resolve()) if pth is not None else None,
                "index": str(index.resolve()) if index else None,
                "reference": str(reference.resolve()) if reference.is_file() else None,
                "audition": str(audition.resolve()) if audition.is_file() else None,
                "audition_s": audition_s,
                "size_mb": size_mb,
                "sample_rate": meta.get("sample_rate") or (
                    _sample_rate_from_name(f"{label} {pth.name}") if pth is not None else None
                ),
                "added_at": _iso(mtime),
                "mtime": mtime,
                "source": meta.get("source") or ("trained" if meta else "imported"),
                "builtin": bool(meta.get("builtin")),
                "engine": str(meta.get("engine") or ("rvc-v2" if pth is not None else "")),
                "showcase": bool(meta.get("showcase", True)),
                "label": str(meta.get("label") or ""),
                "gender": str(meta.get("gender") or ""),
                "tone": str(meta.get("tone") or ""),
                "order": _int_or(meta.get("order"), 999),
                "index_rate": _float_or(meta.get("index_rate"), 0.75),
                "meta": meta,
            }
        )

    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir():
            pth = next(iter(sorted(entry.glob(f"*{_PTH_EXT}"))), None)
            if pth:
                add(pth, entry.name)
            elif (entry / "audition.wav").is_file() and (entry / "meta.json").is_file():
                # 参考声线（SoulX-Singer zero-shot）没有 .pth，只有参考音频和试听。
                add(None, entry.name, entry)
        elif entry.suffix.lower() == _PTH_EXT:
            add(entry, entry.stem)

    found.sort(key=lambda m: (m.get("order", 999), m["name"].lower()))
    return found


def _model_by_id(model_id: str) -> dict[str, Any]:
    for model in _scan_models():
        if model["id"] == model_id:
            return model
    raise HTTPException(status_code=404, detail=f"音色库里没有这个音色：{model_id}")


def _env_cmd() -> str:
    raw = os.environ.get("AUDIOFLOW_RVC_CMD", "").strip()
    if raw:
        return raw
    # .env 里也认，方便桌面版写死；不覆盖真实环境变量
    try:
        from audio_agent.config import env_file

        path = Path(env_file())
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("AUDIOFLOW_RVC_CMD=") and "=" in line:
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:  # noqa: BLE001 - 读不到配置就当作没配
        pass
    return ""


def _engine() -> dict[str, Any]:
    """探测推理引擎；只返回机器上真的能用的那一档。"""
    template = _env_cmd()
    if template:
        return {
            "ready": True,
            "kind": "cmd",
            "detail": "自定义 RVC 命令（AUDIOFLOW_RVC_CMD）",
            "template": template,
        }

    local_script = _RVC_DIR / "infer.py"
    if local_script.is_file():
        missing = [str(path) for path in (_RVC_VEC, _RVC_RMVPE) if not path.is_file()]
        if missing:
            return {
                "ready": False,
                "kind": "local",
                "detail": "项目内 RVC 引擎缺少基础模型：" + "、".join(missing),
                "hint": "重新运行 tools/rvc/bootstrap.py 补齐 ContentVec 和 RMVPE。",
                "missing": missing,
            }
        return {
            "ready": True,
            "kind": "local",
            "detail": "项目内 RVC 引擎（ContentVec ONNX + RMVPE）",
            "script": str(local_script),
        }

    missing: list[str] = []
    if not shutil.which("python"):
        missing.append("python")
    return {
        "ready": False,
        "kind": "none",
        "detail": "没有找到 RVC 推理环境：需要 rvc-python / RVC WebUI 的推理脚本",
        "hint": (
            "把推理命令写进环境变量 AUDIOFLOW_RVC_CMD，例如："
            'python -m rvc_python infer --model "{model}" --input "{input}" --output "{output}" '
            '--pitch {pitch}；或把脚本放到 tools/rvc/infer.py。'
        ),
        "missing": missing,
    }


def _demucs_ready() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("demucs") is not None
    except Exception:  # noqa: BLE001
        return False


def _svc_engine() -> dict[str, Any]:
    """参考声线换声（SoulX-Singer-SVC）——没有 .pth 的音色走这条路。"""
    missing: list[str] = []
    if not _SVC_SCRIPT.is_file():
        missing.append(str(_SVC_SCRIPT))
    # 下载中的 model-svc.pt 也会存在，用体积卡一下，避免半截权重被判成就绪
    if not (_SVC_WEIGHT.is_file() and _SVC_WEIGHT.stat().st_size > 100 * 1024 * 1024):
        missing.append(str(_SVC_WEIGHT))
    if not _RVC_RMVPE.is_file():
        missing.append(str(_RVC_RMVPE))
    if missing:
        detail = "参考声线换声缺少：" + "、".join(Path(p).name for p in missing)
        if not (_SVC_WEIGHT.is_file() and _SVC_WEIGHT.stat().st_size > 100 * 1024 * 1024):
            detail += "（SVC 权重 model-svc.pt 未下完）"
        return {
            "ready": False,
            "kind": "soulx-svc",
            "detail": detail,
            "hint": (
                "先设 HF_ENDPOINT=https://hf-mirror.com，再执行 "
                "hf download Soul-AILab/SoulX-Singer model-svc.pt "
                "--local-dir tools/soulx_singer/pretrained_models/SoulX-Singer"
            ),
            "missing": missing,
        }
    return {
        "ready": True,
        "kind": "soulx-svc",
        "detail": "参考声线换声（SoulX-Singer-SVC，无需 .pth）",
        "script": str(_SVC_SCRIPT),
    }


def _stems_pair(track_id: str) -> tuple[Path | None, Path | None]:
    """已有 demucs 分轨就用分轨：换声只动人声，伴奏原样混回。"""
    base = data_dir() / "stems" / track_id
    vocals = base / "vocals.wav"
    backing = base / "instrumental.wav"
    return (vocals if vocals.is_file() else None, backing if backing.is_file() else None)


def _stem_base(track_id: str) -> Path:
    safe = re.sub(r"[^0-9a-zA-Z_-]+", "-", str(track_id))[:64]
    return data_dir() / "stems" / (safe or "tmp")


def _stems_key(track: dict[str, Any]) -> str:
    """分轨统一按工程目录（songs/<sid>）存：后期页和换声都认这一个 key。"""
    parts = Path(str(track.get("audio") or "")).parts
    for name in ("songs", "workflows"):
        if name in parts:
            index = parts.index(name)
            if len(parts) > index + 1:
                return parts[index + 1]
    return ""


def _ensure_stems(track_id: str, src: Path, job_id: str | None = None) -> tuple[Path, Path]:
    """换声前保证有"人声 / 伴奏"两条：没有就现跑一遍 demucs。

    以前没有分轨时直接把整首塞进换声，出来的成品只剩一条人声、伴奏整个没了。
    宁可多花几分钟分离，也不能交付一首缺伴奏的歌；分离不成就明确失败，
    绝不静默产出纯人声。
    """
    if not track_id:
        raise RuntimeError("这首没有可用的曲目 id，分不出人声和伴奏。")
    vocals, backing = _stems_pair(track_id)
    if vocals is not None and backing is not None:
        return vocals, backing
    if importlib.util.find_spec("demucs") is None:
        raise RuntimeError("没装 demucs，分不出伴奏；换声会丢伴奏，先装 demucs 再试。")

    base = _stem_base(track_id)
    work = base / "raw"
    base.mkdir(parents=True, exist_ok=True)
    if job_id:
        _patch(job_id, stage="拆分人声与伴奏", progress=0.04)
    cmd = [
        sys.executable, "-m", "demucs", "--two-stems", "vocals",
        "-n", "htdemucs", "-o", str(work), str(src),
    ]
    try:
        proc = subprocess.run(  # noqa: S603 - 本地固定命令
            cmd, capture_output=True, text=True, encoding="utf-8",
            errors="replace", cwd=str(PROJECT_ROOT), check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"分离伴奏失败：{exc}") from exc
    if proc.returncode != 0:
        tail = " / ".join((proc.stderr or "").strip().splitlines()[-3:])[:400]
        raise RuntimeError(f"分离伴奏失败：{tail or ('退出码 %s' % proc.returncode)}")

    vocal_src = next(work.rglob("vocals.wav"), None)
    accomp_src = next(work.rglob("no_vocals.wav"), None)
    if vocal_src is None or accomp_src is None:
        raise RuntimeError("分离没产出人声/伴奏，检查 demucs 是否正常。")
    shutil.copyfile(vocal_src, base / "vocals.wav")
    shutil.copyfile(accomp_src, base / "instrumental.wav")
    shutil.rmtree(work, ignore_errors=True)
    vocals, backing = _stems_pair(track_id)
    if vocals is None or backing is None:
        raise RuntimeError("分离结果落盘失败。")
    return vocals, backing


def _resample(data: "np.ndarray", rate_from: int, rate_to: int) -> "np.ndarray":
    if rate_from == rate_to or not len(data):
        return data
    count = max(1, int(round(len(data) * rate_to / rate_from)))
    index = np.linspace(0, len(data) - 1, count)
    low = np.floor(index).astype(int)
    high = np.minimum(low + 1, len(data) - 1)
    frac = (index - low)[:, None]
    return data[low] * (1 - frac) + data[high] * frac


def _mix_wavs(vocal: Path, backing: Path, out: Path) -> None:
    """把换声后的人声和原伴奏相加：采样率取高的、声道数取多的，别把成品压成单声道。"""
    a, rate_a = sf.read(str(vocal), always_2d=True)
    b, rate_b = sf.read(str(backing), always_2d=True)
    if rate_a != rate_b:
        if rate_a < rate_b:
            a = _resample(a, rate_a, rate_b)
            rate_a = rate_b
        else:
            b = _resample(b, rate_b, rate_a)
    channels = max(a.shape[1], b.shape[1])
    # 单声道对立体声时把单声道复制到每个声道，保住伴奏的宽度。
    if a.shape[1] < channels:
        a = np.repeat(a, channels, axis=1)
    if b.shape[1] < channels:
        b = np.repeat(b, channels, axis=1)
    length = min(len(a), len(b))
    mixed = a[:length, :channels] + b[:length, :channels]
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    sf.write(str(out), mixed, rate_a, subtype="PCM_24")


def _overview() -> dict[str, Any]:
    return {
        "root": str(voice_root().resolve()),
        "models": _scan_models(),
        "engine": _engine(),
        "svc": _svc_engine(),
        "demucs": _demucs_ready(),
        "pitch_range": list(_PITCH_RANGE),
    }


@router.get("/overview")
def overview() -> dict[str, Any]:
    return _overview()


def _write_model_file(raw: bytes, suffix: str) -> Path:
    if len(raw) < 1024:
        raise HTTPException(status_code=400, detail="文件太小，不像是模型权重")
    if suffix not in {".pth", ".index"}:
        raise HTTPException(status_code=400, detail=f"只接受 .pth / .index，收到 {suffix}")


@router.post("/models")
async def import_model(
    request: Request,
    name: str = Query(default=""),
) -> dict[str, Any]:
    """导入音色：请求体是 .pth 原始字节，query 里给一个显示名。"""
    raw = await request.body()
    _write_model_file(raw, ".pth")
    label = (name or "").strip() or f"音色 {time.strftime('%m%d-%H%M')}"
    label = re.sub(r"[\\/:*?\"<>|]+", "-", label)[:60]
    folder = voice_root() / label
    if folder.exists():
        label = f"{label}-{time.strftime('%H%M%S')}"
        folder = voice_root() / label
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{_slug(label)}.pth"
    target.write_bytes(raw)
    return {"ok": True, "model": next(m for m in _scan_models() if m["name"] == label)}


@router.put("/models/{model_id}")
def update_model(model_id: str, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """改名 / 写备注。改名会把目录和 .pth 一起挪，id 随名字变。"""
    model = _model_by_id(model_id)
    if not model.get("pth"):
        raise HTTPException(
            status_code=400,
            detail="这个音色是中文 SVS 参考声线，没有 RVC .pth；请在音色库试听，换声入口稍后接入后期调校。",
        )
    body = payload or {}
    name = str(body.get("name") or "").strip()
    note = body.get("note")
    pth = Path(model["pth"])
    folder = pth.parent
    root = voice_root().resolve()
    target_dir = folder
    if name and name != model["name"]:
        safe = re.sub(r"[\\/:*?\"<>|]+", "-", name)[:60].strip()
        if not safe:
            raise HTTPException(status_code=400, detail="名字不能是空的")
        if folder.resolve() == root:
            # 直接放在根下的单文件模型：就地改名
            new_pth = folder / f"{_slug(safe)}{_PTH_EXT}"
            if new_pth.exists():
                raise HTTPException(status_code=409, detail=f"已经有同名音色：{safe}")
            pth.rename(new_pth)
            pth = new_pth
        else:
            target_dir = root / safe
            if target_dir.exists():
                raise HTTPException(status_code=409, detail=f"已经有同名音色：{safe}")
            shutil.move(str(folder), str(target_dir))
            moved = next(iter(sorted(target_dir.glob(f"*{_PTH_EXT}"))), None)
            if moved is None:
                raise HTTPException(status_code=500, detail="改名后找不到权重文件")
            new_pth = target_dir / f"{_slug(safe)}{_PTH_EXT}"
            if moved != new_pth:
                moved.rename(new_pth)
            pth = new_pth
        model = dict(model)
        model["name"] = target_dir.name if target_dir != folder else safe

    meta_path = pth.parent / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                meta = raw
        except (OSError, ValueError):
            meta = {}
    if note is not None:
        meta["note"] = str(note)[:200]
    meta.setdefault("source", "imported")
    meta["name"] = pth.parent.name if pth.parent.resolve() != root else pth.stem
    meta["updated_at"] = round(time.time(), 3)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    refreshed = _scan_models()
    hit = next((m for m in refreshed if m.get("pth") and Path(m["pth"]) == pth.resolve()), None)
    if hit is None:
        raise HTTPException(status_code=500, detail="改完之后没扫到这个音色")
    return {"ok": True, "model": hit}


@router.post("/models/{model_id}/index")
async def attach_index(model_id: str, request: Request) -> dict[str, Any]:
    """给已有音色补索引文件（RVC 的 .index，检索增强用）。"""
    model = _model_by_id(model_id)
    if not model.get("pth"):
        raise HTTPException(status_code=400, detail="参考声线没有 RVC .pth，不能补检索索引。")
    raw = await request.body()
    _write_model_file(raw, ".index")
    pth = Path(model["pth"])
    target = pth.with_suffix(".index")
    target.write_bytes(raw)
    return {"ok": True, "model": _model_by_id(model_id)}


def _quote(token: str) -> str:
    return f'"{token}"' if (" " in token or "\t" in token) else token


def _build_cmd(engine: dict[str, Any], model: dict[str, Any], src: Path, dst: Path,
               pitch: int, index_rate: float, f0: str) -> str:
    fields = {
        "input": str(src.resolve()),
        "output": str(dst.resolve()),
        "model": str(Path(model["pth"]).resolve()),
        "index": str(Path(model["index"]).resolve()) if model.get("index") else "",
        "pitch": str(pitch),
        "index_rate": f"{index_rate:g}",
        "f0": f0,
        "python": sys.executable,
    }
    if engine["kind"] == "local":
        argv = [
            sys.executable,
            engine["script"],
            "--model", fields["model"],
            "--input", fields["input"],
            "--output", fields["output"],
            "--pitch", fields["pitch"],
            "--index-rate", fields["index_rate"],
            "--f0", fields["f0"],
        ]
        if fields["index"]:
            argv += ["--index", fields["index"]]
        return " ".join(_quote(a) for a in argv)

    filled = engine["template"]
    for key, value in fields.items():
        filled = filled.replace("{" + key + "}", _quote(value))
    # 模板里没带 {python} 时也允许直接写可执行名
    return filled


_PROGRESS_RE = re.compile(r"progress\s*[=:]\s*(\d{1,3})", re.IGNORECASE)
_STAGE_RE = re.compile(r"stage\s*[=:]\s*(.+)", re.IGNORECASE)


def _patch(job_id: str, **changes: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(changes)


def _run_job(job_id: str, engine: dict[str, Any], model: dict[str, Any], track_id: str,
             src: Path, dst: Path, pitch: int, index_rate: float, f0: str) -> None:
    # 只换人声，伴奏不动：没有分轨就先分离，失败直接报错，不产纯人声成品。
    _patch(job_id, state="running", stage="准备", progress=0.01, started_at=time.time())
    try:
        vocals, backing = _ensure_stems(track_id, src, job_id)
    except Exception as exc:  # noqa: BLE001 - 任何失败都要落到任务状态上，不能静默
        _patch(job_id, state="failed", error=str(exc), progress=1.0)
        return
    cmd = _build_cmd(engine, model, vocals, dst, pitch, index_rate, f0)
    started = time.time()
    _patch(job_id, state="running", stage="启动推理", progress=0.02, cmd=cmd, started_at=started)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.Popen(  # noqa: S602 - 命令来自本地用户配置
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(PROJECT_ROOT),
        )
    except OSError as exc:
        _patch(job_id, state="failed", error=f"启动推理进程失败：{exc}", progress=1.0)
        return

    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        tail.append(line)
        del tail[:-40]
        stage = _STAGE_RE.search(line)
        if stage:
            _patch(job_id, stage=stage.group(1).strip()[:60])
        pct = _PROGRESS_RE.search(line)
        if pct:
            value = min(100, int(pct.group(1)))
            _patch(job_id, progress=round(0.05 + value / 100 * 0.9, 3))
    code = proc.wait()
    elapsed = round(time.time() - started, 1)

    if code != 0 or not dst.is_file():
        detail = " / ".join(tail[-6:])[:600] or f"退出码 {code}"
        _patch(job_id, state="failed", error=f"推理失败：{detail}", progress=1.0,
               elapsed_s=elapsed)
        return

    # 换声只处理了人声，成品必须把原伴奏混回来。
    try:
        _mix_wavs(dst, backing, dst)
    except Exception as exc:  # noqa: BLE001 - 混音失败要如实报出来
        _patch(job_id, state="failed", error=f"伴奏混回失败：{exc}", progress=1.0,
               elapsed_s=elapsed)
        return

    try:
        info = sf.info(str(dst))
        duration = round(info.frames / float(info.samplerate), 2)
        rate, channels = info.samplerate, info.channels
    except Exception:  # noqa: BLE001 - 读不出信息不影响文件可用
        duration, rate, channels = None, None, None

    _patch(
        job_id,
        state="done",
        stage="完成",
        progress=1.0,
        elapsed_s=elapsed,
        output={
            "path": str(dst.resolve()),
            "duration_s": duration,
            "sample_rate": rate,
            "channels": channels,
            "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        },
    )


def _build_svc_cmd(engine: dict[str, Any], model: dict[str, Any], src: Path,
                   backing: Path | None, dst: Path, pitch: int, steps: int) -> str:
    argv = [
        sys.executable,
        engine["script"],
        "--reference", str(Path(model["reference"]).resolve()),
        "--input", str(src.resolve()),
        "--output", str(dst.resolve()),
        "--pitch", str(pitch),
        "--steps", str(steps),
        "--device", "auto",
    ]
    if backing is not None:
        argv += ["--backing", str(backing.resolve())]
    return " ".join(_quote(a) for a in argv)


def _run_svc_job(job_id: str, engine: dict[str, Any], model: dict[str, Any], track_id: str,
                 src: Path, dst: Path, pitch: int, steps: int) -> None:
    """参考声线换声：跑 tools/soulx_svc/convert.py，进度协议和 RVC 那套一致。"""
    _patch(job_id, state="running", stage="准备", progress=0.01, started_at=time.time())
    try:
        vocals, backing = _ensure_stems(track_id, src, job_id)
    except Exception as exc:  # noqa: BLE001
        _patch(job_id, state="failed", error=str(exc), progress=1.0)
        return
    # 人声交给参考声线换，伴奏不进去：24k 单声道的人声混不回原曲，
    # 换完再按原曲采样率/声道把伴奏加回来。
    cmd = _build_svc_cmd(engine, model, vocals, None, dst, pitch, steps)
    started = time.time()
    _patch(job_id, state="running", stage="启动换声", progress=0.02, cmd=cmd, started_at=started)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.Popen(  # noqa: S602 - 命令来自本地已知脚本
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(PROJECT_ROOT),
        )
    except OSError as exc:
        _patch(job_id, state="failed", error=f"启动换声进程失败：{exc}", progress=1.0)
        return

    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        tail.append(line)
        del tail[:-40]
        stage = _STAGE_RE.search(line)
        if stage:
            _patch(job_id, stage=stage.group(1).strip()[:60])
        pct = _PROGRESS_RE.search(line)
        if pct:
            value = min(100, int(pct.group(1)))
            _patch(job_id, progress=round(0.05 + value / 100 * 0.9, 3))
    code = proc.wait()
    elapsed = round(time.time() - started, 1)

    if code != 0 or not dst.is_file():
        detail = " / ".join(tail[-6:])[:600] or f"退出码 {code}"
        _patch(job_id, state="failed", error=f"换声失败：{detail}", progress=1.0, elapsed_s=elapsed)
        return

    # 人声换完，按原曲采样率/声道把伴奏混回来。
    _patch(job_id, stage="混回伴奏", progress=0.97)
    try:
        _mix_wavs(dst, backing, dst)
    except Exception as exc:  # noqa: BLE001 - 混音失败要如实报
        _patch(job_id, state="failed", error=f"伴奏混回失败：{exc}", progress=1.0, elapsed_s=elapsed)
        return

    try:
        info = sf.info(str(dst))
        duration = round(info.frames / float(info.samplerate), 2)
        rate, channels = info.samplerate, info.channels
    except Exception:  # noqa: BLE001 - 读不出信息不影响文件可用
        duration, rate, channels = None, None, None

    _patch(
        job_id,
        state="done",
        stage="完成",
        progress=1.0,
        elapsed_s=elapsed,
        output={
            "path": str(dst.resolve()),
            "duration_s": duration,
            "sample_rate": rate,
            "channels": channels,
            "size_mb": round(dst.stat().st_size / (1024 * 1024), 2),
        },
    )


def _sweep_jobs() -> None:
    with _JOBS_LOCK:
        if len(_JOBS) <= _JOB_LIMIT:
            return
        finished = sorted(
            (j for j in _JOBS.values() if j["state"] in {"done", "failed"}),
            key=lambda j: j["created_ts"],
        )
        for job in finished[: max(0, len(_JOBS) - _JOB_LIMIT)]:
            _JOBS.pop(job["id"], None)


@router.post("/revoice")
async def start_revoice(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """把作品库里的一首歌整段过一遍目标 RVC 音色。"""
    body = payload or {}
    track_id = str(body.get("track_id") or "").strip()
    model_id = str(body.get("model_id") or "").strip()
    if not track_id or not model_id:
        raise HTTPException(status_code=400, detail="需要 track_id 和 model_id")

    engine = _engine()
    if not engine["ready"]:
        raise HTTPException(status_code=501, detail=engine["detail"])

    track = studio_api._track_by_id(track_id)  # noqa: SLF001 - 同包内复用白名单校验
    model = _model_by_id(model_id)
    reference_mode = not model.get("pth")
    svc_engine: dict[str, Any] | None = None
    if reference_mode:
        if not model.get("reference"):
            raise HTTPException(
                status_code=400,
                detail="这个音色缺少参考音频 reference.wav，参考声线换声跑不了。",
            )
        svc_engine = _svc_engine()
        if not svc_engine["ready"]:
            raise HTTPException(status_code=501, detail=svc_engine["detail"])
    src = studio_api._resolve_audio(str(track.get("audio") or ""))  # noqa: SLF001
    # 人声/伴奏按工程目录存，和后期页看的是一致的两份。
    stem_key = _stems_key(track) or track_id

    try:
        pitch = int(body.get("transpose", 0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="变调必须是整数半音") from None
    low, high = _PITCH_RANGE
    if not low <= pitch <= high:
        raise HTTPException(status_code=400, detail=f"变调超出范围：{low} ~ {high} 半音")
    try:
        index_rate = float(body.get("index_rate", 0.75))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="检索强度必须是 0~1 的小数") from None
    index_rate = max(0.0, min(1.0, index_rate))
    f0 = str(body.get("f0") or "rmvpe").strip().lower()
    if f0 not in {"rmvpe", "crepe", "harvest", "pm"}:
        raise HTTPException(status_code=400, detail=f"不认识的 F0 方法：{f0}")
    try:
        steps = int(body.get("steps", 32))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="步数必须是整数") from None
    steps = max(8, min(64, steps))

    job_id = uuid.uuid4().hex[:10]
    # 直接落到曲库扫描的 renders 目录：换声完成即出现在曲库/后期，不用再等入库。
    dst = _library_root() / _library_name(track, str(model["name"]))
    job = {
        "id": job_id,
        "track_id": track_id,
        "track_title": track.get("title"),
        "model_id": model_id,
        "model_name": model["name"],
        "pitch": pitch,
        "index_rate": index_rate,
        "f0": f0,
        "steps": steps if reference_mode else None,
        "mode": "svc" if reference_mode else "rvc",
        "state": "queued",
        "stage": "排队",
        "progress": 0.0,
        "error": None,
        "output": None,
        "created_at": _iso(time.time()),
        "created_ts": time.time(),
        "engine": (svc_engine or engine)["kind"],
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    _sweep_jobs()
    if reference_mode and svc_engine is not None:
        threading.Thread(
            target=_run_svc_job,
            args=(job_id, svc_engine, model, stem_key, src, dst, pitch, steps),
            daemon=True,
            name=f"svc-{job_id}",
        ).start()
    else:
        threading.Thread(
            target=_run_job,
            args=(job_id, engine, model, stem_key, src, dst, pitch, index_rate, f0),
            daemon=True,
            name=f"rvc-{job_id}",
        ).start()
    return {"ok": True, "job": job}


@router.get("/revoice/{job_id}")
def revoice_status(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"没有这个任务：{job_id}")
        snapshot = json.loads(json.dumps(job, ensure_ascii=False))
    if snapshot["state"] == "running" and snapshot.get("started_at"):
        snapshot["elapsed_s"] = round(time.time() - snapshot["started_at"], 1)
    return snapshot

# ---------------------------------------------------------------- 训练（声音工坊）
_DATASET_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff"}
_TRAIN_JOBS: dict[str, dict[str, Any]] = {}


def dataset_root() -> Path:
    root = data_dir() / "voice" / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _dataset_dir(dataset_id: str) -> Path:
    return dataset_root() / re.sub(r"[^0-9a-zA-Z_-]+", "-", dataset_id)[:48]


def _read_dataset(dataset_id: str) -> dict[str, Any]:
    folder = _dataset_dir(dataset_id)
    meta = folder / "dataset.json"
    if not meta.is_file():
        raise HTTPException(status_code=404, detail=f"没有这个数据集：{dataset_id}")
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=500, detail="数据集索引坏了") from None


def _write_dataset(data: dict[str, Any]) -> None:
    folder = _dataset_dir(str(data["id"]))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _datasets() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in sorted(dataset_root().iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        meta = entry / "dataset.json"
        if not meta.is_file():
            continue
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        samples = data.get("samples") or []
        total = sum(float(item.get("duration_s") or 0) for item in samples)
        rows.append({
            **data,
            "sample_count": len(samples),
            "total_s": round(total, 1),
            "total": f"{int(total // 60):02d}:{int(total % 60):02d}",
        })
    return rows


def _train_engine() -> dict[str, Any]:
    template = os.environ.get("AUDIOFLOW_RVC_TRAIN_CMD", "").strip()
    if template:
        return {"ready": True, "kind": "cmd", "detail": "自定义训练命令（AUDIOFLOW_RVC_TRAIN_CMD）",
                "template": template}
    local = PROJECT_ROOT / "tools" / "rvc" / "train.py"
    if local.is_file():
        return {"ready": True, "kind": "local", "detail": f"项目内脚本：{local}", "script": str(local)}
    return {
        "ready": False,
        "kind": "none",
        "detail": "训练尚未接入：现在可以试听和换声，训练新音色还需要接入训练命令。",
        "hint": (
            "在 .env 或环境变量里写 AUDIOFLOW_RVC_TRAIN_CMD，占位符支持 "
            "{dataset} {experiment} {output} {epochs} {batch} {sample_rate} {python}；"
            "或者把脚本放到 tools/rvc/train.py。训练过程往 stdout 打 stage=xxx / progress=42 就能显示进度。"
        ),
    }


def _probe_sample(path: Path) -> dict[str, Any]:
    info = sf.info(str(path))
    duration = round(info.frames / float(info.samplerate), 2) if info.samplerate else 0.0
    return {"duration_s": duration, "sample_rate": info.samplerate, "channels": info.channels}


@router.get("/training")
def training_overview() -> dict[str, Any]:
    with _JOBS_LOCK:
        revoice = [json.loads(json.dumps(job, ensure_ascii=False)) for job in _JOBS.values()]
    with _TRAIN_LOCK:
        train = [json.loads(json.dumps(job, ensure_ascii=False)) for job in _TRAIN_JOBS.values()]
    return {
        "datasets": _datasets(),
        "train_jobs": sorted(train, key=lambda j: j.get("created_ts") or 0, reverse=True),
        "revoice_jobs": sorted(revoice, key=lambda j: j.get("created_ts") or 0, reverse=True)[:8],
        "train_engine": _train_engine(),
        "revoice_engine": _engine(),
        "models": _scan_models(),
        "pitch_range": list(_PITCH_RANGE),
    }


@router.post("/datasets")
def create_dataset(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    body = payload or {}
    name = str(body.get("name") or "").strip()[:40] or f"数据集 {time.strftime('%m%d-%H%M')}"
    data = {
        "id": f"ds-{uuid.uuid4().hex[:8]}",
        "name": name,
        "note": str(body.get("note") or "")[:200],
        "created_at": _iso(time.time()),
        "samples": [],
    }
    _write_dataset(data)
    (_dataset_dir(data["id"]) / "samples").mkdir(parents=True, exist_ok=True)
    return {"dataset": {**data, "sample_count": 0, "total_s": 0.0, "total": "00:00"}}


@router.post("/datasets/{dataset_id}/samples")
def add_samples(dataset_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _read_dataset(dataset_id)
    body = payload or {}
    paths = body.get("paths") or []
    if not isinstance(paths, list):
        raise HTTPException(status_code=400, detail="paths 必须是本地音频路径数组")
    folder = _dataset_dir(dataset_id) / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    added: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for raw in paths[:40]:
        src = Path(str(raw)).expanduser()
        if not src.is_file():
            skipped.append({"path": str(raw), "why": "文件不存在"})
            continue
        if src.suffix.lower() not in _DATASET_EXTS:
            skipped.append({"path": str(raw), "why": f"不支持的格式 {src.suffix}"})
            continue
        try:
            probe = _probe_sample(src)
        except Exception:  # noqa: BLE001 - 读不出来就当它不是音频
            skipped.append({"path": str(raw), "why": "不是可解析的音频"})
            continue
        sample_id = f"sp-{uuid.uuid4().hex[:8]}"
        dst = folder / f"{sample_id}{src.suffix.lower()}"
        try:
            shutil.copyfile(src, dst)
        except OSError as exc:
            skipped.append({"path": str(raw), "why": f"复制失败：{exc}"})
            continue
        sample = {
            "id": sample_id,
            "name": src.name,
            "path": str(dst.resolve()),
            "source": str(src.resolve()),
            "added_at": _iso(time.time()),
            **probe,
        }
        data.setdefault("samples", []).append(sample)
        added.append(sample)
    _write_dataset(data)
    total = sum(float(item.get("duration_s") or 0) for item in data.get("samples") or [])
    return {
        "dataset": {**data, "sample_count": len(data.get("samples") or []),
                    "total_s": round(total, 1),
                    "total": f"{int(total // 60):02d}:{int(total % 60):02d}"},
        "added": added,
        "skipped": skipped,
    }


@router.delete("/datasets/{dataset_id}/samples/{sample_id}")
def drop_sample(dataset_id: str, sample_id: str) -> dict[str, Any]:
    data = _read_dataset(dataset_id)
    keep, gone = [], None
    for item in data.get("samples") or []:
        if item.get("id") == sample_id:
            gone = item
            continue
        keep.append(item)
    if gone is None:
        raise HTTPException(status_code=404, detail="数据集里没有这段样本")
    try:
        Path(str(gone.get("path") or "")).unlink()
    except OSError:
        pass
    data["samples"] = keep
    _write_dataset(data)
    return {"ok": True}


@router.delete("/datasets/{dataset_id}")
def drop_dataset(dataset_id: str) -> dict[str, Any]:
    folder = _dataset_dir(dataset_id)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="没有这个数据集")
    shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True}


def _train_cmd(engine: dict[str, Any], dataset: dict[str, Any], output: Path,
               epochs: int, batch: int) -> str:
    fields = {
        "dataset": str(_dataset_dir(str(dataset["id"])).resolve()),
        "experiment": _slug(str(dataset["name"]))[:24],
        "output": str(output.resolve()),
        "epochs": str(epochs),
        "batch": str(batch),
        "sample_rate": "40000",
        "python": sys.executable,
    }
    if engine["kind"] == "local":
        argv = [sys.executable, engine["script"],
                "--dataset", fields["dataset"], "--name", fields["experiment"],
                "--output", fields["output"], "--epochs", fields["epochs"],
                "--batch", fields["batch"], "--sample-rate", fields["sample_rate"]]
        return " ".join(_quote(a) for a in argv)
    filled = engine["template"]
    for key, value in fields.items():
        filled = filled.replace("{" + key + "}", _quote(value))
    return filled


def _run_train(job_id: str, engine: dict[str, Any], dataset: dict[str, Any],
               name: str, output: Path, epochs: int, batch: int) -> None:
    cmd = _train_cmd(engine, dataset, output, epochs, batch)
    started = time.time()
    with _TRAIN_LOCK:
        job = _TRAIN_JOBS.get(job_id)
        if job:
            job.update(state="running", stage="准备数据集", progress=0.03, cmd=cmd, started_at=started)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.Popen(  # noqa: S602 - 命令来自本地用户配置
            cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env, cwd=str(PROJECT_ROOT),
        )
    except OSError as exc:
        _train_patch(job_id, state="failed", error=f"启动训练进程失败：{exc}", progress=1.0)
        return

    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        tail.append(line)
        del tail[:-40]
        stage = _STAGE_RE.search(line)
        if stage:
            _train_patch(job_id, stage=stage.group(1).strip()[:60])
        pct = _PROGRESS_RE.search(line)
        if pct:
            _train_patch(job_id, progress=round(min(100, int(pct.group(1))) / 100 * 0.95, 3))
    code = proc.wait()
    elapsed = round(time.time() - started, 1)

    if code != 0 or not output.is_file():
        detail = " / ".join(tail[-6:])[:600] or f"退出码 {code}"
        _train_patch(job_id, state="failed", error=f"训练失败：{detail}", progress=1.0, elapsed_s=elapsed)
        return

    meta = {
        "name": name,
        "source": "trained",
        "dataset": dataset.get("name"),
        "dataset_id": dataset["id"],
        "epochs": epochs,
        "batch": batch,
        "samples": len(dataset.get("samples") or []),
        "trained_at": _iso(time.time()),
    }
    (output.parent / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    _train_patch(job_id, state="done", stage="完成", progress=1.0, elapsed_s=elapsed,
                 output=str(output.resolve()))


def _train_patch(job_id: str, **changes: Any) -> None:
    with _TRAIN_LOCK:
        job = _TRAIN_JOBS.get(job_id)
        if job is not None:
            job.update(changes)


@router.post("/datasets/{dataset_id}/train")
def start_train(dataset_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    dataset = _read_dataset(dataset_id)
    samples = dataset.get("samples") or []
    if not samples:
        raise HTTPException(status_code=400, detail="数据集里还没有样本，至少放一段 30 秒以上的人声")
    engine = _train_engine()
    if not engine["ready"]:
        raise HTTPException(status_code=501, detail=engine["detail"] + "｜" + engine.get("hint", ""))

    body = payload or {}
    name = re.sub(r"[\\/:*?\"<>|]+", "-", str(body.get("name") or dataset["name"]).strip())[:40]
    name = name or f"音色 {time.strftime('%m%d-%H%M')}"
    try:
        epochs = int(body.get("epochs") or 200)
        batch = int(body.get("batch") or 4)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="轮数和批量必须是整数") from None
    epochs = max(10, min(1000, epochs))
    batch = max(1, min(32, batch))

    folder = voice_root() / name
    if folder.exists():
        name = f"{name}-{time.strftime('%H%M%S')}"
        folder = voice_root() / name
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{_slug(name)}.pth"

    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "dataset_id": dataset_id,
        "dataset": dataset.get("name"),
        "name": name,
        "epochs": epochs,
        "batch": batch,
        "samples": len(samples),
        "state": "queued",
        "stage": "排队",
        "progress": 0.0,
        "error": None,
        "output": None,
        "created_at": _iso(time.time()),
        "created_ts": time.time(),
    }
    with _TRAIN_LOCK:
        _TRAIN_JOBS[job_id] = job
        if len(_TRAIN_JOBS) > _JOB_LIMIT:
            for key in sorted(_TRAIN_JOBS, key=lambda k: _TRAIN_JOBS[k].get("created_ts") or 0)[:6]:
                if _TRAIN_JOBS[key]["state"] in {"done", "failed"}:
                    _TRAIN_JOBS.pop(key, None)
    threading.Thread(target=_run_train, args=(job_id, engine, dataset, name, output, epochs, batch),
                     daemon=True, name=f"rvc-train-{job_id}").start()
    return {"ok": True, "job": job}


@router.get("/train/{job_id}")
def train_status(job_id: str) -> dict[str, Any]:
    with _TRAIN_LOCK:
        job = _TRAIN_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"没有这个训练任务：{job_id}")
        snapshot = json.loads(json.dumps(job, ensure_ascii=False))
    if snapshot["state"] == "running" and snapshot.get("started_at"):
        snapshot["elapsed_s"] = round(time.time() - snapshot["started_at"], 1)
    return snapshot


@router.delete("/models/{model_id}")
def drop_model(model_id: str) -> dict[str, Any]:
    model = _model_by_id(model_id)
    if model.get("builtin"):
        raise HTTPException(status_code=400, detail="内置音色不能删除；在后期调校里换声即可。")
    if not model.get("pth"):
        raise HTTPException(status_code=400, detail="参考声线不在这里删除。")
    folder = Path(model["pth"]).parent
    if folder.resolve() == voice_root().resolve():
        Path(model["pth"]).unlink(missing_ok=True)
        if model.get("index"):
            Path(model["index"]).unlink(missing_ok=True)
    else:
        shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True}
