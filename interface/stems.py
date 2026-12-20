"""后期调校的分轨：用 demucs 把人声和伴奏拆开，结果落成两个 WAV。

不是假占位：这里真调本机 demucs（CPU），跑完把 vocals / instrumental 写成
`data/stems/<track_id>/vocals.wav`、`instrumental.wav`，前端直接按 URL 试听。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from audio_agent.paths import data_dir
from interface.studio import _PROJECT_ROOT, _duration, _fmt_duration, _iso, _track_by_id

router = APIRouter(prefix="/api/studio", tags=["stems"])

_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


def _stems_root() -> Path:
    path = data_dir() / "stems"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _track_dir(track_id: str) -> Path:
    return _stems_root() / track_id


def _engine() -> dict[str, Any]:
    """demucs 在不在；不在就把安装命令一并告诉前端。"""
    try:
        probe = subprocess.run(  # noqa: S603 - 固定解释器，参数写死
            [sys.executable, "-c", "import demucs, torch;print(demucs.__version__)"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001
        return {"ready": False, "detail": str(exc)}
    if probe.returncode != 0:
        return {"ready": False, "detail": probe.stderr.strip()[-400:] or "demucs 未安装"}
    return {"ready": True, "detail": f"demucs {probe.stdout.strip()}"}


def _stem_payload(track_id: str) -> dict[str, Any]:
    folder = _track_dir(track_id)
    vocals = folder / "vocals.wav"
    other = folder / "instrumental.wav"
    ready = vocals.is_file() and other.is_file()
    payload: dict[str, Any] = {"ready": ready, "dir": str(folder)}
    if ready:
        payload["vocals"] = {
            "path": str(vocals),
            "url": f"/api/audio?path={vocals.as_posix()}",
            "duration": _fmt_duration(_duration(vocals)),
            "duration_s": _duration(vocals),
            "size_mb": round(vocals.stat().st_size / (1024 * 1024), 2),
        }
        payload["instrumental"] = {
            "path": str(other),
            "url": f"/api/audio?path={other.as_posix()}",
            "duration": _fmt_duration(_duration(other)),
            "duration_s": _duration(other),
            "size_mb": round(other.stat().st_size / (1024 * 1024), 2),
        }
        payload["created_at"] = _iso(other.stat().st_mtime)
    return payload


def _run_job(job_id: str, key: str, audio: str, model: str) -> None:
    track_id = str(key)
    source = Path(str(audio))
    job = _JOBS[job_id]
    work = Path(tempfile.mkdtemp(prefix="af-stems-"))
    try:
        job["state"] = "running"
        job["stage"] = "下载/加载权重"
        job["started_at"] = _iso(time.time())
        cmd = [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals", "-n", model, "-d", "cpu",
            "--out", str(work), str(source),
        ]
        job["command"] = " ".join(cmd)
        proc = subprocess.run(  # noqa: S603 - 参数固定
            cmd, capture_output=True, text=True, cwd=str(_PROJECT_ROOT), timeout=3600,
        )
        job["stage"] = "写出分轨"
        if proc.returncode != 0:
            job["state"] = "error"
            job["error"] = (proc.stderr or proc.stdout).strip()[-600:]
            return
        produced = sorted(work.glob(f"*/{source.stem}/*.wav")) or sorted(work.glob("*/*/*.wav"))
        vocals = next((item for item in produced if item.stem == "vocals"), None)
        other = next((item for item in produced if item.stem != "vocals"), None)
        if not vocals or not other:
            job["state"] = "error"
            job["error"] = "demucs 跑完了但没找到 vocals / no_vocals"
            return
        folder = _track_dir(track_id)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(vocals, folder / "vocals.wav")
        shutil.copyfile(other, folder / "instrumental.wav")
        job["state"] = "done"
        job["finished_at"] = _iso(time.time())
        job["result"] = _stem_payload(track_id)
    except Exception as exc:  # noqa: BLE001 - 后台线程里任何异常都要落回任务状态
        job["state"] = "error"
        job["error"] = str(exc)[-600:]
    finally:
        shutil.rmtree(work, ignore_errors=True)


@router.get("/stems/engine")
def stems_engine() -> dict[str, Any]:
    return _engine()


def separate_source(key: str, audio: str, model: str = "htdemucs") -> dict[str, Any]:
    """给任意一份音频起分轨任务，产物落 data/stems/<key>/。

    聊天里人明确说"分个轨"就走这里：key 用工程 id，于是前端能按
    `/api/studio/stems/<key>` 直接拿到两条 stem。
    """
    source = Path(str(audio))
    if not source.is_file():
        raise HTTPException(status_code=404, detail=f"要分轨的音频不存在：{source}")
    engine = _engine()
    if not engine["ready"]:
        raise HTTPException(status_code=501, detail=f"没装 demucs：{engine['detail']}")
    with _LOCK:
        for existing in _JOBS.values():
            if existing.get("key") == key and existing.get("state") in {"queued", "running"}:
                return {"job_id": existing["job_id"], "state": existing["state"], "reused": True}
        job_id = uuid.uuid4().hex[:12]
        _JOBS[job_id] = {
            "job_id": job_id, "key": key, "track_id": key, "state": "queued",
            "model": str(model)[:40], "audio": str(source),
        }
    threading.Thread(
        target=_run_job, args=(job_id, key, str(source), str(model)[:40]), daemon=True,
    ).start()
    return {"job_id": job_id, "state": "queued", "reused": False}


@router.get("/stems/{key}")
def stems_by_key(key: str) -> dict[str, Any]:
    """按 key 取分轨结果（工程 id 或曲目 id 都行），不校验它是不是一张曲目卡。"""
    safe = "".join(ch for ch in str(key) if ch.isalnum() or ch in "-_")
    return _stem_payload(safe)


@router.post("/stems/{key}/separate")
def separate_by_key(key: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """对指定音频起分轨。只有明确要求才调——不要挂在出歌流程里。"""
    safe = "".join(ch for ch in str(key) if ch.isalnum() or ch in "-_")
    body = payload or {}
    audio = str(body.get("audio") or "").strip()
    if not audio:
        raise HTTPException(status_code=400, detail="要分轨得给 audio 路径")
    return separate_source(safe, audio, str(body.get("model") or "htdemucs"))


def _song_key(track: dict[str, Any]) -> str:
    """作品 audio 落在 data/songs/<工程 id>/… 时，分轨统一按工程 id 存，前后期都认。"""
    parts = Path(str(track.get("audio") or "")).parts
    for name in ("songs", "workflows"):
        if name in parts:
            index = parts.index(name)
            if len(parts) > index + 1:
                return parts[index + 1]
    return ""


@router.get("/tracks/{track_id}/stems")
def track_stems(track_id: str) -> dict[str, Any]:
    track = _track_by_id(track_id)
    payload = _stem_payload(track_id)
    if not payload.get("ready"):
        key = _song_key(track)
        if key and key != track_id:
            fallback = _stem_payload(key)
            if fallback.get("ready"):
                return fallback
    return payload


@router.post("/tracks/{track_id}/separate")
def separate_track(track_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    track = _track_by_id(track_id)
    engine = _engine()
    if not engine["ready"]:
        raise HTTPException(status_code=501, detail=f"没装 demucs：{engine['detail']}")
    body = payload or {}
    model = str(body.get("model") or "htdemucs")[:40]
    key = _song_key(track) or track_id
    with _LOCK:
        for existing in _JOBS.values():
            if existing.get("track_id") == track_id and existing.get("state") == "running":
                return {"job_id": existing["job_id"], "state": "running", "reused": True}
        job_id = uuid.uuid4().hex[:12]
        _JOBS[job_id] = {
            "job_id": job_id, "track_id": track_id, "key": key,
            "state": "queued", "model": model,
        }
    threading.Thread(
        target=_run_job, args=(job_id, key, str(track["audio"]), model), daemon=True,
    ).start()
    return {"job_id": job_id, "state": "queued", "reused": False}


@router.get("/stems/jobs/{job_id}")
def stem_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="没有这个分轨任务")
    return job


@router.delete("/tracks/{track_id}/stems")
def drop_stems(track_id: str) -> dict[str, Any]:
    track = _track_by_id(track_id)
    key = _song_key(track) or track_id
    shutil.rmtree(_track_dir(key), ignore_errors=True)
    return {"ok": True, "removed": key}
