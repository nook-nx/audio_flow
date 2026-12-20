"""专辑制作：把作品库里的多首真实成品排成一张专辑，并能导出一条真实音频。

和别处一样——只碰磁盘上真存在的音频；导出走 ffmpeg，导不出来就说清楚缺什么，
不生成占位文件。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from audio_agent.paths import data_dir
from interface import studio as studio_api

router = APIRouter(prefix="/api/albums", tags=["albums"])

_DEFAULT_LUFS = -14.0


def _path() -> Path:
    return data_dir() / "state" / "albums.json"


def _read() -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in raw if isinstance(item, dict) and item.get("id")] if isinstance(raw, list) else []


def _write(rows: list[dict[str, Any]]) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if base.is_dir():
        for hit in base.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe"):
            return str(hit)
    return None


def _tracks() -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in studio_api.list_tracks()}


def _decorate(album: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> dict[str, Any]:
    picked: list[dict[str, Any]] = []
    missing: list[str] = []
    total = 0.0
    for track_id in album.get("track_ids") or []:
        track = catalog.get(str(track_id))
        if not track:
            missing.append(str(track_id))
            continue
        duration = track.get("duration_s") or 0
        total += float(duration)
        picked.append({
            "id": track["id"],
            "title": track.get("title"),
            "duration_s": track.get("duration_s"),
            "duration": track.get("duration"),
            "audio": track.get("audio"),
            "bpm": track.get("bpm"),
            "kind": track.get("kind"),
        })
    gaps = float(album.get("gap_s") or 0)
    total += max(0, len(picked) - 1) * gaps
    row = dict(album)
    row["tracks"] = picked
    row["missing"] = missing
    row["track_count"] = len(picked)
    row["total_s"] = round(total, 2)
    row["total"] = f"{int(total // 60):02d}:{int(total % 60):02d}"
    row["exported"] = str(album.get("exported") or "")
    return row


def _snapshot(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    catalog = _tracks()
    albums = [_decorate(item, catalog) for item in (rows if rows is not None else _read())]
    albums.sort(key=lambda item: item.get("updated_at") or 0, reverse=True)
    return {"albums": albums, "ffmpeg": bool(_ffmpeg()), "target_lufs": _DEFAULT_LUFS}


@router.get("")
def albums() -> dict[str, Any]:
    return _snapshot()


def _normalize(payload: dict[str, Any]) -> dict[str, Any]:
    title = str(payload.get("title") or "").strip()[:60] or "未命名专辑"
    track_ids = [str(item) for item in (payload.get("track_ids") or []) if str(item).strip()]
    if len(set(track_ids)) != len(track_ids):
        raise HTTPException(status_code=400, detail="同一首歌在一张专辑里只能出现一次")
    try:
        gap = float(payload.get("gap_s") if payload.get("gap_s") is not None else 2)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="曲间留白必须是数字（秒）") from None
    gap = max(0.0, min(10.0, gap))
    try:
        lufs = float(payload.get("target_lufs") if payload.get("target_lufs") is not None else _DEFAULT_LUFS)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="目标响度必须是数字（LUFS）") from None
    lufs = max(-24.0, min(-8.0, lufs))
    return {
        "title": title,
        "artist": str(payload.get("artist") or "").strip()[:40],
        "track_ids": track_ids,
        "gap_s": round(gap, 2),
        "target_lufs": round(lufs, 1),
        "notes": str(payload.get("notes") or "").strip()[:500],
    }


@router.post("")
def create_album(payload: dict[str, Any]) -> dict[str, Any]:
    data = _normalize(payload)
    if not data["track_ids"]:
        raise HTTPException(status_code=400, detail="先至少挑一首歌")
    now = round(time.time(), 3)
    row = {"id": f"album-{uuid.uuid4().hex[:10]}", **data, "created_at": now, "updated_at": now}
    rows = _read()
    rows.append(row)
    _write(rows)
    return {"album": _decorate(row, _tracks())}


@router.put("/{album_id}")
def update_album(album_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    rows = _read()
    for index, row in enumerate(rows):
        if row["id"] != album_id:
            continue
        data = _normalize({**row, **payload})
        merged = {**row, **data, "updated_at": round(time.time(), 3)}
        rows[index] = merged
        _write(rows)
        return {"album": _decorate(merged, _tracks())}
    raise HTTPException(status_code=404, detail=f"没有这张专辑：{album_id}")


@router.delete("/{album_id}")
def delete_album(album_id: str) -> dict[str, Any]:
    rows = _read()
    rest = [row for row in rows if row["id"] != album_id]
    if len(rest) == len(rows):
        raise HTTPException(status_code=404, detail=f"没有这张专辑：{album_id}")
    _write(rest)
    return {"deleted": True}


def _safe_name(text: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "-", text).strip()
    return cleaned[:60] or "album"


@router.post("/{album_id}/export")
def export_album(album_id: str) -> dict[str, Any]:
    album = next((item for item in _read() if item["id"] == album_id), None)
    if not album:
        raise HTTPException(status_code=404, detail=f"没有这张专辑：{album_id}")

    binary = _ffmpeg()
    if not binary:
        raise HTTPException(
            status_code=501,
            detail="本机没有 ffmpeg，导出不了；装完 ffmpeg 再点一次就行。",
        )

    catalog = _tracks()
    sources: list[Path] = []
    for track_id in album.get("track_ids") or []:
        track = catalog.get(str(track_id))
        if not track:
            raise HTTPException(status_code=400, detail=f"专辑里有首歌已经不在作品库：{track_id}")
        sources.append(studio_api._resolve_audio(str(track.get("audio") or "")))  # noqa: SLF001
    if not sources:
        raise HTTPException(status_code=400, detail="专辑里还没有歌")

    gap = float(album.get("gap_s") or 0)
    lufs = float(album.get("target_lufs") or _DEFAULT_LUFS)
    out_dir = data_dir() / "exports" / "albums"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"{_safe_name(str(album.get('title') or '专辑'))}-{stamp}.wav"

    chains: list[str] = []
    for index, _src in enumerate(sources):
        pad = f",apad=pad_dur={gap}" if (gap > 0 and index < len(sources) - 1) else ""
        chains.append(f"[{index}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo{pad}[a{index}]")
    joined = "".join(f"[a{index}]" for index in range(len(sources)))
    filter_complex = (
        ";".join(chains)
        + f";{joined}concat=n={len(sources)}:v=0:a=1[cat]"
        + f";[cat]loudnorm=I={lufs}:TP=-1.5:LRA=11[out]"
    )

    argv = [binary, "-hide_banner", "-loglevel", "error", "-y"]
    for src in sources:
        argv += ["-i", str(src)]
    argv += ["-filter_complex", filter_complex, "-map", "[out]", "-ar", "48000", str(out)]

    try:
        proc = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=900)  # noqa: S603 - 本地 ffmpeg + 白名单路径
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(status_code=500, detail=f"ffmpeg 没跑完：{exc}") from exc
    if proc.returncode != 0 or not out.is_file():
        detail = (proc.stderr or "").strip().splitlines()[-3:]
        raise HTTPException(status_code=500, detail="导出失败：" + (" / ".join(detail) or "ffmpeg 没给原因"))

    rows = _read()
    for index, row in enumerate(rows):
        if row["id"] == album_id:
            rows[index] = {**row, "exported": str(out), "exported_at": round(time.time(), 3),
                           "updated_at": round(time.time(), 3)}
            _write(rows)
            break

    size_mb = round(out.stat().st_size / (1024 * 1024), 1)
    return {
        "ok": True,
        "path": str(out),
        "name": out.name,
        "size_mb": size_mb,
        "download": f"/api/audio?path={out}",
        "album": _decorate(rows[index], catalog),
    }
