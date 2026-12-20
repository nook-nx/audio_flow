"""AudioFlow Studio 数据层。

这里不生成音乐，只把磁盘上真实存在的项目、交付音频、版本索引和引擎状态
整理成前端可直接消费的结构。没有的东西返回空数组/空字段，不拿占位作品
或假 GPU 数字撑界面。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse

from audio_agent.artifact_versions import VersionStore, VersionStoreError
from audio_agent.config import deepseek_config, env_file
from audio_agent.paths import data_dir
from audio_agent.presets import list_presets
from audio_agent import presets as presets_api
from audio_agent.project_state import SongProjectState
from interface import lyrics_timing

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
_COVER_NAMES = ("cover.jpg", "cover.jpeg", "cover.png", "cover.webp", "封面.jpg", "封面.png")
_ACCENTS = ("volt", "magenta", "cyan", "amber", "violet", "lime")

router = APIRouter(prefix="/api/studio", tags=["studio"])


def _audio_roots() -> list[Path]:
    roots = [
        data_dir(),
        _PROJECT_ROOT / "data",
    ]
    seen: list[Path] = []
    for root in roots:
        resolved = root.resolve()
        if resolved not in seen:
            seen.append(resolved)
    return seen


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_audio(raw: str) -> Path:
    path = Path(str(raw or "")).expanduser().resolve()
    if path.suffix.lower() not in _AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的音频格式：{path.suffix}")
    if not any(_under(path, root) for root in _audio_roots()):
        raise HTTPException(status_code=400, detail="音频路径不在工作室允许目录内")
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"音频文件不存在：{path}")
    return path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


_ID_FRAGMENT = re.compile(r"^[0-9a-f]{6,24}$")


def _workflow_title(song_dir: Path) -> str:
    """工程目录里的真实歌名：song.json → brief.json；id 片段不算标题。"""
    if not song_dir.is_dir():
        return ""
    song = _read_json(song_dir / "song.json")
    brief = _read_json(song_dir / "brief.json")
    for value in (song.get("title"), brief.get("title")):
        title = str(value or "").strip()
        if not title or _ID_FRAGMENT.match(title):
            continue
        if title == song_dir.name or title.startswith(song_dir.name[:8]):
            continue
        return title
    return ""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def _duration(path: Path) -> float | None:
    try:
        info = sf.info(str(path))
        return round(info.frames / float(info.samplerate), 2)
    except Exception:  # noqa: BLE001 - 时长是展示信息，读不到不阻断
        return None


def _fmt_duration(seconds: float | None) -> str:
    if not seconds or seconds <= 0:
        return "—"
    whole = int(round(seconds))
    return f"{whole // 60:02d}:{whole % 60:02d}"


def _style_info(style: str) -> dict[str, str]:
    text = str(style or "").strip()
    lower = text.lower()
    genre = "ACE 编曲"
    for needle, label in (
        ("synthwave", "合成波"),
        ("dream pop", "梦幻流行"),
        ("indie pop", "独立流行"),
        ("city pop", "城市流行"),
        ("lo-fi", "低保真"),
        ("lofi", "低保真"),
        ("orchestral", "影视配乐"),
        ("ambient", "氛围"),
        ("rock", "摇滚"),
        ("folk", "民谣"),
        ("electronic", "电子"),
    ):
        if needle in lower:
            genre = label
            break
    vocal = ""
    if "female vocal" in lower or "女声" in text:
        vocal = "女声"
    elif "male vocal" in lower or "男声" in text:
        vocal = "男声"
    elif "instrumental" in lower or "器乐" in text:
        vocal = "器乐"
    bpm_match = re.search(r"\b(\d{2,3})\s*bpm\b", lower)
    bpm = bpm_match.group(1) if bpm_match else ""
    key_match = re.search(r"\b([A-G](?:#|b)?\s*(?:major|minor|maj|min))\b", text, re.I)
    key = key_match.group(1) if key_match else ""
    return {
        "genre": f"{genre} · {vocal}" if vocal else genre,
        "bpm": bpm,
        "key": key,
        "vocal": vocal,
        "style": text,
    }


def _display_title(stem: str) -> str:
    raw = str(stem or "").strip()
    if not raw:
        return "未命名片段"
    lower = raw.lower()
    if lower.startswith("best_"):
        sec = re.search(r"best_(\d+)s", lower)
        asr = re.search(r"asr(\d+)", lower)
        bits = [f"最佳 {sec.group(1)} 秒" if sec else "最佳片段"]
        if asr:
            bits.append(f"咬字 {int(asr.group(1)) / 100:.2f}")
        return " · ".join(bits)
    if lower.startswith("loop_"):
        sec = re.search(r"loop_(\d+)s", lower)
        return f"循环 {sec.group(1)} 秒" if sec else "循环片段"
    if "rainy" in lower:
        sec = re.search(r"(\d+)s", lower)
        return f"雨夜旋律 · {sec.group(1)} 秒" if sec else "雨夜旋律 · 预览"
    text = re.sub(r"[_-]+", " ", raw).strip()
    return text[:1].upper() + text[1:] if text else raw


def _lyrics_from_dir(directory: Path, result: dict[str, Any]) -> str:
    for name in ("歌词-完整版.md", "歌词.md"):
        text = _read_text(directory / name)
        if text:
            return text
    raw = result.get("lyrics")
    if isinstance(raw, str) and "\n" in raw:
        return raw.strip()
    return ""


def _render_current(directory: Path) -> bool:
    """词改过之后 render 会变 stale：旧音频不能再拿新词去转时间轴。"""
    nodes = _read_json(directory / "nodes.json")
    render = ((nodes.get("nodes") or {}).get("render") or {})
    status = str(render.get("status") or "")
    return not status or status in {"approved", "cached"}


def _stems_for(directory: Path) -> list[dict[str, str]]:
    stems: list[dict[str, str]] = []
    for folder in (directory / "stems", directory / "master" / "stems"):
        if not folder.is_dir():
            continue
        for name, label in (("vocal.wav", "人声"), ("accompaniment.wav", "伴奏")):
            path = folder / name
            if path.is_file():
                stems.append({"name": label, "path": str(path.resolve())})
    return stems


def _track(
    *,
    track_id: str,
    title: str,
    audio: Path,
    kind: str,
    source: str,
    meta: dict[str, Any],
    style: str = "",
    lyrics: str = "",
    created_at: float | None = None,
    stems: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    info = _style_info(style)
    duration = meta.get("duration_s") or _duration(audio)
    return {
        "id": track_id,
        "title": title,
        "kind": kind,
        "source": source,
        "audio": str(audio.resolve()),
        "download": str(audio.resolve()),
        "duration_s": duration,
        "duration": _fmt_duration(duration if isinstance(duration, (int, float)) else None),
        "bpm": str(meta.get("bpm") or info["bpm"] or ""),
        "key": str(meta.get("key") or info["key"] or ""),
        "genre": str(meta.get("genre") or info["genre"]),
        "vocal": info["vocal"],
        "style": style,
        "lyrics": lyrics,
        "seed": meta.get("seed"),
        "model": meta.get("dit") or meta.get("model") or "",
        "lm": meta.get("lm") or "",
        "sample_rate": meta.get("sample_rate") or 48000,
        "stems": stems or [],
        "versions": [],
        "created_at": _iso(created_at or audio.stat().st_mtime),
        "accent": _ACCENTS[int(_sha(track_id), 16) % len(_ACCENTS)],
    }


def _scan_render_tracks() -> list[dict[str, Any]]:
    root = data_dir() / "renders"
    if not root.is_dir():
        return []
    tracks: list[dict[str, Any]] = []
    for path in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file() or path.suffix.lower() not in _AUDIO_EXTS:
            continue
        title = _display_title(path.stem)
        track = _track(
            track_id="render-" + _sha(str(path.resolve())),
            title=title,
            audio=path,
            kind="clip",
            source="render",
            meta={},
            style="ACE 片段",
            created_at=path.stat().st_mtime,
        )
        tracks.append(track)
    return tracks


def _cover_for(folder: Path | None) -> str:
    """单曲封面：先认 cover.* / 封面.*，再认目录里唯一那张图。

    元数据编辑页后面会写封面文件，这里只是把「磁盘上真有图」这件事
    如实带出去，没有图就留空，由前端画占位封面。
    """
    if folder is None or not folder.is_dir():
        return ""
    for name in _COVER_NAMES:
        hit = folder / name
        if hit.is_file():
            return str(hit.resolve())
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        hits = sorted((p for p in folder.glob(pattern) if p.is_file()), key=lambda p: p.name)
        if hits:
            return str(hits[0].resolve())
    return ""


def _scan_workflow_songs() -> list[dict[str, Any]]:
    """作品库里最重的一路：data/songs/<song>/render/*.wav（引擎出过整曲的歌）。

    以每首歌目录为一首，取最新一版 render（有母带就放母带），标题/风格/歌词从
    brief.json 读；逐字时间轴缺了就后台补。
    """
    root = data_dir() / "songs"
    if not root.is_dir():
        return []
    tracks: list[dict[str, Any]] = []
    for song_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        render_dir = song_dir / "render"
        if not render_dir.is_dir():
            continue
        files = [
            p for p in render_dir.glob("*.wav")
            if p.is_file()
        ]
        if not files:
            continue
        brief = _read_json(song_dir / "brief.json") or {}
        latest = max(files, key=lambda p: p.stat().st_mtime)
        # 人听见的到底是哪一条：出过母带就放母带，只有渲染时才退回最新 render。
        # 以前这里固定给 render，于是卡片放的是渲染稿，时间轴却是按母带建的，
        # 逐字高亮和声音差着几秒——看着就像“滚动歌词对不上”。
        mixes = sorted(
            (p for p in (song_dir / "master").rglob("mix.wav") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        audio = mixes[-1] if mixes else latest
        title = str(brief.get("title") or "").strip() or _display_title(song_dir.name)
        lyrics = brief.get("lyrics") if isinstance(brief.get("lyrics"), str) else ""
        track = _track(
            track_id="song-" + _sha(str(song_dir.resolve())),
            title=title,
            audio=audio,
            kind="song",
            source="workflow",
            meta=brief,
            style=str(brief.get("style") or ""),
            lyrics=(lyrics or "").strip(),
            created_at=audio.stat().st_mtime,
            stems=_stems_for(song_dir / "master"),
        )
        track["download"] = str(audio.resolve())
        track["project_id"] = song_dir.name
        track["cover"] = _cover_for(song_dir)
        # 逐字时间轴是派生数据：缺了就在后台按**这条音频**补一份。
        # 工作流这一支以前完全没挂 timing，卡片就永远只有静态词，没有跟随。
        timing = lyrics_timing.status(song_dir)
        if timing["state"] == "missing" and (lyrics or "").strip() and _render_current(song_dir):
            timing = {
                "state": lyrics_timing.ensure_async(song_dir, audio, lyrics.strip()),
                "available": False,
                "stats": None,
            }
        track["timing"] = timing
        tracks.append(track)
    return tracks


def _normalise_lyrics(text: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"\[[^\]]+\]", "", str(text or "")))


def _pointer_path() -> Path:
    return data_dir() / "state" / "current_project.json"


def _read_pointer() -> str:
    path = _pointer_path()
    if not path.exists():
        return ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(raw.get("project_id") or "") if isinstance(raw, dict) else ""


def _write_pointer(project_id: str) -> None:
    path = _pointer_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"project_id": project_id}), encoding="utf-8")
    os.replace(tmp, path)


def _load_current_project() -> SongProjectState | None:
    root = data_dir() / "songs"
    if not root.is_dir():
        return None
    # 先认「用户当前打开的是哪个工程」；指针指向的目录没了再退回最新的。
    pointed = _read_pointer()
    if pointed:
        target = root / pointed / "project" / "state.json"
        if target.exists():
            try:
                return SongProjectState.load(target.parent.parent)
            except Exception:  # noqa: BLE001
                pass
    candidates: list[tuple[float, Path]] = []
    for state_path in root.glob("*/project/state.json"):
        try:
            candidates.append((state_path.stat().st_mtime, state_path.parent.parent))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return SongProjectState.load(candidates[0][1])


def _link_project(
    project: SongProjectState | None, tracks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if project is None:
        return None
    snapshot = project.snapshot()
    brief = snapshot.get("brief") or {}
    lyrics = _normalise_lyrics(str(brief.get("lyrics") or ""))
    chosen: dict[str, Any] | None = None
    if lyrics:
        best = 0.0
        for track in tracks:
            candidate = _normalise_lyrics(str(track.get("lyrics") or ""))
            if not candidate:
                continue
            ratio = SequenceMatcher(None, lyrics[:1200], candidate[:1200]).ratio()
            if ratio > best:
                best = ratio
                chosen = track
        if best < 0.72:
            chosen = None
    if chosen is None and snapshot.get("audio"):
        # 没有歌词时只按工程自己记录的音频路径找；空工程不应该被强行
        # 关联到磁盘上的第一首成品。
        audio = str(snapshot.get("audio") or "")
        chosen = next(
            (t for t in tracks if audio and str(t.get("audio") or "") == audio),
            None,
        )
    if chosen is None:
        # 老 state 没记音频、brief 也是空壳时，按曲目自带的 project_id（即工程目录）关联。
        chosen = next(
            (t for t in tracks if str(t.get("project_id") or "") == project.project_id),
            None,
        )
    if chosen is not None:
        chosen["project_id"] = project.project_id
        chosen["current"] = True
        snapshot["preview_track_id"] = chosen["id"]
        if not snapshot.get("audio"):
            # 只改响应里的展示字段，不把交付音频写进工程状态；
            # 下一次真正渲染时 state.audio 仍然是引擎产物。
            snapshot["audio"] = chosen.get("audio") or ""
    # state.brief 可能是空壳：歌名以 song.json/brief.json 为准回填，
    # 侧栏与顶栏才不会读到两个源。
    brief = snapshot.setdefault("brief", {})
    wf_title = _workflow_title(data_dir() / "songs" / project.project_id)
    if not str(brief.get("title") or "").strip():
        brief["title"] = chosen.get("title") if chosen else ""
        if not str(brief.get("title") or "").strip():
            brief["title"] = wf_title
    return snapshot


# ---------- 曲库：独立存储 ----------
# 曲库不是工程/聊天产物的一个视图，它有自己的盘和账：
#   data/library/index.json       索引（唯一权威）
#   data/library/<lib_id>/<file>  入库副本（从工程里复制过来，之后各过各的）
# 工程被清、版本被 prune、消息被清理，都不该把曲库里的歌带走；
# 反过来，曲库移出也只删自己那份副本，不碰工程里的工作文件。

def _library_root() -> Path:
    return data_dir() / "library"


def _library_index() -> Path:
    return _library_root() / "index.json"


def _legacy_manifest() -> Path:
    """旧版曲库清单（只记路径、音频还留在工程里）。首次读库时迁走。"""
    return data_dir() / "曲库.json"


def _lib_id(source: Path | str) -> str:
    return hashlib.sha1(str(source).lower().encode("utf-8")).hexdigest()[:12]


def _sid_from_path(path: Path) -> str:
    parts = path.parts
    for name in ("songs", "workflows"):
        if name in parts:
            index = parts.index(name)
            if index + 1 < len(parts):
                return parts[index + 1]
    return ""


def _write_library(items: dict[str, dict[str, Any]]) -> None:
    root = _library_root()
    root.mkdir(parents=True, exist_ok=True)
    path = _library_index()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": 2, "items": items}, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


def _migrate_legacy_library() -> dict[str, dict[str, Any]]:
    """把老清单里的歌搬进独立曲库目录，搬完把老清单改名留底。"""
    legacy = _legacy_manifest()
    if not legacy.is_file():
        return {}
    try:
        raw = json.loads(legacy.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    rows = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(rows, dict):
        return {}
    items: dict[str, dict[str, Any]] = {}
    for key, row in rows.items():
        if not isinstance(row, dict):
            continue
        source = Path(str(row.get("audio") or key)).resolve()
        lib_id = _lib_id(source)
        dest = _library_root() / lib_id / source.name
        try:
            if source.is_file() and not (dest.is_file() and dest.stat().st_size == source.stat().st_size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
        except OSError:
            pass
        sid = _sid_from_path(source)
        brief = _read_json(data_dir() / "songs" / sid / "brief.json") if sid else {}
        items[lib_id] = {
            **row,
            "id": lib_id,
            "audio": str(dest.resolve()) if dest.is_file() else "",
            "source": str(source),
            # 曲库独立后要自带词：工程那边被清掉，歌词不能跟着没
            "lyrics": row.get("lyrics") or (
                brief.get("lyrics") if isinstance(brief.get("lyrics"), str) else ""
            ),
            "bytes": dest.stat().st_size if dest.is_file() else 0,
        }
    _write_library(items)
    try:
        legacy.replace(legacy.with_suffix(".json.bak-v2"))
    except OSError:
        pass
    return items


def _read_library() -> dict[str, dict[str, Any]]:
    path = _library_index()
    if not path.is_file():
        return _migrate_legacy_library()
    try:
        raw = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return {}
    items = raw.get("items") if isinstance(raw, dict) else None
    return items if isinstance(items, dict) else {}


def library_keys() -> set[str]:
    """已入库音频在**工程里的原始路径**（小写），用来给扫描结果打 confirmed。"""
    return {
        str(Path(str(row.get("source") or "")).resolve()).lower()
        for row in _read_library().values()
        if row.get("source")
    }


def library_audio(source: str) -> str:
    """这条工程产物在曲库里的副本路径（没入库就空串）。"""
    key = str(Path(str(source or "")).resolve()).lower() if source else ""
    for row in _read_library().values():
        if key and str(Path(str(row.get("source") or "")).resolve()).lower() == key:
            return str(row.get("audio") or "")
    return ""


def library_confirm(
    audio: str,
    *,
    song_id: str = "",
    version_id: str = "",
    label: str = "",
    title: str = "",
) -> dict[str, Any]:
    """入库＝把成品复制一份进 data/library，之后曲库与工程互不影响。

    可以重复调用：同一份源文件只认一条（按源路径 hash），重入库只刷新元信息。
    """
    target = Path(str(audio or "")).resolve()
    if not target.is_file():
        return {"ok": False, "error": "missing", "message": "这份音频不在磁盘上，没法入库。"}
    items = _read_library()
    lib_id = _lib_id(target)
    row = items.get(lib_id) or {}
    dest_dir = _library_root() / lib_id
    dest = dest_dir / target.name
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        if not (dest.is_file() and dest.stat().st_size == target.stat().st_size):
            shutil.copy2(target, dest)
    except OSError as exc:
        return {"ok": False, "error": "copy", "message": f"复制进曲库失败：{exc}"}

    if not title:
        # 入参常常只有音频路径：从扫描结果里借一下标题和歌词，曲库独立后要自带这些。
        for track in _scan_workflow_songs() + _scan_render_tracks():
            if str(track.get("audio") or "").lower() == str(target).lower():
                title = str(track.get("title") or "")
                row = {**row, "lyrics": str(track.get("lyrics") or "")}
                break
    items[lib_id] = {
        **row,
        "id": lib_id,
        "title": title or row.get("title") or target.stem,
        "audio": str(dest.resolve()),
        "source": str(target),
        "song_id": song_id or row.get("song_id") or _sid_from_path(target),
        "version_id": version_id or row.get("version_id") or "",
        "label": label or row.get("label") or "",
        "bytes": dest.stat().st_size,
        "confirmed_at": time.time(),
    }
    _write_library(items)
    return {"ok": True, "audio": str(dest.resolve()), "source": str(target), "id": lib_id}


def library_remove(audio: str) -> dict[str, Any]:
    """从曲库移出：删掉曲库自己那份副本和索引，工程里的工作文件不动。"""
    raw = str(audio or "")
    if not raw:
        return {"ok": False, "error": "missing", "message": "没给音频路径。"}
    target = str(Path(raw).resolve()).lower()
    items = _read_library()
    hit = ""
    for lib_id, row in items.items():
        for value in (row.get("source"), row.get("audio")):
            if value and str(Path(str(value)).resolve()).lower() == target:
                hit = lib_id
                break
        if hit:
            break
    if not hit:
        return {"ok": False, "error": "missing", "message": "这首不在曲库里。"}
    row = items.pop(hit)
    _write_library(items)
    folder = (_library_root() / hit).resolve()
    if _under(folder, _library_root().resolve()) and folder.parent == _library_root().resolve():
        shutil.rmtree(folder, ignore_errors=True)
    return {
        "ok": True,
        "title": row.get("title") or Path(raw).stem,
        "removed_copy": str(row.get("audio") or ""),
    }


def list_tracks() -> list[dict[str, Any]]:
    tracks = _scan_workflow_songs() + _scan_render_tracks()
    library = _read_library()
    by_source = {
        str(Path(str(row.get("source"))).resolve()).lower(): row
        for row in library.values()
        if row.get("source")
    }
    linked: set[str] = set()
    for track in tracks:
        # 盘上有这首歌 ≠ 它在曲库里。曲库只收人点过「定稿入库」的那一份。
        entry = by_source.get(str(track.get("audio") or "").lower())
        track["confirmed"] = entry is not None
        if entry:
            # 工程里是工作文件，曲库里是独立副本：播放/下载走副本，避免工程清理牵连曲库。
            track["library_id"] = str(entry.get("id") or "")
            track["library_audio"] = str(entry.get("audio") or "")
            linked.add(str(entry.get("id") or ""))
    # 工程被清掉后，曲库条目还得能自己站出来（它已经不在扫描结果里了）
    for lib_id, entry in library.items():
        if lib_id in linked:
            continue
        copy = Path(str(entry.get("audio") or ""))
        if not copy.is_file():
            continue
        track = _track(
            track_id=f"lib-{lib_id}",
            title=str(entry.get("title") or copy.stem),
            audio=copy,
            kind="library",
            source="library",
            meta={"duration_s": None},
            lyrics=str(entry.get("lyrics") or ""),
            created_at=float(entry.get("confirmed_at") or 0) or None,
        )
        track["confirmed"] = True
        track["library_only"] = True
        track["library_id"] = lib_id
        track["library_audio"] = str(copy.resolve())
        track["song_id"] = str(entry.get("song_id") or "")
        tracks.append(track)
    project = _load_current_project()
    snapshot = _link_project(project, tracks)
    if snapshot is not None and snapshot.get("preview_track_id"):
        for track in tracks:
            track["current"] = track["id"] == snapshot["preview_track_id"]
    return tracks


def list_versions(limit: int = 30) -> list[dict[str, Any]]:
    """迭代版本：只有走到 master 的成品才编号，候选不列出来。"""
    rows: list[Any] = []
    seen: set[str] = set()
    stores: list[Any] = []
    # 版本索引落在每首歌自己的目录里（data/songs/<song>/versions）。
    for song_dir in sorted((data_dir() / "songs").glob("*/versions")):
        if (song_dir / "index.json").is_file():
            stores.append(VersionStore(song_dir))
    for store in stores:
        try:
            found = store.list(limit=None)
        except VersionStoreError:
            continue
        for row in found:
            if getattr(row, "kind", "candidate") != "iteration":
                continue
            # 待确认的成品不进库：人点头（mark kept）之后才在这里出现。
            if str(getattr(row, "status", "")) != "kept":
                continue
            if row.version_id in seen:
                continue
            seen.add(row.version_id)
            rows.append(row)
    rows.sort(key=lambda row: (int(getattr(row, "seq", 0) or 0), row.created_at), reverse=True)
    output: list[dict[str, Any]] = []
    for row in rows[: max(1, limit)]:
        path = Path(row.audio_path).expanduser()
        if not path.is_file():
            continue
        output.append({
            "id": row.version_id,
            "title": f"v{row.seq}" if getattr(row, "seq", 0) else _display_title(path.stem),
            "seq": int(getattr(row, "seq", 0) or 0),
            "kind": "iteration",
            "audio": str(path.resolve()),
            "duration_s": row.duration_s,
            "duration": _fmt_duration(row.duration_s),
            "status": row.status,
            "reason": row.reason,
            "seed": row.seed,
            "created_at": row.created_at,
            "meta": row.meta,
        })
    return output


def _settings_payload() -> dict[str, Any]:
    cfg = deepseek_config(required=False)
    path = env_file()
    return {
        "deepseek": {
            "configured": cfg is not None,
            "key_hint": cfg.masked_key() if cfg is not None else None,
            "model": cfg.model if cfg is not None else None,
            "base_url": cfg.base_url if cfg is not None else None,
        },
        "env_file": str(path),
        "env_file_exists": path.is_file(),
        "data_dir": str(data_dir()),
    }


_HW_LOCK = threading.Lock()
_HW_CACHE: dict[str, Any] = {"at": 0.0, "ttl": 30.0, "value": None}
_HW_THREAD: threading.Thread | None = None
_ENGINE_PY = _PROJECT_ROOT / "engine" / "venv_xpu" / "Scripts" / "python.exe"


def _hardware_seed() -> dict[str, Any]:
    """一份干净的硬件快照。probing 明确区分「探测中」和「探测失败」。"""
    return {
        "available": False,
        "name": "XPU",
        "backend": "XPU",
        "total_gb": 0.0,
        "free_gb": 0.0,
        "used_gb": 0.0,
        "percent": 0.0,
        "probing": False,
        "error": "",
    }


def _probe_hardware() -> None:
    """后台唯一探测点：同一时刻只允许一个 torch 子进程碰 XPU。"""
    now = time.time()
    with _HW_LOCK:
        cached = _HW_CACHE.get("value")
        ttl = float(_HW_CACHE.get("ttl") or 30.0)
        if cached is not None and now - float(_HW_CACHE.get("at") or 0) < ttl:
            return
    value = _hardware_seed()
    if _ENGINE_PY.is_file():
        code = (
            "import json, torch;"
            "free,total=torch.xpu.mem_get_info(0);"
            "print(json.dumps({'name':torch.xpu.get_device_name(0),"
            "'free':int(free),'total':int(total)}))"
        )
        try:
            proc = subprocess.run(
                [str(_ENGINE_PY), "-c", code],
                cwd=str(_PROJECT_ROOT / "engine"),
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=40,
            )
            raw = (proc.stdout or "").strip().splitlines()
            payload = json.loads(raw[-1]) if raw else {}
            total = float(payload.get("total") or 0) / (1024 ** 3)
            free = float(payload.get("free") or 0) / (1024 ** 3)
            if total > 0:
                value.update({
                    "available": True,
                    "name": str(payload.get("name") or "XPU"),
                    "total_gb": round(total, 2),
                    "free_gb": round(free, 2),
                    "used_gb": round(total - free, 2),
                    "percent": round((total - free) / total * 100, 1),
                })
            else:
                detail = (proc.stderr or "").strip().splitlines()
                value["error"] = "XPU 没有返回显存信息" + (f"：{detail[-1][:160]}" if detail else "")
        except subprocess.TimeoutExpired:
            value["error"] = "XPU 探测超时（40 秒），可能正被生成任务占用"
        except Exception as exc:  # noqa: BLE001 - 硬件探测失败不拖垮页面
            value["error"] = f"XPU 探测失败：{type(exc).__name__}: {exc}"[:300]
    else:
        value["error"] = f"找不到 XPU 引擎解释器：{_ENGINE_PY}"
    with _HW_LOCK:
        # 失败时缓存短一点，让界面能尽快自愈重试。
        _HW_CACHE["at"] = time.time()
        _HW_CACHE["ttl"] = 30.0 if value["available"] else 8.0
        _HW_CACHE["value"] = dict(value)


def _hardware_snapshot(force: bool = False) -> dict[str, Any]:
    """接口永远秒回：有缓存给缓存，没有就标 probing 并后台开探测。"""
    global _HW_THREAD
    now = time.time()
    with _HW_LOCK:
        cached = _HW_CACHE.get("value")
        ttl = float(_HW_CACHE.get("ttl") or 30.0)
        fresh = cached is not None and now - float(_HW_CACHE.get("at") or 0) < ttl
        if fresh and not force:
            return dict(cached)
        if _HW_THREAD is None or not _HW_THREAD.is_alive():
            _HW_THREAD = threading.Thread(
                target=_probe_hardware, daemon=True, name="studio-hw-probe",
            )
            _HW_THREAD.start()
        base = dict(cached) if cached is not None else _hardware_seed()
    base["probing"] = True
    return base


_PEAK_LOCK = threading.Lock()
_PEAK_CACHE: dict[tuple[str, int, float, int], dict[str, Any]] = {}

def _peaks(path: Path, bars: int) -> dict[str, Any]:
    bars = max(16, min(240, int(bars)))
    stat = path.stat()
    key = (str(path), bars, stat.st_mtime, stat.st_size)
    with _PEAK_LOCK:
        cached = _PEAK_CACHE.get(key)
        if cached is not None:
            return dict(cached)
    try:
        with sf.SoundFile(str(path)) as handle:
            frames = len(handle)
            step = max(1, frames // bars)
            values: list[float] = []
            for index in range(bars):
                handle.seek(index * step)
                block = handle.read(min(step, frames - index * step), dtype="float32", always_2d=True)
                if block.size == 0:
                    values.append(0.0)
                else:
                    values.append(float(np.max(np.abs(block))))
            duration = frames / float(handle.samplerate) if handle.samplerate else 0.0
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"读不出波形：{exc}") from exc
    peak = max(values) or 1.0
    values = [round((value / peak) ** 0.72, 4) for value in values]
    payload = {"peaks": values, "duration_s": round(duration, 2), "bars": bars}
    with _PEAK_LOCK:
        if len(_PEAK_CACHE) > 80:
            _PEAK_CACHE.clear()
        _PEAK_CACHE[key] = dict(payload)
    return payload


_LOUD_LOCK = threading.Lock()
_LOUD_CACHE: dict[tuple[str, float, int], dict[str, Any]] = {}


def _loudness(path: Path) -> dict[str, Any]:
    """ffmpeg ebur128 的整曲测量；只读取，不重编码。"""
    stat = path.stat()
    key = (str(path), stat.st_mtime, stat.st_size)
    with _LOUD_LOCK:
        cached = _LOUD_CACHE.get(key)
        if cached is not None:
            return dict(cached)
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-filter_complex", "ebur128=peak=true", "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    text = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    integrated = re.findall(r"Integrated loudness:\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", text, re.S)
    true_peak = re.findall(r"True peak:\s*Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", text, re.S)
    if not integrated or not true_peak:
        raise HTTPException(status_code=500, detail="ffmpeg 没有返回 LUFS / 真峰值")
    payload = {
        "integrated_lufs": float(integrated[-1]),
        "true_peak_dbfs": float(true_peak[-1]),
    }
    with _LOUD_LOCK:
        if len(_LOUD_CACHE) > 40:
            _LOUD_CACHE.clear()
        _LOUD_CACHE[key] = dict(payload)
    return payload


@router.get("/overview")
def overview() -> dict[str, Any]:
    tracks = list_tracks()
    project = _load_current_project()
    snapshot = _link_project(project, tracks)
    return {
        "tracks": tracks,
        "presets": list_presets(),
        "project": snapshot,
        "versions": list_versions(30),
        "hardware": _hardware_snapshot(),
        "settings": _settings_payload(),
        "engine": {
            "name": "ACE-Step 1.5",
            "model": "acestep-v15-xl-sft-bf16",
            "lm": "acestep-5Hz-lm-4B",
            "sample_rate": 48000,
            "backend": "XPU",
        },
        "stats": {
            "tracks": len(tracks),
            "songs": sum(1 for t in tracks if t.get("kind") == "song"),
            "versions": len(list_versions(30)),
        },
    }


@router.get("/tracks")
def tracks(confirmed_only: bool = False) -> dict[str, Any]:
    """全部素材走这里（后期页要用）；confirmed_only=1 只回曲库里的。"""
    rows = list_tracks()
    library = _read_library()
    if confirmed_only:
        rows = [row for row in rows if row.get("confirmed")]
    return {"tracks": rows, "library_size": len(library)}


@router.get("/library/check")
def library_check(audio: str = "") -> dict[str, Any]:
    """这份音频在不在曲库里：在就回曲库副本路径，播放卡据此显示「已入库」。"""
    copy = library_audio(audio) if audio else ""
    return {"ok": bool(copy), "library_audio": copy}


@router.delete("/library")
def library_delete(audio: str = "") -> dict[str, Any]:
    """移出曲库：删掉曲库副本和索引，工程里的工作文件不动。"""
    if not audio:
        raise HTTPException(status_code=400, detail="要移出哪一首？")
    result = library_remove(audio)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=str(result.get("message") or "不在曲库"))
    return result


@router.post("/projects")
def create_project(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """新建一份真实的工程状态，让“新建工程”不是只清空前端。"""
    body = payload or {}
    brief = body.get("brief")
    if not isinstance(brief, dict):
        brief = {}
        intent = str(body.get("intent") or "").strip()
        if intent:
            brief["intent"] = intent[:400]
    project_id = uuid.uuid4().hex[:16]
    root = data_dir() / "songs" / project_id
    state = SongProjectState.create(root, project_id=project_id, brief=brief)
    _write_pointer(project_id)
    snapshot = state.snapshot()
    snapshot["preview_track_id"] = None
    return {"project": snapshot}


def _project_meta_path(project_id: str) -> Path:
    return data_dir() / "songs" / project_id / "project" / "meta.json"


def _project_meta(project_id: str) -> dict[str, Any]:
    raw = _read_json(_project_meta_path(project_id))
    return {
        "name": str(raw.get("name") or "")[:60],
        "group": str(raw.get("group") or "")[:30],
    }


@router.get("/projects")
def projects_index() -> dict[str, Any]:
    """磁盘上真实存在的工程清单（按更新时间倒序），左侧「最近工程」用它。"""
    root = data_dir() / "songs"
    if not root.is_dir():
        return {"projects": []}
    rows: list[dict[str, Any]] = []
    tracks = list_tracks()
    for state_path in root.glob("*/project/state.json"):
        try:
            state = SongProjectState.load(state_path.parent.parent)
            snapshot = state.snapshot()
            updated = state_path.stat().st_mtime
        except Exception:  # noqa: BLE001
            continue
        linked = _link_project(state, tracks) or snapshot
        brief = snapshot.get("brief") or {}
        nodes = snapshot.get("nodes") or {}
        audio = str(linked.get("audio") or "")
        preview = linked.get("preview_track_id")
        rendered = bool(audio) or bool(preview)
        stages: list[str] = []
        if brief.get("lyrics") or brief.get("style") or brief.get("bpm"):
            stages.append("demo")
        if rendered or any(isinstance(node, dict) and node.get("status") == "done" for node in nodes.values()):
            stages.append("inst")
        if rendered:
            stages.append("song")
        if str(snapshot.get("status") or "") == "done":
            stages.append("meta")
        name = str(brief.get("title") or brief.get("intent") or "").strip()
        if not name:
            preview_track = next((t for t in tracks if t.get("id") == preview), None)
            if preview_track:
                name = str(preview_track.get("title") or "").strip()
        if not name:
            own_track = next((t for t in tracks if str(t.get("project_id") or "") == state.project_id), None)
            if own_track:
                name = str(own_track.get("title") or "").strip()
        if not name:
            name = _workflow_title(state_path.parent.parent)
        meta = _project_meta(state.project_id)
        rows.append({
            "id": state.project_id,
            "name": (meta["name"] or name[:40] or "未命名工程"),
            "group": meta["group"],
            "status": str(snapshot.get("status") or "draft"),
            "version": int(snapshot.get("version") or 1),
            "updated": round(updated, 3),
            "preview_track_id": preview,
            "audio": audio,
            "stages": stages,
        })
    rows.sort(key=lambda item: item["updated"], reverse=True)
    return {"projects": rows, "current": _read_pointer()}


@router.post("/projects/{project_id}/open")
def open_project(project_id: str) -> dict[str, Any]:
    """把某个工程设成「当前工程」：后续概览、聊天语境、右栏都读它。"""
    state_path = data_dir() / "songs" / project_id / "project" / "state.json"
    if not state_path.exists():
        raise HTTPException(status_code=404, detail="磁盘上没有这个工程")
    state = SongProjectState.load(state_path.parent.parent)
    _write_pointer(project_id)
    return {"project": _link_project(state, list_tracks())}


@router.put("/projects/{project_id}/meta")
def update_project_meta(project_id: str, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """改名 / 分组落盘：左侧列表换窗口、换机器都还在。"""
    if not (data_dir() / "songs" / project_id / "project" / "state.json").is_file():
        raise HTTPException(status_code=404, detail="磁盘上没有这个工程")
    body = payload or {}
    meta = _project_meta(project_id)
    if "name" in body:
        meta["name"] = str(body.get("name") or "").strip()[:60]
    if "group" in body:
        meta["group"] = str(body.get("group") or "").strip()[:30]
    path = _project_meta_path(project_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return {"id": project_id, **meta}


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, Any]:
    """删除工程：挪到 songs/_deleted 下，不真删——手滑还能捞回来。"""
    root = data_dir() / "songs"
    source = root / project_id
    if not source.is_dir():
        raise HTTPException(status_code=404, detail="磁盘上没有这个工程")
    trash = root / "_deleted"
    trash.mkdir(parents=True, exist_ok=True)
    target = trash / f"{project_id}-{int(time.time())}"
    shutil.move(str(source), str(target))
    if _read_pointer() == project_id:
        try:
            _pointer_path().unlink()
        except OSError:
            pass
    return {"deleted": True, "moved_to": str(target)}


@router.get("/presets")
def presets() -> dict[str, Any]:
    return {"presets": list_presets()}


@router.get("/presets/schema")
def presets_schema() -> dict[str, Any]:
    return presets_api.schema()


@router.post("/presets")
def create_preset(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"preset": presets_api.create(payload)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/presets/{preset_id}")
def update_preset(preset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return {"preset": presets_api.update(preset_id, payload)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="内置预设不能改；自定义预设里也没有这一条") from exc


@router.delete("/presets/{preset_id}")
def delete_preset(preset_id: str) -> dict[str, Any]:
    if not presets_api.delete(preset_id):
        raise HTTPException(status_code=404, detail="没有这条自定义预设（内置的不能删）")
    return {"deleted": True}


@router.post("/presets/check")
def check_preset(payload: dict[str, Any]) -> dict[str, Any]:
    params = payload.get("params") if isinstance(payload.get("params"), dict) else payload
    result = presets_api.review(params or {}, use_model=bool(payload.get("use_model", True)))
    result["prompt"] = presets_api.compose_prompt(params or {})
    return result


@router.post("/presets/{preset_id}/apply")
def apply_preset(preset_id: str, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """把预设真正给出的维度写进工程状态；未给出的字段保持原值。

    内置预设除了风格、速度、乐器，还带着按风格固化好的渲染参数
    （步数/CFG/shift/codes 跟随度）；这些值走 apply_render_contract，
    聊天层的 LLM 永远改不到。
    """
    body = payload or {}
    try:
        preset, source = presets_api.get(preset_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail="没有这套预设；没有套用任何默认参数，请重新选择一套。",
        ) from exc
    params = preset.get("params") or {}

    project_id = str(body.get("project_id") or "").strip() or _read_pointer()
    state = SongProjectState.load(data_dir() / "songs" / project_id) if project_id else None
    created = False
    if state is None:
        project_id = uuid.uuid4().hex[:16]
        state = SongProjectState.create(
            data_dir() / "songs" / project_id, project_id=project_id, brief={},
        )
        _write_pointer(project_id)
        created = True

    brief = presets_api.to_brief(params)
    brief["preset"] = {
        "id": preset["id"],
        "name": preset.get("name") or "",
        "source": source,
        "applied_at": round(time.time(), 3),
        "params": params,
    }
    applied = sorted(state.patch(brief, reason=f"preset: {preset.get('name') or preset_id}"))
    render_values = (presets_api.to_nodes(params) or {}).get("render") or {}
    applied += [f"render.{key}" for key in state.apply_render_contract(
        render_values, reason=f"preset: {preset.get('name') or preset_id}",
    )]
    # 手动选的预设是用户拍板的设置：AI 的 patch() 不许改这些字段。
    # render 质量参数本来就在 LOCKED_RENDER_KEYS，这里锁的是 brief 侧。
    state.lock([f"brief.{key}" for key in applied if not key.startswith("render.")])

    return {
        "applied": applied,
        "created": created,
        "preset": {"id": preset["id"], "name": preset.get("name") or "", "params": params},
        "project": _link_project(state, list_tracks()),
    }


@router.post("/projects/{project_id}/vocal")
def set_project_vocal(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """聊天框里选的男女声落进工程 brief。

    内置预设的 `to_brief` 不带 vocal，所以这里写进去的 `target_voice`
    不会被后续套预设覆盖；选中状态从工程反读，切工程自然同步。
    """
    body = payload or {}
    root = data_dir() / "songs" / project_id
    state = SongProjectState.load(root)
    if state is None:
        raise HTTPException(status_code=404, detail="没有这个工程，先新建再选声音")
    value = str(body.get("vocal") or "").strip()[:80]
    applied = state.patch({"target_voice": value}, reason="composer: vocal")
    # 人声是用户在聊天框拍板的；清掉指定（value 为空）时解禁，交还给 AI。
    if value:
        state.lock(["brief.target_voice"])
    else:
        state.unlock(["brief.target_voice"])
    return {
        "applied": applied,
        "project": _link_project(state, list_tracks()),
    }


@router.get("/versions")
def versions(limit: int = 30) -> dict[str, Any]:
    return {"versions": list_versions(max(1, min(100, limit)))}


@router.get("/hardware")
def hardware(refresh: bool = False) -> dict[str, Any]:
    """秒回当前快照；前端自己轮询，不再把请求挂在 torch 初始化上。"""
    return _hardware_snapshot(force=bool(refresh))


@router.get("/peaks")
def peaks(path: str, bars: int = 72) -> dict[str, Any]:
    audio = _resolve_audio(path)
    return _peaks(audio, bars)


@router.get("/loudness")
def loudness(path: str) -> dict[str, Any]:
    return _loudness(_resolve_audio(path))


def _song_directory(raw: str) -> Path:
    path = Path(str(raw or "")).expanduser().resolve()
    directory = path if path.is_dir() else path.parent
    songs = (data_dir() / "songs").resolve()
    # 一首歌的全部产物都在 data/songs/<song>/ 下，音频在 render/ 或 master/ 里；
    # 统一收口到歌曲目录，逐字轴也落在那里。
    if _under(directory, songs):
        rel = directory.relative_to(songs)
        # render/、master/<hash>/、review/ 这些子层都收回到 <song>/ 本身。
        # 只认 render 一层时，点开母带版（master/<hash>/mix.wav）就查不到时间轴，
        # 播放器里的滚动歌词整块消失——而它明明就存在歌目录里。
        if len(rel.parts) >= 2:
            directory = songs / rel.parts[0]
    if not _under(directory, songs):
        raise HTTPException(status_code=400, detail="只对 data/songs 里的作品生成时间轴")
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail=f"作品目录不存在：{directory}")
    return directory


def _song_preview(directory: Path) -> Path:
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS]
    if not files:
        render_dir = directory / "render"
        if render_dir.is_dir():
            files = [p for p in render_dir.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS]
    if not files:
        raise HTTPException(status_code=404, detail="这个目录里没有音频文件")
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return (
        next((p for p in files if p.name.endswith("_ACE.mp3")), None)
        or next((p for p in files if p.suffix.lower() == ".mp3"), None)
        or next((p for p in files if p.suffix.lower() == ".wav"), files[0])
    )


@router.get("/usage")
def studio_usage() -> dict[str, Any]:
    """磁盘占用：按目录分类 + 每首歌体积。只读，不动文件。"""
    root = Path(data_dir())
    labels = (
        ("songs", "作品"), ("library", "曲库"), ("renders", "成品"), ("stems", "分轨"),
        ("exports", "导出"), ("voice", "音色"), ("trash", "回收站"),
    )
    buckets = [{"key": key, "label": label, "mb": _dir_mb(root / key)} for key, label in labels]
    live_ids = _live_workflow_ids(root)
    # songs/_deleted 与没人认领的分轨也算回收站：不列出来，用户就只看到
    # “作品 564 MB”却找不到任何一首歌，以为文件删不掉。
    dead_work = _dir_mb(root / "songs" / "_deleted")
    dead_stems = 0.0
    stems_dir = root / "stems"
    if stems_dir.is_dir():
        for folder in stems_dir.iterdir():
            if folder.is_dir() and folder.name not in live_ids:
                dead_stems += _dir_mb(folder)
    for bucket in buckets:
        if bucket["key"] == "songs":
            bucket["mb"] = round(max(0.0, bucket["mb"] - dead_work), 1)
        elif bucket["key"] == "stems":
            bucket["mb"] = round(max(0.0, bucket["mb"] - dead_stems), 1)
        elif bucket["key"] == "trash":
            bucket["mb"] = round(bucket["mb"] + dead_work + dead_stems, 1)
    songs: list[dict[str, Any]] = []
    orphans = 0
    orphan_mb = 0.0
    work = root / "songs"
    if work.is_dir():
        for folder in work.iterdir():
            if not folder.is_dir() or folder.name.startswith("_"):
                continue
            render = folder / "render"
            mb = _dir_mb(folder)
            if folder.name not in live_ids:
                # 工程已删、曲库也没引用：留在盘上的残留，单列出来交给清理
                orphans += 1
                orphan_mb += mb
                continue
            songs.append({
                "song_id": folder.name,
                "title": _song_title(folder.name) or folder.name[:6],
                "mb": mb,
                "renders": len([p for p in render.iterdir() if p.suffix.lower() in _AUDIO_EXTS]) if render.is_dir() else 0,
            })
    songs.sort(key=lambda row: row["mb"], reverse=True)
    # 回收站单列：移进回收站不等于释放，总量里不把它算成“还在用的数据”。
    live = sum(item["mb"] for item in buckets if item["key"] != "trash")
    return {
        "ok": True,
        "total_mb": round(live, 1),
        "buckets": buckets,
        "songs": songs[:40],
        "orphan_count": orphans,
        "orphan_mb": round(orphan_mb, 1),
    }


def _chat_store():
    """消息库与工程索引的唯一实例在 core_api 里。取不到就返回 None：
    占用统计只是只读面板，不能因为这一个引用挂掉整页 500。"""
    try:
        from interface import core_api as core_api_mod

        return getattr(core_api_mod, "store", None)
    except Exception:  # noqa: BLE001
        return None


def _live_workflow_ids(root: Path) -> set[str]:
    """还该留在 songs 里的目录名：活工程、工程里的歌、曲库引用、聊天附件。"""
    ids: set[str] = set()
    store_obj = _chat_store()
    if store_obj is not None:
        try:
            for project in store_obj.list_projects():
                ids.add(project.id)
                ids.update(str(sid) for sid in project.songs)
        except Exception:
            pass
    workflows = (root / "songs").resolve()
    for row in _read_library().values():
        for value in (row.get("source"), row.get("audio")):
            if not value:
                continue
            try:
                path = Path(str(value)).resolve()
            except OSError:
                continue
            if _under(path, workflows):
                parts = path.relative_to(workflows).parts
                if parts:
                    ids.add(parts[0])
    if store_obj is not None:
        try:
            for project_id in store_obj.chat_db.counts():
                for row in store_obj.messages(project_id):
                    for value in (row.get("attachments") or []) if isinstance(row, dict) else []:
                        try:
                            path = Path(str(value)).resolve()
                        except OSError:
                            continue
                        if _under(path, workflows):
                            parts = path.relative_to(workflows).parts
                            if parts:
                                ids.add(parts[0])
        except Exception:
            pass
    return ids


@router.post("/usage/prune")
def prune_usage(body: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """把每首歌的旧渲染移进回收站（保留最近 N 版）。

    只动“没被任何地方引用”的 wav：曲库里的、聊天里贴过的、最新一版都不碰，
    否则清一次磁盘，历史播放卡全变 404。移动不是删除，trash 里可手动找回。
    """
    payload = body or {}
    keep = max(1, min(10, int(payload.get("keep") or 2)))
    song_id = str(payload.get("song_id") or "")
    root = Path(data_dir())

    keep_paths: set[str] = set()
    for row in _read_library().values():
        # 源文件和曲库副本都算引用：副本是曲库自己的命，源文件是工程里的那版
        for value in (row.get("source"), row.get("audio")):
            if value:
                keep_paths.add(str(Path(str(value)).resolve()).lower())
    store_obj = _chat_store()
    if store_obj is not None:
        try:
            for project_id in store_obj.chat_db.counts():
                for row in store_obj.messages(project_id):
                    for path in (row.get("attachments") or []) if isinstance(row, dict) else []:
                        try:
                            keep_paths.add(str(Path(str(path)).resolve()).lower())
                        except OSError:
                            continue
        except Exception:
            pass

    trash = root / "trash" / f"prune-{int(time.time())}"
    moved, freed = 0, 0
    folders = [root / "songs" / song_id] if song_id else [p for p in (root / "songs").glob("*") if p.is_dir()]
    for folder in folders:
        render = folder / "render"
        if not render.is_dir():
            continue
        files = [p for p in render.iterdir() if p.suffix.lower() in _AUDIO_EXTS]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            if str(old.resolve()).lower() in keep_paths:
                continue
            target = trash / folder.name
            target.mkdir(parents=True, exist_ok=True)
            size = old.stat().st_size
            try:
                shutil.move(str(old), str(target / old.name))
            except OSError:
                continue
            moved += 1
            freed += size
    # 工程删了但目录还在的残稿：整个收进回收站，不然占用面板永远清不干净
    orphan_moved, orphan_mb = 0, 0.0
    if not song_id:
        live_ids = _live_workflow_ids(root)
        for folder in (root / "songs").glob("*"):
            if not folder.is_dir() or folder.name.startswith("_") or folder.name in live_ids:
                continue
            size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            target = trash / folder.name
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.move(str(folder), str(target))
            except OSError:
                continue
            orphan_moved += 1
            orphan_mb += size
    return {
        "ok": True,
        "moved": moved,
        "freed_mb": round(freed / 1048576, 1),
        "trash": str(trash) if (moved or orphan_moved) else "",
        "orphan_moved": orphan_moved,
        "orphan_mb": round(orphan_mb / 1048576, 1),
    }


@router.post("/usage/trash/empty")
def empty_trash() -> dict[str, Any]:
    """清空回收站：彻底删掉 data/trash、已删作品的 _deleted、没人认领的分轨。"""
    root = Path(data_dir())
    freed = _dir_mb(root / "trash") + _dir_mb(root / "songs" / "_deleted")
    targets = [root / "trash", root / "songs" / "_deleted"]
    live_ids = _live_workflow_ids(root)
    stems_dir = root / "stems"
    if stems_dir.is_dir():
        for folder in stems_dir.iterdir():
            if folder.is_dir() and folder.name not in live_ids:
                freed += _dir_mb(folder)
                targets.append(folder)
    for target in targets:
        shutil.rmtree(target, ignore_errors=True)
    (root / "trash").mkdir(parents=True, exist_ok=True)
    return {"ok": True, "freed_mb": round(freed, 1)}


def _dir_mb(folder: Path) -> float:
    if not folder.is_dir():
        return 0.0
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return round(total / 1048576, 1)


def _song_title(sid: str) -> str:
    folder = Path(data_dir()) / "songs" / sid
    for name in ("brief.json", "song.json"):
        data = _read_json(folder / name)
        if data.get("title"):
            return str(data["title"])
    return ""


@router.get("/lyrics-timing")
def read_lyrics_timing(path: str) -> dict[str, Any]:
    directory = _song_directory(path)
    payload = lyrics_timing.load(directory)
    if not payload.get("available"):
        state = lyrics_timing.status(directory)["state"]
        # 词改过、render 已经 stale：旧音频配新词转出来也是错的，不自动开转。
        if state == "missing" and not _render_current(directory):
            payload["state"] = "stale"
            return payload
        # 播放卡靠 GET 轮询等词轴；只读不建的话，没人触发转写，卡上永远没有滚动词。
        if state == "missing":
            meta = {
                **_read_json(directory / "制作结果.json"),
                **_read_json(directory / "ACE制作结果.json"),
                **_read_json(directory / "brief.json"),
            }
            lyrics = _lyrics_from_dir(directory, meta)
            audio = _song_preview(directory)
            if lyrics.strip():
                state = lyrics_timing.ensure_async(directory, audio, lyrics)
        payload["state"] = state
    return payload


@router.post("/lyrics-timing")
def build_lyrics_timing(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    body = payload or {}
    directory = _song_directory(str(body.get("path") or ""))
    meta = {
        **_read_json(directory / "制作结果.json"),
        **_read_json(directory / "ACE制作结果.json"),
        **_read_json(directory / "brief.json"),
    }
    lyrics = _lyrics_from_dir(directory, meta)
    audio = _song_preview(directory)
    if not lyrics.strip():
        raise HTTPException(status_code=400, detail="这首歌没有歌词，无法生成逐字时间轴")
    try:
        result = lyrics_timing.build(
            directory, audio, lyrics,
            creator=str(body.get("creator") or ""),
            force=bool(body.get("force")),
        )
    except Exception as exc:  # noqa: BLE001 - 转写失败要原样告诉前端
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc
    return result


def _ffmpeg_bin() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        _PROJECT_ROOT / "tools" / "ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _track_by_id(track_id: str) -> dict[str, Any]:
    for track in list_tracks():
        if str(track.get("id")) == str(track_id):
            return track
    raise HTTPException(status_code=404, detail=f"作品库里没有这个作品：{track_id}")


@router.post("/tracks/{track_id}/overwrite")
async def overwrite_track(track_id: str, request: Request) -> dict[str, Any]:
    """后期调校保存：另存为新版本，原曲一个字节都不动。

    以前这里是真覆盖（留 .prepost 备份再替换），换声纹一保存就把原唱盖掉；
    现在改成写一份 `<名字>-post-<MMDD-HHMMSS>.wav`，作品库里多一条，原曲还在。
    """
    track = _track_by_id(track_id)
    raw = await request.body()
    if len(raw) < 128:
        raise HTTPException(status_code=400, detail="上传的音频是空的")
    target = _resolve_audio(str(track.get("audio") or ""))

    work = Path(tempfile.mkdtemp(prefix="af-post-"))
    staged = work / "edit.wav"
    staged.write_bytes(raw)
    try:
        info = sf.info(str(staged))
    except Exception as exc:  # noqa: BLE001 - 客户端上传内容不可信
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"上传内容不是可读的音频：{exc}") from exc
    if info.format != "WAV":
        shutil.rmtree(work, ignore_errors=True)
        raise HTTPException(status_code=400, detail="只接受 WAV 保存，前端导出就是 WAV")

    suffix = target.suffix.lower() or ".wav"
    stamp = time.strftime("%m%d-%H%M%S")
    saved = target.with_name(f"{target.stem}-post-{stamp}{suffix}")
    n = 2
    while saved.exists():
        saved = target.with_name(f"{target.stem}-post-{stamp}-{n}{suffix}")
        n += 1
    try:
        if suffix in {".wav", ".aiff"}:
            incoming = staged
        else:
            ffmpeg = _ffmpeg_bin()
            if not ffmpeg:
                raise HTTPException(
                    status_code=501,
                    detail=f"存成 {suffix} 需要 ffmpeg，本机没有找到",
                )
            incoming = work / f"converted{suffix}"
            codec = {".mp3": ["-c:a", "libmp3lame", "-q:a", "2"], ".flac": ["-c:a", "flac"]}.get(
                suffix, []
            )
            proc = subprocess.run(  # noqa: S603 - 参数固定，路径来自白名单校验
                [ffmpeg, "-y", "-loglevel", "error", "-i", str(staged), *codec, str(incoming)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not incoming.is_file():
                raise HTTPException(
                    status_code=500,
                    detail=f"转码成 {suffix} 失败：{proc.stderr.strip()[:200]}",
                )
        shutil.copyfile(incoming, saved)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    duration = _duration(saved)
    new_id = ""
    for row in list_tracks():
        if Path(str(row.get("audio") or "")).resolve() == saved.resolve():
            new_id = str(row.get("id") or "")
            break
    return {
        "ok": True,
        "track_id": track_id,
        "new_track_id": new_id,
        "path": str(saved.resolve()),
        "duration_s": duration,
        "duration": _fmt_duration(duration),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "backup": None,
        "replaced": False,
        "edited_at": _iso(time.time()),
    }


@router.get("/tracks/{track_id}/detail")
def track_detail(track_id: str) -> dict[str, Any]:
    """一首歌的全部配套产出：母带、人声、伴奏、歌词、谱面、版本。

    作品库点进去看的就是这里。没有的产出如实标 ready=false，不拿占位项凑数。
    """
    track = _track_by_id(track_id)
    audio = _resolve_audio(str(track.get("audio") or ""))
    # 音频在 data/songs/<song>/... 时，同目录下的 master/ 才是母带真身
    song_dir: Path | None = None
    try:
        rel = audio.resolve().relative_to((data_dir() / "songs").resolve())
        if len(rel.parts) >= 2:
            song_dir = data_dir() / "songs" / rel.parts[0]
    except ValueError:
        song_dir = None

    def item(
        key: str, label: str, kind: str, path: Path | None, **extra: Any,
    ) -> dict[str, Any]:
        if path is None or not path.is_file():
            return {"key": key, "label": label, "kind": kind, "ready": False, **extra}
        seconds = _duration(path)
        return {
            "key": key, "label": label, "kind": kind, "ready": True,
            "path": str(path.resolve()),
            "url": f"/api/audio?path={path.resolve().as_posix()}",
            "duration_s": seconds,
            "duration": _fmt_duration(seconds),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "modified_at": _iso(path.stat().st_mtime),
            **extra,
        }

    assets: list[dict[str, Any]] = []
    master_mix: Path | None = None
    if song_dir and (song_dir / "master").is_dir():
        mixes = sorted(
            (song_dir / "master").rglob("mix.wav"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        master_mix = mixes[0] if mixes else None
    has_master = bool(master_mix and master_mix.is_file())
    assets.append(item(
        "master", "母带", "audio",
        master_mix if has_master else audio,
        note="母带 EQ 后成品" if has_master else "渲染成品",
    ))

    # 分轨：先认当前母带那版的 stems（vocal_stem/accompaniment_stem），
    # 再认旧的 vocal.wav，最后认后期单独拆出来的 data/stems/<id>
    vocal = accomp = None
    if song_dir:
        roots = [master_mix.parent / "stems"] if has_master else []
        roots += [song_dir / "master" / "stems", song_dir / "master"]
        names = (("vocal_stem.wav", "vocal.wav"), ("accompaniment_stem.wav", "accompaniment.wav"))
        for folder in roots:
            vpath = next((folder / name for name in names[0] if (folder / name).is_file()), None)
            if vpath is None:
                continue
            vocal = vpath
            apath = next((folder / name for name in names[1] if (folder / name).is_file()), None)
            accomp = apath
            break
    loose = data_dir() / "stems" / track_id
    if vocal is None and (loose / "vocals.wav").is_file():
        vocal = loose / "vocals.wav"
        accomp = loose / "instrumental.wav"
    # 后期那条分轨接口是按工程 id 落的目录，这里也要认
    if vocal is None and song_dir:
        loose = data_dir() / "stems" / song_dir.name
        if (loose / "vocals.wav").is_file():
            vocal = loose / "vocals.wav"
            accomp = loose / "instrumental.wav"
    assets.append(item("vocal", "人声", "audio", vocal, note="分离出的人声轨"))
    assets.append(item("instrumental", "伴奏", "audio", accomp, note="分离出的伴奏轨"))

    lyrics = str(track.get("lyrics") or "").strip()
    assets.append({
        "key": "lyrics", "label": "歌词", "kind": "text", "ready": bool(lyrics),
        "text": lyrics,
        "lines": len([line for line in lyrics.splitlines() if line.strip()]),
    })

    # 谱面：现在链路里没有出谱的环节，如实说"没有"，不摆一个空壳
    score_hits: list[Path] = []
    if song_dir:
        for pattern in ("*.mid", "*.midi", "*.musicxml", "*.mxl"):
            score_hits.extend(sorted((song_dir / "score").glob(pattern)) if (song_dir / "score").is_dir() else [])
    assets.append(item(
        "score", "乐谱", "file", score_hits[0] if score_hits else None,
        note="" if score_hits else "链路里还没有出谱环节",
    ))

    # 版本：只列已确认（kept）的，与作品库口径一致
    versions: list[dict[str, Any]] = []
    try:
        for row in list_versions(limit=50):
            row_audio = str(row.get("audio") or "")
            if row_audio and Path(row_audio).resolve() == audio.resolve():
                versions.append({
                    "version_id": str(row.get("id") or ""),
                    "label": str(row.get("title") or ""),
                    "seq": int(row.get("seq") or 0),
                    "created_at": str(row.get("created_at") or ""),
                    "reason": str(row.get("reason") or ""),
                    "audio": row_audio,
                })
    except Exception:  # noqa: BLE001 - 版本索引坏了不该让详情页整页失败
        versions = []

    return {
        "track": track,
        "project_id": str(track.get("project_id") or (song_dir.name if song_dir else "")),
        "song_dir": str(song_dir.resolve()) if song_dir else "",
        "assets": assets,
        "versions": versions,
    }


@router.get("/tracks/{track_id}/backup")
def track_backup(track_id: str) -> dict[str, Any]:
    """后期覆盖前留的 .prepost 备份还在不在——回滚按钮据此启用。"""
    track = _track_by_id(track_id)
    target = _resolve_audio(str(track.get("audio") or ""))
    backup = target.with_name(f"{target.stem}.prepost{target.suffix}")
    if not backup.is_file():
        return {"exists": False, "path": None}
    return {
        "exists": True,
        "path": str(backup.resolve()),
        "size_mb": round(backup.stat().st_size / (1024 * 1024), 2),
        "created_at": _iso(backup.stat().st_mtime),
    }


@router.post("/tracks/{track_id}/restore")
def restore_track(track_id: str) -> dict[str, Any]:
    """回滚到覆盖前的版本：备份写回原文件，备份随后删掉（只能回一次）。"""
    track = _track_by_id(track_id)
    target = _resolve_audio(str(track.get("audio") or ""))
    backup = target.with_name(f"{target.stem}.prepost{target.suffix}")
    if not backup.is_file():
        raise HTTPException(status_code=404, detail="这首歌没有可回滚的备份")
    staging = target.with_name(f".{target.name}.af-restore")
    shutil.copyfile(backup, staging)
    os.replace(staging, target)
    backup.unlink(missing_ok=True)
    duration = _duration(target)
    return {
        "ok": True,
        "track_id": track_id,
        "path": str(target.resolve()),
        "duration_s": duration,
        "duration": _fmt_duration(duration),
        "restored_at": _iso(time.time()),
    }


@router.get("/export")
def export(path: str) -> FileResponse:
    audio = _resolve_audio(path)
    return FileResponse(audio, filename=audio.name)


@router.get("/file")
def studio_file(path: str) -> FileResponse:
    """读作品目录里的图片（封面等）。只放行 data/ 下的图片，别的一律拒绝。"""
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() not in _IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="只提供图片文件")
    root = data_dir().resolve()
    try:
        p.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=400, detail="不在数据目录内") from None
    if not p.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    return FileResponse(p, filename=p.name)


@router.get("/tracks/{track_id}/bundle")
def track_bundle(track_id: str) -> FileResponse:
    """把一首歌的成品与配套文件打成一个 zip 交付。

    包含：成品音频、母带分轨、歌词、逐字时间轴、工程 brief、封面。
    没有的文件不塞空壳。
    """
    track = _track_by_id(track_id)
    audio = _resolve_audio(str(track.get("audio") or ""))
    if not audio.is_file():
        raise HTTPException(status_code=404, detail="这首歌的音频已经不在磁盘上")

    song_dir: Path | None = None
    try:
        rel = audio.resolve().relative_to((data_dir() / "songs").resolve())
        if len(rel.parts) >= 2:
            song_dir = data_dir() / "songs" / rel.parts[0]
    except ValueError:
        song_dir = None

    members: list[tuple[Path, str]] = []
    title = re.sub(r"[\\/:*?\"<>|]", "_", str(track.get("title") or "track"))[:60] or "track"

    def add(path: Path | None, name: str) -> None:
        if path is None or not path.is_file() or path.stat().st_size <= 0:
            return
        if any(name == existing for _p, existing in members):
            return
        members.append((path, name))

    add(audio, f"{title}{audio.suffix}")
    if song_dir:
        # 只带当前母带这一版的分轨，历史版本不塞进包里
        stem_dirs = [audio.parent / "stems", song_dir / "stems"]
        stem_names = {
            "vocal_stem": "人声",
            "vocal": "人声",
            "accompaniment_stem": "伴奏",
            "accompaniment": "伴奏",
            "instrumental": "伴奏",
        }
        seen: set[str] = set()
        for folder in stem_dirs:
            if not folder.is_dir():
                continue
            for stem in sorted(folder.glob("*.wav")):
                label = stem_names.get(stem.stem)
                if not label or label in seen:
                    continue
                seen.add(label)
                add(stem, f"{title} - {label}.wav")
        add(song_dir / "歌词时间轴.json", "lyrics-timing.json")
        add(song_dir / "brief.json", "brief.json")
        cover = _cover_for(song_dir)
        if cover:
            add(Path(cover), "cover" + Path(cover).suffix)
    lyrics = str(track.get("lyrics") or "").strip()
    if lyrics:
        members.append((Path("__lyrics__"), "lyrics.txt"))

    handle = tempfile.NamedTemporaryFile(prefix="af-bundle-", suffix=".zip", delete=False)
    handle.close()
    target = Path(handle.name)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path, name in members:
            if path == Path("__lyrics__"):
                bundle.writestr(name, lyrics + "\n")
                continue
            bundle.write(path, name)
        meta = {
            "title": track.get("title"),
            "duration": track.get("duration"),
            "bpm": track.get("bpm"),
            "key": track.get("key"),
            "genre": track.get("genre"),
            "created_at": track.get("created_at"),
            "files": [name for _path, name in members],
        }
        bundle.writestr("meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
    return FileResponse(target, filename=f"{title}.zip", media_type="application/zip")
