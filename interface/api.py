"""AudioFlow 桌面端 HTTP 入口。

挂四类路由：
    /api/health、/api/settings*、/api/song/confirm、/api/audio  本文件
    /api/core/*      v2 内核：工程/歌曲/对话/单通道队列/事件流（interface.core_api）
    /api/studio/*    /api/voice/*  /api/albums/*  /api/stems/*  其它数据面

老的「自然语言 → 强制 JSON 意图门控 → agent_chat」那一套（/api/chat、
/api/chat/history、/api/chat/note、/api/profile、/api/project/current、
/api/song/status、/api/settings/chat-provider）已经随旧聊天页一起删掉，
现在只有 /api/core/* 一条创作链路。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from audio_agent.config import deepseek_config, env_file, load_dotenv
from audio_agent.errors import AgentError
from audio_agent.paths import data_dir

# 任何别的事情之前先把子进程静默化：引擎、ffmpeg、ASR 都不该弹控制台窗口。
from interface import _silent

_silent.install()
from interface import studio as studio_api
from interface import voice as voice_api
from interface import albums as albums_api
from interface import stems as stems_api

app = FastAPI(title="AudioFlow Agent API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff"}


def _watch_parent_process() -> None:
    """桌面壳没了就退出，别留下一个占内存的孤儿后端。"""
    raw = os.environ.get("AUDIOFLOW_PARENT_PID")
    if not raw:
        return
    try:
        parent = int(raw)
    except ValueError:
        return

    def loop() -> None:
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(0x00100000, False, parent)
            if not handle:
                return
            while True:
                if kernel32.WaitForSingleObject(handle, 3000) == 0:
                    os._exit(0)
        else:
            while True:
                time.sleep(3)
                try:
                    os.kill(parent, 0)
                except ProcessLookupError:
                    os._exit(0)
                except PermissionError:
                    pass

    threading.Thread(target=loop, daemon=True, name="parent-watch").start()


_watch_parent_process()


class DeepSeekKey(BaseModel):
    api_key: str = Field(..., min_length=8, max_length=256)


def _audio_roots() -> list[Path]:
    raw = os.environ.get("AUDIOFLOW_AUDIO_ROOTS", "")
    extra = [Path(item.strip()) for item in raw.split(",") if item.strip()]
    roots = [
        data_dir(),
        _PROJECT_ROOT / "data",
        *extra,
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


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "AudioFlow Agent API", "version": "1.0.0"}


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    cfg = deepseek_config(required=False)
    path = env_file()
    chat = {
        "configured": cfg is not None,
        "key_hint": cfg.masked_key() if cfg is not None else None,
        "model": cfg.model if cfg is not None else None,
        "base_url": cfg.base_url if cfg is not None else None,
    }
    return {
        # chat 是通用叫法；deepseek 保留给旧前端/脚本，内容一致。
        "chat": chat,
        "deepseek": chat,
        "env_file": str(path),
        "env_file_exists": path.is_file(),
        "data_dir": str(data_dir()),
    }


@app.post("/api/settings/deepseek")
def set_deepseek_key(payload: DeepSeekKey) -> dict[str, Any]:
    key = payload.api_key.strip()
    if any(ch.isspace() for ch in key):
        raise HTTPException(status_code=400, detail="密钥里不能有空格或换行")
    if not key.isascii():
        raise HTTPException(status_code=400, detail="密钥必须是 ASCII 字符")

    path = env_file()
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    replaced = False
    for index, raw in enumerate(lines):
        if raw.strip().startswith("DEEPSEEK_API_KEY"):
            lines[index] = f"DEEPSEEK_API_KEY={key}"
            replaced = True
            break
    if not replaced:
        lines.append(f"DEEPSEEK_API_KEY={key}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"写不进 {path}：{exc}") from exc

    os.environ["DEEPSEEK_API_KEY"] = key
    load_dotenv()
    return {"configured": True, "env_file": str(path), "restart_needed": False}


@app.post("/api/settings/deepseek/test")
def test_deepseek() -> dict[str, Any]:
    import urllib.error
    import urllib.request

    cfg = deepseek_config(required=False)
    if cfg is None:
        raise HTTPException(status_code=400, detail="还没配 key：先填进上面的输入框")
    body = json.dumps({
        "model": cfg.model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": False,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{cfg.base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key}",
        },
        method="POST",
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
        return {"ok": True, "latency_ms": int((time.time() - started) * 1000), "model": cfg.model}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        raise HTTPException(status_code=502, detail=f"HTTP {exc.code}：{detail}") from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc


def _confirm_song(song_id: str, version_id: str, audio: str) -> dict[str, Any]:
    """人点头这一版才入库：母带跑完只挂一个待确认，这里写 kept（发 vN 编号）。"""
    from audio_agent.artifact_versions import VersionStore

    root = data_dir() / "songs"
    sid = str(song_id or "").strip()
    if not sid and audio:
        # 后期工作台只传了音频：从 data/songs/<sid>/... 路径里认出是哪首。
        try:
            rel = Path(audio).expanduser().resolve().relative_to(root.resolve())
            if len(rel.parts) >= 2:
                sid = rel.parts[0]
        except (ValueError, OSError):
            sid = ""
    if not sid and root.is_dir():
        # 还是认不出：挑磁盘上最新、且已经有版本索引的那首。
        indexed = [
            p for p in root.iterdir()
            if p.is_dir() and not p.name.startswith("_") and (p / "versions" / "index.json").is_file()
        ]
        indexed.sort(key=lambda p: (p / "versions" / "index.json").stat().st_mtime, reverse=True)
        sid = indexed[0].name if indexed else ""
    if not sid:
        raise AgentError("还没有工程，没什么可确认的。")
    if not (root / sid / "versions" / "index.json").is_file():
        # 还没有版本索引（没跑过母带）：别为了查一次就凭空造一个 versions/ 目录。
        return {"ok": False, "error": "nothing",
                "message": "这一版不在待确认里，可能已经入库了。"}

    store = VersionStore(root / sid / "versions")
    items = store.list(limit=None)
    target = store.get(version_id) if version_id else None
    if target is None and audio:
        # 认文件不认"最新"：卡片点的是哪一版，就落哪一版。
        want = str(Path(audio).expanduser().resolve()).lower()
        for row in items:
            if str(Path(str(row.audio_path)).resolve()).lower() == want:
                target = row
                break
    if target is None and not version_id and not audio:
        pending = [
            v for v in items
            if getattr(v, "kind", "") == "iteration" and str(v.status) != "kept"
        ]
        pending.sort(key=lambda v: v.created_at)
        target = pending[-1] if pending else None
    if target is None:
        return {"ok": False, "error": "nothing",
                "message": "这一版不在待确认里，可能已经入库了。"}
    if str(target.status) == "kept":
        return {"ok": False, "error": "already", "version_id": target.version_id,
                "label": target.label,
                "message": f"{target.label or '这一版'}已经在库里了。"}
    kept = store.mark(target.version_id, "kept", reason="用户确认入库")
    return {
        "ok": True, "song_id": sid,
        "version_id": kept.version_id, "seq": kept.seq,
        "label": kept.label, "audio": kept.audio_path,
        "message": f"已入库 {kept.label or '这一版'}。",
    }


@app.post("/api/song/confirm")
def song_confirm(
    payload: dict[str, Any] | None = Body(default=None),
    project_id: str = "",
    version_id: str = "",
    audio: str = "",
    title: str = "",
) -> dict[str, Any]:
    """人点头这一版才入库：母带跑完只算待确认。

    前端发 JSON body，也兼容旧式 query 参数——两条路都收，
    否则 body 里的 audio 被丢掉，就只能靠“最新一版”猜，经常猜空。
    """
    body = payload or {}
    project_id = str(body.get("project_id") or project_id or "")
    version_id = str(body.get("version_id") or version_id or "")
    audio = str(body.get("audio") or audio or "")
    title = str(body.get("title") or title or "")
    try:
        result = _confirm_song(project_id, version_id, audio)
    except Exception as exc:  # noqa: BLE001 - 回给前端一句能看的话
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # 版本标记 kept 只是工程内的账；曲库是另一本账，这里同步记一笔，
    # 否则「确认」和「曲库里有什么」永远对不上。
    if isinstance(result, dict) and result.get("ok") and result.get("audio"):
        try:
            studio_api.library_confirm(
                str(result["audio"]),
                song_id=str(result.get("song_id") or project_id or ""),
                version_id=str(result.get("version_id") or ""),
                label=str(result.get("label") or ""),
                title=title,
            )
            result["library"] = True
        except OSError:
            result["library"] = False
    elif isinstance(result, dict) and result.get("error") == "nothing" and audio:
        # 人是拿着这份音频点的：老作品可能压根没进版本索引，
        # 不能因为索引里查不到就不让入库。指了哪份就收哪份。
        saved = studio_api.library_confirm(audio, song_id=project_id, title=title)
        if saved.get("ok"):
            result = {
                "ok": True,
                "audio": saved["audio"],
                "version_id": "",
                "label": "",
                "library": True,
                "message": "已收进曲库。",
            }
    return result


@app.get("/api/audio")
def get_audio(path: str) -> FileResponse:
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() not in _AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的音频格式：{p.suffix}")
    if not any(_under(p, root) for root in _audio_roots()):
        raise HTTPException(
            status_code=400,
            detail=f"音频路径不在允许目录内。允许：{[str(r) for r in _audio_roots()]}",
        )
    if not p.is_file():
        raise HTTPException(status_code=404, detail=f"音频文件不存在：{p}")
    return FileResponse(p, filename=p.name)


# 工作室数据面：作品库、预设、版本、硬件、真实波形。放在 SPA 兜底之前，
# 否则 /api/studio/* 会被当成前端路由吃掉。
app.include_router(studio_api.router)
# 音色替换（RVC）：音色库、引擎探测、转换任务。
app.include_router(voice_api.router)
# 专辑制作：曲序、留白、响度、导出。
app.include_router(albums_api.router)
# 后期分轨：demucs 拆人声 / 伴奏，给「多轨对比」用。
app.include_router(stems_api.router)
# v2 内核：工程/歌曲/单通道队列/事件流。
from interface import core_api as core_api  # noqa: E402  （放在末尾：它只依赖 core 包）
app.include_router(core_api.router)


_WEB_DIST = _PROJECT_ROOT / "desktop" / "dist"


def _dist_file(relative: str) -> Path | None:
    if not _WEB_DIST.is_dir():
        return None
    root = _WEB_DIST.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        return None
    return target if target.is_file() else None


@app.get("/{full_path:path}", include_in_schema=False)
async def spa_shell(full_path: str) -> FileResponse:
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail=f"没有这个接口：/{full_path}")
    direct = _dist_file(full_path)
    if direct is not None:
        return FileResponse(direct)
    index = _dist_file("index.html")
    if index is None:
        raise HTTPException(
            status_code=503,
            detail="前端还没构建：cd desktop && npm run build",
        )
    return FileResponse(index)