"""索引层：一个工程多首歌。

data/ 下的布局：
    projects/<pid>/project.json   工程（本模块写）
    songs/<sid>/                  一首歌的全部产物（引擎写 nodes.json / render / master）
    state/audioflow.db            对话消息库
    chats/backups/                老聊天文件迁移后的存档
    trash/                        删除的工程 / 歌目录（可清空）
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .db import MAX_KEPT, ChatDB
from .domain import Project, Song, new_id


class Store:
    def __init__(self, data_root: str | Path) -> None:
        self.root = Path(data_root)
        self.projects_dir = self.root / "projects"
        self.songs_dir = self.root / "songs"
        self._lock = threading.RLock()
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.songs_dir.mkdir(parents=True, exist_ok=True)
        self.chat_db = ChatDB(self.root / "state" / "audioflow.db")
        self._migrate_chat_files()

    # ── 基础读写 ──────────────────────────────────────────
    @staticmethod
    def read_json(path: Path, default: Any = None) -> Any:
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:
            return default

    @staticmethod
    def write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temp, path)

    # ── 工程 ──────────────────────────────────────────────
    def project_path(self, pid: str) -> Path:
        return self.projects_dir / pid / "project.json"

    def create_project(self, title: str = "", pid: str | None = None) -> Project:
        with self._lock:
            project = Project(id=pid or new_id("p"), title=title or "未命名工程")
            self.write_json(self.project_path(project.id), project.to_dict())
            return project

    def get_project(self, pid: str) -> Project | None:
        row = self.read_json(self.project_path(pid))
        return Project.from_dict(row) if row else None

    def save_project(self, project: Project) -> None:
        with self._lock:
            self.write_json(self.project_path(project.id), project.to_dict())

    def set_focus(self, pid: str, sid: str) -> None:
        """会话焦点：下一句“这首/它”指的就是它。

        单一真相：focus_song 是焦点指针，current_song 只是它的派生镜像，
        两处永远写成同一首，避免顶栏/侧栏/右栏/core 各指一首。
        """
        with self._lock:
            project = self.get_project(pid)
            if project is None or sid not in project.songs:
                return
            project.focus_song = sid
            project.current_song = sid
            self.save_project(project)

    def focus_song_id(self, pid: str) -> str:
        """当前焦点：focus_song 为准，退回 current_song（派生镜像）。"""
        project = self.get_project(pid)
        if project is None:
            return ""
        if project.focus_song and project.focus_song in project.songs:
            return project.focus_song
        if project.current_song and project.current_song in project.songs:
            return project.current_song
        return ""

    def set_pending(self, pid: str, pending: dict[str, Any]) -> None:
        """记住“我在等用户回答什么”，下一句才能接上。"""
        with self._lock:
            project = self.get_project(pid)
            if project is None:
                return
            project.pending = dict(pending or {})
            project.pending_at = time.time()
            self.save_project(project)

    def clear_focus(self, pid: str) -> None:
        with self._lock:
            project = self.get_project(pid)
            if project is None or not project.focus_song:
                return
            project.focus_song = ""
            self.save_project(project)

    def clear_pending(self, pid: str) -> None:
        with self._lock:
            project = self.get_project(pid)
            if project is None or not project.pending:
                return
            project.pending = {}
            project.pending_at = 0.0
            self.save_project(project)

    # ── 创作对齐进度：一条想法聊到第几轮（决定这轮能不能把「出歌」摆出来） ──
    def _align_path(self, pid: str) -> Path:
        return self.projects_dir / pid / "align.json"

    def get_align(self, pid: str) -> dict[str, Any]:
        row = self.read_json(self._align_path(pid), {})
        return row if isinstance(row, dict) else {}

    def set_align(self, pid: str, data: dict[str, Any]) -> None:
        with self._lock:
            if not (self.projects_dir / pid).is_dir():
                return
            self.write_json(self._align_path(pid), dict(data or {}))

    def clear_align(self, pid: str) -> None:
        with self._lock:
            try:
                self._align_path(pid).unlink(missing_ok=True)
            except OSError:
                pass

    def set_last(self, pid: str, action: str, params: dict[str, Any]) -> None:
        with self._lock:
            project = self.get_project(pid)
            if project is None:
                return
            project.last_action = action
            project.last_params = dict(params or {})
            self.save_project(project)

    def list_projects(self) -> list[Project]:
        rows: list[Project] = []
        if not self.projects_dir.exists():
            return rows
        for folder in self.projects_dir.iterdir():
            if not folder.is_dir():
                continue
            # 删除走的是移动到 _deleted-*：它们还带着 project.json，不能被再列出来。
            if folder.name.startswith("_"):
                continue
            project = self.get_project(folder.name)
            if project:
                rows.append(project)
        # 探针/未命名这类工程排到最后：它们会不断被脚本造出来，
        # 按时间倒序就会一直霸占第一位，聊天默认进去写的东西全记进探针。
        probe = re.compile(r"探针|未命名|test|probe|回归", re.I)
        rows.sort(key=lambda item: (bool(probe.search(item.title or "")), -item.created_at))
        return rows

    def delete_project(self, pid: str) -> bool:
        folder = self.projects_dir / pid
        if not folder.exists():
            return False
        with self._lock:
            project = self.get_project(pid)
            song_ids = list(project.songs) if project else []
        # 歌目录是真正占盘的那份（render 里的 wav）；删工程时一并移进回收站，
        # 不是硬删——误删了还能从 data/trash 里捞回来，占用也能靠「清空回收站」释放。
        trash = self.root / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        for sid in [*song_ids, pid]:
            song_dir = self.songs_dir / sid
            if not song_dir.exists():
                continue
            target = trash / f"{sid}-{stamp}"
            try:
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.move(str(song_dir), str(target))
            except OSError:
                shutil.rmtree(song_dir, ignore_errors=True)
        shutil.move(str(folder), str(trash / f"{pid}-{stamp}"))
        self.chat_db.clear(pid)
        return True

    # ── 歌 ───────────────────────────────────────────────
    def song_dir(self, sid: str) -> Path:
        return self.songs_dir / sid

    def song_meta_path(self, sid: str) -> Path:
        return self.song_dir(sid) / "song.json"

    def create_song(self, project_id: str, title: str = "", sid: str | None = None) -> Song:
        with self._lock:
            song = Song(id=sid or new_id("s"), project_id=project_id, title=title or "未命名")
            self.song_dir(song.id).mkdir(parents=True, exist_ok=True)
            self.write_json(self.song_meta_path(song.id), song.to_dict())
            project = self.get_project(project_id)
            if project is None:
                project = self.create_project(title or "未命名工程", pid=project_id)
            if song.id not in project.songs:
                project.songs.append(song.id)
            project.current_song = song.id
            self.save_project(project)
            return song

    def get_song(self, sid: str) -> Song | None:
        row = self.read_json(self.song_meta_path(sid))
        if row:
            return Song.from_dict(row)
        # 老工程没有 song.json：按目录反推一首，方便迁移期直接读。
        folder = self.song_dir(sid)
        if not folder.exists():
            return None
        return Song(id=sid, project_id="", title=self.song_title(sid))

    def save_song(self, song: Song) -> None:
        self.write_json(self.song_meta_path(song.id), song.to_dict())

    def song_title(self, sid: str) -> str:
        nodes = self.read_json(self.song_dir(sid) / "nodes.json", {}) or {}
        brief = self.read_json(self.song_dir(sid) / "brief.json", {}) or {}
        params = (nodes.get("nodes") or {}).get("brief", {}).get("params") or {}
        # brief.title 才是歌名；nodes.params.title 可能被风格词（如“民谣”）占用，靠后兜底。
        return str(brief.get("title") or params.get("title") or "")

    def song_nodes(self, sid: str) -> dict[str, str]:
        row = self.read_json(self.song_dir(sid) / "nodes.json", {}) or {}
        nodes = row.get("nodes") or {}
        return {name: str((value or {}).get("status") or "") for name, value in nodes.items()}

    def song_state(self, sid: str) -> dict[str, Any]:
        """给界面用的一首歌的实况：节点状态 + 当前成品 + 版本数。"""
        folder = self.song_dir(sid)
        nodes = self.song_nodes(sid)
        meta = self.get_song(sid)
        row = self.read_json(folder / "nodes.json", {}) or {}
        brief = self.read_json(folder / "brief.json", {}) or {}
        if not isinstance(brief, dict):
            brief = {}
        master_out = str(((row.get("nodes") or {}).get("master") or {}).get("output") or "")
        renders = sorted(
            [item.name for item in (folder / "render").glob("*.wav")],
            key=lambda name: (folder / "render" / name).stat().st_mtime,
            reverse=True,
        ) if (folder / "render").exists() else []
        return {
            "id": sid,
            "project_id": meta.project_id if meta else "",
            "title": (meta.title if meta and meta.title else self.song_title(sid)),
            "nodes": nodes,
            "audio": master_out,
            "render": str(folder / "render" / renders[0]) if renders else "",
            "versions": len(renders),
            "updated_at": (folder / "nodes.json").stat().st_mtime if (folder / "nodes.json").exists() else 0,
            # 主舞台要展示的设定与词稿：从 brief.json 现读，词改完/出完这一版界面就能看到。
            "lyrics": str(brief.get("lyrics") or ""),
            "style": str(brief.get("style") or ""),
            "bpm": brief.get("bpm") or None,
            "duration": brief.get("duration") or None,
            "target_voice": str(brief.get("target_voice") or ""),
            "intent": str(brief.get("intent") or ""),
        }

    # ── 对话记录（落 SQLite，不跟工程目录走） ─────────────
    def chat_path(self, pid: str) -> Path:
        """只给迁移用：现在的消息在 data/state/audioflow.db。"""
        return self.projects_dir / pid / "chat.json"

    def messages(self, pid: str) -> list[dict[str, Any]]:
        return self.chat_db.messages(pid)

    def append_message(self, pid: str, role: str, text: str, **extra: Any) -> dict[str, Any]:
        row = {"role": role, "text": text, "at": time.time(), **extra}
        with self._lock:
            self.chat_db.append(pid, row)
        return row

    def write_messages(self, pid: str, rows: list[dict[str, Any]]) -> None:
        """整段替换：只给一次性回填用，正常追加走 append_message。"""
        with self._lock:
            self.chat_db.clear(pid)
            self.chat_db.insert_many(pid, rows[-MAX_KEPT:])

    def clear_messages(self, pid: str) -> int:
        with self._lock:
            return self.chat_db.clear(pid)

    def _migrate_chat_files(self) -> None:
        """把老的 chat.json 迁进库；文件留证据后挪走，不留在工程目录里。"""
        backups = self.root / "chats" / "backups" / "legacy"
        for folder in self.projects_dir.iterdir():
            if not folder.is_dir():
                continue
            path = folder / "chat.json"
            if not path.exists():
                continue
            rows = self.read_json(path, []) or []
            if isinstance(rows, list) and rows and not self.chat_db.messages(folder.name):
                clean = [row for row in rows if isinstance(row, dict) and row.get("text")]
                if clean:
                    self.chat_db.insert_many(folder.name, clean[-MAX_KEPT:])
            try:
                path.replace(path.with_name(f"{path.name}.bak-v3"))
            except OSError:
                pass
        # 老 web / 旧 agent 的全局聊天：工程还在的并进库，工程没了的只归档文件，
        # 不往库里塞看不见的孤儿消息。
        legacy_files = [self.root / "chat.json"] + sorted((self.root / "chats").glob("*.json"))
        for path in legacy_files:
            if not path.exists():
                continue
            pid = path.parent.name == "chats" and path.stem or "default"
            rows = self.read_json(path, []) or []
            has_project = bool(self.get_project(pid))
            if has_project and isinstance(rows, list) and rows and not self.chat_db.messages(pid):
                clean = []
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    text = str(row.get("text") or row.get("content") or "")
                    if not text:
                        continue
                    clean.append({"role": row.get("role") or "assistant", "text": text,
                                  "at": float(row.get("at") or 0)})
                if clean:
                    self.chat_db.insert_many(pid, clean[-MAX_KEPT:])
            try:
                backups.mkdir(parents=True, exist_ok=True)
                path.replace(backups / path.name)
            except OSError:
                pass

    # ── 迁移：老数据一个 song 一个工程 ─────────────────────
    def migrate(self) -> list[Project]:
        """给每个还没有 song.json 的老目录补一首歌 + 一个工程。可重复执行。"""
        created: list[Project] = []
        with self._lock:
            for folder in sorted(self.songs_dir.iterdir()):
                if not folder.is_dir() or folder.name.startswith("_"):
                    continue
                sid = folder.name
                meta = self.read_json(self.song_meta_path(sid))
                if meta:
                    continue
                # 空壳目录（点过“新建”但没开工）不迁：没有 brief 也没有节点，只是一层文件夹。
                if not (folder / "brief.json").exists() and not (folder / "nodes.json").exists():
                    continue
                title = self.song_title(sid) or sid[:6]
                project_id = new_id("p")
                song = Song(id=sid, project_id=project_id, title=title,
                            created_at=folder.stat().st_ctime)
                self.write_json(self.song_meta_path(sid), song.to_dict())
                project = Project(id=project_id, title=title,
                                  created_at=folder.stat().st_ctime,
                                  songs=[sid], current_song=sid)
                self.write_json(self.project_path(project_id), project.to_dict())
                created.append(project)
        return created
