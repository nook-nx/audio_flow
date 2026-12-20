"""Artifact & Version Manager：给每次成品留一个可追溯的版本。

为什么不能只靠循环里的 `previous_take`：
- 它只记一份、只活在内存里，循环结束就没了；
- 它只服务"回滚"，不能回答"这版是谁、从哪版改来、当时分数多少"；
- 它没有落盘索引，Electron 重启或人重新打开工程后，历史全断。

这里做最小但真实的一层：
- 按音频内容哈希去重，同一份文件重复登记不会产生两个版本；
- 每次记录写清父版本、能力、方案修订、seed、当时的综合分/咬字/音高；
- 状态只有 candidate / kept / rolled_back，回滚不删文件，只改状态；
- 索引原子写入 `data/versions/index.json`，损坏时显式报错而不是静默清空。

它不是"版本控制炫技"：评审里点名的 Artifact & Version Manager，最低要求就是
"用户听到的每一版都能被指认、比较、退回"，这层只做这件事。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


INDEX_VERSION = 1

# 同一进程里循环线程登记、HTTP 线程手动定版，两个读-改-写会互相覆盖。
# 跨进程（CLI 与后端同时开）仍靠原子替换兜底，不在这里上文件锁。
_WRITE_LOCK = threading.RLock()


class VersionStoreError(RuntimeError):
    """版本索引不可用/损坏；不静默重建，避免把历史当成不存在。"""


@dataclass
class ArtifactVersion:
    version_id: str
    audio_path: str
    sha256: str
    created_at: str
    status: str = "candidate"  # candidate | kept | rolled_back
    parent_id: str | None = None
    capability: str = ""
    iteration: int = 0
    plan_revision: int | None = None
    seed: int | None = None
    score: float | None = None
    lyric_clarity: float | None = None
    pitch_correlation: float | None = None
    duration_s: float | None = None
    reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    # 迭代版本号：只有走到最后一步（master）才分配，1 开始递增；
    # 候选（A/B/C）不进编号，kind=candidate 时 seq 保持 0。
    seq: int = 0
    kind: str = "candidate"  # candidate | iteration

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def label(self) -> str:
        return f"v{self.seq}" if self.seq else ""


def _sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _duration(path: Path) -> float | None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return round(info.frames / float(info.samplerate), 3)
    except Exception:  # noqa: BLE001 - 时长是附加信息，读不到不阻断登记
        return None


def _write_locked(method):
    """读-改-写整段加锁；只锁写路径，查询不排队。"""

    def wrapper(*args, **kwargs):
        with _WRITE_LOCK:
            return method(*args, **kwargs)

    wrapper.__name__ = method.__name__
    wrapper.__doc__ = method.__doc__
    return wrapper


class VersionStore:
    """落盘的成品版本索引。线程内使用；跨进程写靠原子替换。"""

    def __init__(self, root: str | Path = "data/versions") -> None:
        self.root = Path(root)
        self.index_path = self.root / "index.json"
        self.root.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"version": INDEX_VERSION, "items": [], "current_version_id": None}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VersionStoreError(
                f"版本索引读不了：{self.index_path}（{type(exc).__name__}: {exc}）。"
                "不自动重建——那会把已有历史当成不存在。"
            ) from exc
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise VersionStoreError(f"版本索引结构不对：{self.index_path}")
        return data

    def _save(self, data: dict[str, Any]) -> None:
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(
            prefix=".index-", suffix=".json", dir=str(self.root)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.index_path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def list(self, limit: int | None = None) -> list[ArtifactVersion]:
        items = [ArtifactVersion(**row) for row in self._load()["items"]]
        items.sort(key=lambda v: v.created_at, reverse=True)
        return items[:limit] if limit else items

    def get(self, version_id: str) -> ArtifactVersion | None:
        for item in self.list():
            if item.version_id == version_id:
                return item
        return None

    def current(self) -> ArtifactVersion | None:
        """当前成品版本；没有 kept 过任何一版时返回 None。"""
        data = self._load()
        version_id = data.get("current_version_id")
        return self.get(str(version_id)) if version_id else None

    @_write_locked
    def record(
        self,
        audio_path: str | Path,
        *,
        parent_id: str | None = None,
        capability: str = "",
        iteration: int = 0,
        plan_revision: int | None = None,
        seed: int | None = None,
        score: float | None = None,
        lyric_clarity: float | None = None,
        pitch_correlation: float | None = None,
        status: str = "candidate",
        reason: str = "",
        meta: dict[str, Any] | None = None,
        kind: str = "candidate",
    ) -> ArtifactVersion:
        path = Path(audio_path)
        if not path.is_file():
            raise VersionStoreError(f"要登记的成品不存在：{path}")
        digest = _sha256(path)
        data = self._load()
        # 内容相同就是同一版：路径可能被母带覆盖、也可能被复制到别处。
        for row in data["items"]:
            if row.get("sha256") == digest:
                if status == "kept" and row.get("status") != "kept":
                    row["status"] = "kept"
                    row["reason"] = reason or row.get("reason", "")
                    data["current_version_id"] = row["version_id"]
                    self._save(data)
                return ArtifactVersion(**row)

        # 只有"确认落库"（kept）的迭代版本吃编号：v1、v2…
        # 待确认的成品先以 candidate 记着，编号等用户点头再发，免得库里
        # 出现一堆没人认领的 vN，序号还一路乱跳。
        seq = 0
        if kind == "iteration" and status == "kept":
            seq = 1 + max(
                (int(row.get("seq") or 0) for row in data["items"] if row.get("kind") == "iteration"),
                default=0,
            )

        version = ArtifactVersion(
            version_id="v" + uuid.uuid4().hex[:12],
            audio_path=str(path.resolve()),
            sha256=digest,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            status=status,
            parent_id=parent_id,
            capability=capability,
            iteration=int(iteration),
            plan_revision=plan_revision,
            seed=seed,
            score=None if score is None else round(float(score), 4),
            lyric_clarity=None if lyric_clarity is None else round(float(lyric_clarity), 4),
            pitch_correlation=(
                None if pitch_correlation is None else round(float(pitch_correlation), 4)
            ),
            duration_s=_duration(path),
            reason=reason,
            meta=dict(meta or {}),
            seq=seq,
            kind=kind,
        )
        data["items"].append(version.as_dict())
        if status == "kept":
            data["current_version_id"] = version.version_id
        self._save(data)
        return version

    @_write_locked
    def mark(
        self,
        version_id: str,
        status: str,
        *,
        score: float | None = None,
        lyric_clarity: float | None = None,
        pitch_correlation: float | None = None,
        reason: str = "",
    ) -> ArtifactVersion:
        if status not in {"candidate", "kept", "rolled_back"}:
            raise VersionStoreError(f"未知版本状态：{status!r}")
        data = self._load()
        for row in data["items"]:
            if row.get("version_id") != version_id:
                continue
            row["status"] = status
            if score is not None:
                row["score"] = round(float(score), 4)
            if lyric_clarity is not None:
                row["lyric_clarity"] = round(float(lyric_clarity), 4)
            if pitch_correlation is not None:
                row["pitch_correlation"] = round(float(pitch_correlation), 4)
            if reason:
                row["reason"] = reason
            if status == "kept":
                # 确认这一刻才发号：库里的 vN 就是人认过的版本，一个不缺一个不虚。
                if not int(row.get("seq") or 0):
                    row["seq"] = 1 + max(
                        (int(item.get("seq") or 0) for item in data["items"]),
                        default=0,
                    )
                data["current_version_id"] = version_id
            elif status == "rolled_back" and data.get("current_version_id") == version_id:
                # 调用方负责把 current 指回被恢复的版本；这里只保证不会留下
                # 一个"当前版本是被回滚掉的"这种自相矛盾的索引。
                data["current_version_id"] = None
            self._save(data)
            return ArtifactVersion(**row)
        raise VersionStoreError(f"版本不存在：{version_id}")

    def compare(self, first_id: str, second_id: str) -> dict[str, Any]:
        """两版的可比字段；只报事实，不在这里判"哪版更好"。"""
        first = self.get(first_id)
        second = self.get(second_id)
        if first is None or second is None:
            raise VersionStoreError("对比的两版必须都存在")
        return {
            "first": first.as_dict(),
            "second": second.as_dict(),
            "delta": {
                "score": _delta(first.score, second.score),
                "lyric_clarity": _delta(first.lyric_clarity, second.lyric_clarity),
                "pitch_correlation": _delta(
                    first.pitch_correlation, second.pitch_correlation
                ),
            },
        }


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(b) - float(a), 4)


def main(argv: list[str] | None = None) -> int:
    """最小 CLI：`python -m audio_agent.artifact_versions list|show|compare`。"""
    import argparse

    parser = argparse.ArgumentParser(description="AudioFlow 成品版本索引")
    parser.add_argument("--root", default="data/versions")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--limit", type=int, default=20)
    p_show = sub.add_parser("show")
    p_show.add_argument("version_id")
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("first")
    p_cmp.add_argument("second")
    sub.add_parser("current")
    args = parser.parse_args(argv)
    store = VersionStore(args.root)

    if args.cmd == "list":
        rows = store.list(args.limit)
        current = store.current()
        current_id = current.version_id if current else None
        print(f"{'version':<14} {'status':<12} {'score':<8} {'asr':<8} {'duration':<9} audio")
        for v in rows:
            mark = "*" if v.version_id == current_id else " "
            print(
                f"{mark}{v.version_id:<13} {v.status:<12} "
                f"{'' if v.score is None else f'{v.score:.3f}':<8} "
                f"{'' if v.lyric_clarity is None else f'{v.lyric_clarity:.3f}':<8} "
                f"{'' if v.duration_s is None else f'{v.duration_s:.1f}':<9} {v.audio_path}"
            )
        return 0
    if args.cmd == "current":
        v = store.current()
        if v is None:
            print("还没有 kept 的成品版本")
            return 1
        print(json.dumps(v.as_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "show":
        v = store.get(args.version_id)
        if v is None:
            print(f"版本不存在：{args.version_id}")
            return 1
        print(json.dumps(v.as_dict(), ensure_ascii=False, indent=2))
        return 0
    print(json.dumps(store.compare(args.first, args.second), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
