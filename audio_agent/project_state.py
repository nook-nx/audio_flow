"""歌曲项目状态机。

一首歌不是一串散落在提示词里的参数，而是一份有版本、可局部修改的项目状态：

    v1: 全部字段
    v2: 只改副歌歌词，曲风/速度/声部保持 v1 的值
    v3: 只换 render.seed，brief 不动

`patch()` 只接收这次真正要改的字段，其余字段原样保留；`locked` 里的字段
即使传了也不改。`compile_ace()` 把状态编译成 ACE-Step 节点参数，真正跑
生成时从这里取，而不是让模型重新复述一遍。
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .errors import AgentError

DEFAULT_NODES: dict[str, dict[str, Any]] = {
    "codes": {"temperature": 0.85, "lm_model": "acestep-5Hz-lm-4B"},
    "render": {
        "profile": "sft-4b-bf16",
        "steps": 50,
        "seed": 20261128,
        "guidance": 6.0,
        "shift": 3.0,
        "cover_strength": 0.7,
    },
    "review": {"asr_min": 0.55, "spectral_mud_max": 0.40, "spectral_air_min": 0.02},
    "master": {"target_lufs": -14.0, "stems": True},
}
# 模型质量参数不是创作旋钮：它们由风格预设（前端）或 profile 契约决定，
# 聊天层/LLM 不能改。预设走 apply_render_contract()，不经过这里的过滤。
LOCKED_RENDER_KEYS = frozenset({
    "profile", "steps", "guidance", "shift", "use_adg", "thinking", "batch_size",
    "cover_strength", "cover_noise_strength",
})
BRIEF_FIELDS = ("intent", "title", "lyrics", "style", "bpm", "key", "duration", "target_voice", "preset")


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _clean(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _profile_render(profile: str) -> dict[str, Any]:
    """模型质量参数只有一处来源：engine/model_profiles.json。"""
    path = Path(__file__).resolve().parents[1] / "engine" / "model_profiles.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AgentError(f"读不到模型 profile：{path}（{exc}）") from exc
    block = ((data.get("profiles") or {}).get(profile) or {}).get("render") or {}
    if not block:
        raise AgentError(f"profile {profile} 没有 render 质量参数，拒绝猜默认值")
    return block


def _active_profile_name() -> str:
    """当前唯一有效的 profile；旧项目里的 turbo 等名字已经不存在。"""
    path = Path(__file__).resolve().parents[1] / "engine" / "model_profiles.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AgentError(f"读不到模型 profile：{path}（{exc}）") from exc
    return str(data.get("active_profile") or "sft-4b-bf16")


def _normalize_nodes(nodes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """补默认值，不覆盖已有值：预设固化的参数（含旧项目）保持原样。"""
    merged = {**copy.deepcopy(DEFAULT_NODES), **(nodes or {})}
    codes = merged.setdefault("codes", {})
    if str(codes.get("lm_model") or "") != str(DEFAULT_NODES["codes"]["lm_model"]):
        codes["lm_model"] = DEFAULT_NODES["codes"]["lm_model"]
    render = merged.setdefault("render", {})
    render.setdefault("profile", DEFAULT_NODES["render"]["profile"])
    profile = str(render.get("profile") or DEFAULT_NODES["render"]["profile"])
    active = _active_profile_name()
    if profile != active:
        # turbo 等旧 profile 已从契约删除：统一落到当前唯一契约，不静默换模型名。
        profile = active
        render["profile"] = active
    contract = _profile_render(profile)
    # 没有 cover_strength 说明是"预设固化"之前的老状态：步数/CFG/shift
    # 还是 Turbo 或旧 SFT 的值，统一迁到当前契约。
    # 预设写过的状态（带 cover_strength）原样保留，风格不同值就不同。
    if "cover_strength" not in render:
        for key in ("steps", "guidance", "shift"):
            if key in contract:
                render[key] = contract[key]
    for key in ("steps", "guidance", "shift", "cover_strength", "cover_noise_strength"):
        if key not in render and key in contract:
            render[key] = contract[key]
    render.setdefault("seed", DEFAULT_NODES["render"]["seed"])
    return merged


@dataclass
class SongProjectState:
    """一份可持久化的歌曲项目状态。"""

    root: Path
    project_id: str
    version: int = 1
    brief: dict[str, Any] = field(default_factory=dict)
    nodes: dict[str, dict[str, Any]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_NODES))
    locked: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    status: str = "draft"
    audio: str = ""
    updated_at: float = field(default_factory=time.time)

    # ── 读写 ────────────────────────────────────────────────
    @property
    def state_path(self) -> Path:
        return self.root / "project" / "state.json"

    @classmethod
    def load(cls, root: str | Path, project_id: str = "") -> "SongProjectState | None":
        root = Path(root)
        raw = _read(root / "project" / "state.json")
        if not raw:
            return None
        return cls(
            root=root,
            project_id=str(raw.get("project_id") or project_id or root.name),
            version=int(raw.get("version") or 1),
            brief=dict(raw.get("brief") or {}),
            nodes=_normalize_nodes(raw.get("nodes") or {}),
            locked=[str(item) for item in (raw.get("locked") or [])],
            history=list(raw.get("history") or []),
            status=str(raw.get("status") or "draft"),
            audio=str(raw.get("audio") or ""),
            updated_at=float(raw.get("updated_at") or time.time()),
        )

    @classmethod
    def create(
        cls, root: str | Path, *, project_id: str = "",
        brief: dict[str, Any], nodes: dict[str, dict[str, Any]] | None = None,
        locked: Iterable[str] = (),
    ) -> "SongProjectState":
        root = Path(root)
        state = cls.load(root, project_id)
        clean = {key: brief[key] for key in BRIEF_FIELDS if key in brief}
        if state is None:
            state = cls(
                root=root,
                project_id=project_id or root.name,
                version=1,
                brief=clean,
                nodes=_normalize_nodes(nodes or {}),
                locked=list(locked),
                history=[{
                    "version": 1, "at": time.time(), "reason": "create",
                    "changed": sorted(clean),
                }],
            )
            state.save()
            return state
        # 同一个 song_dir 只有在字段真变了时才升版；重复 start 不制造空版本。
        # 空字符串/None 是“这次没给”，不是“把上一版擦掉”。
        changes = {
            key: value for key, value in clean.items()
            if value not in (None, "")
            and key not in state.locked
            and state.brief.get(key) != value
        }
        if changes:
            state.patch(changes, reason="create: restart")
        if nodes:
            for node, values in nodes.items():
                state.patch(values, node=node, reason="create: node defaults")
        return state

    def save(self) -> None:
        self.updated_at = time.time()
        payload = {
            "project_id": self.project_id,
            "version": self.version,
            "brief": self.brief,
            "nodes": self.nodes,
            "locked": self.locked,
            "history": self.history,
            "status": self.status,
            "audio": self.audio,
            "updated_at": self.updated_at,
        }
        _write(self.state_path, payload)
        versions = self.root / "project" / "versions"
        _write(versions / f"v{self.version}.json", payload)

    # ── 修改 ────────────────────────────────────────────────
    def patch(
        self, changes: dict[str, Any], *, reason: str = "edit",
        node: str | None = None,
    ) -> dict[str, Any]:
        """只改传入的字段，返回这一次真正落下的变化。

        `node` 为空改 brief；否则改对应节点参数。未知字段会被忽略，
        不是因为“宽松”，而是因为模型偶尔会把整个 payload 传回来——
        那不应该变成一次失败，也不应该把未知键塞进状态。
        """
        target: dict[str, Any]
        allowed: tuple[str, ...]
        prefix: str
        if node and node != "brief":
            if node not in DEFAULT_NODES:
                raise AgentError(f"没有这个 ACE 节点：{node}")
            target = self.nodes.setdefault(node, {})
            allowed = tuple(DEFAULT_NODES[node])
            prefix = node
        else:
            # `brief` 不是 nodes 里的一个键，它就是 state.brief 本身。
            # 以前只认 None，`tune node="brief"` 整条路都被判成非法节点，
            # 于是「改一句词」只能靠重开一版——一次十几分钟，人还以为它没改。
            target = self.brief
            allowed = BRIEF_FIELDS
            prefix = "brief"

        applied: dict[str, Any] = {}
        for key, value in (changes or {}).items():
            if key not in allowed:
                continue
            if node == "render" and key in LOCKED_RENDER_KEYS:
                continue
            field_key = f"{prefix}.{key}"
            if field_key in self.locked or key in self.locked:
                continue
            value = _clean(value)
            if target.get(key) == value:
                continue
            target[key] = value
            applied[key] = value
        if not applied:
            return {}

        self.version += 1
        self.history.append({
            "version": self.version,
            "at": time.time(),
            "reason": reason,
            "node": node or "brief",
            "changed": applied,
        })
        self.save()
        return applied

    def apply_render_contract(
        self, values: dict[str, Any], *, reason: str = "preset",
    ) -> dict[str, Any]:
        """预设把按风格固化的渲染参数写进 render 节点。

        这是唯一绕开 LOCKED_RENDER_KEYS 的入口：聊天层/LLM 走 `patch()`，
        永远改不了这些键；预设是用户在风格面板里选定的，属于合法来源。
        """
        allowed = ("steps", "guidance", "shift", "cover_strength", "cover_noise_strength", "seed")
        target = self.nodes.setdefault("render", {})
        applied: dict[str, Any] = {}
        for key, value in (values or {}).items():
            if key not in allowed:
                continue
            value = _clean(value)
            if target.get(key) == value:
                continue
            target[key] = value
            applied[key] = value
        if not applied:
            return {}
        self.version += 1
        self.history.append({
            "version": self.version,
            "at": time.time(),
            "reason": reason,
            "node": "render",
            "changed": applied,
        })
        self.save()
        return applied

    def lock(self, fields: Iterable[str]) -> None:
        self.locked = sorted({*self.locked, *(str(item) for item in fields)})
        self.save()

    def unlock(self, fields: Iterable[str]) -> None:
        """解禁用户撤销的设置，让这些字段重新交给 AI 编排。"""
        drop = {str(item) for item in fields}
        self.locked = [item for item in self.locked if item not in drop]
        self.save()

    def record(self, *, status: str, audio: str = "") -> None:
        self.status = status
        if audio:
            self.audio = audio
        self.save()

    # ── 编译 ────────────────────────────────────────────────
    def compile_ace(self) -> dict[str, Any]:
        """编译为真正的 ACE-Step 调用参数。其他引擎不在这里出现。"""
        brief = dict(self.brief)
        # 速度既可能写在 style 里，也可能是独立字段；编译时统一成同一个数，
        # 否则 ACE 会同时收到两个 bpm。
        style = str(brief.get("style") or "")
        bpm = brief.get("bpm")
        if bpm is not None and style:
            brief["style"] = re.sub(
                r"\b\d+\s*bpm\b", f"{int(bpm)} bpm", style, flags=re.IGNORECASE,
            )
        return {
            "engine": "ace-step-1.5",
            "route": "brief → codes → render → review → master",
            "brief": brief,
            "nodes": copy.deepcopy(self.nodes),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "version": self.version,
            "brief": copy.deepcopy(self.brief),
            "nodes": copy.deepcopy(self.nodes),
            "locked": list(self.locked),
            "history": list(self.history[-20:]),
            "status": self.status,
            "audio": self.audio,
            "compiled": self.compile_ace(),
        }
