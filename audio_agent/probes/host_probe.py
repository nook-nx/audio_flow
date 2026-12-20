"""宿主环境与硬件感知：Agent 自己查"这台机器到底能干什么"。

用户铁律：不能拿当前 Python 解释器的能力代表整台机器。
旧项目的 XPU 环境能渲染，新项目的解释器没有 xpu 版 torch——
硬件是同一块卡，差别只在解释器。这里跨解释器探测，并把已落盘的
模型/引擎当作可自主挂载的资产发现出来。

探测内容：
- 物理 GPU（ Windows CIM / Linux sysfs，真实硬件名）
- 每个候选 Python 解释器的 torch 后端（xpu/cuda）、显存、设备名
- 磁盘上已下载的模型目录与可调用渲染脚本（已就绪资产）

全部是真实检查；探测不到就是探测不到，不假设、不伪造。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 一个项目里可能有多套环境：主环境、XPU/ROCm 专用环境共存是常态，
# 只认 `.venv` 会把真正装了 torch-xpu 的那套漏掉。
_VENV_DIRS = (".venv", "venv", "venv_xpu", "venv_cuda", "venv_rocm")
# 模型目录的两种叫法：ACE-Step 上游用 checkpoints，旧包装用 models。
_MODEL_DIRS = ("models", "checkpoints")

# 在目标解释器里执行的探测代码：只输出 JSON，一行，便于解析。
_PROBE_CODE = r"""
import json, sys
out = {"python": sys.executable, "backend": "cpu", "torch": None,
       "device_name": None, "free_gb": 0.0, "total_gb": 0.0, "error": None}
try:
    import torch
    out["torch"] = torch.__version__
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        free, total = torch.xpu.mem_get_info()
        out.update(backend="xpu", device_name=torch.xpu.get_device_name(0),
                   free_gb=round(free / 2**30, 2), total_gb=round(total / 2**30, 2))
    elif torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out.update(backend="cuda", device_name=torch.cuda.get_device_name(0),
                   free_gb=round(free / 2**30, 2), total_gb=round(total / 2**30, 2))
except Exception as exc:
    out["error"] = f"{type(exc).__name__}: {exc}"
print("AUDIOFLOW_PROBE=" + json.dumps(out, ensure_ascii=False))
"""


@dataclass(frozen=True)
class Accelerator:
    """某个解释器实际可用的加速后端。"""

    python: str
    backend: str  # xpu / cuda / cpu
    torch_version: str | None
    device_name: str | None
    free_gb: float
    total_gb: float
    error: str | None = None

    @property
    def usable(self) -> bool:
        return self.backend in ("xpu", "cuda") and self.free_gb > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "python": self.python, "backend": self.backend,
            "torch": self.torch_version, "device": self.device_name,
            "free_gb": self.free_gb, "total_gb": self.total_gb,
            "usable": self.usable, "error": self.error,
        }


@dataclass(frozen=True)
class EngineAsset:
    """磁盘上已经就绪的模型或渲染脚本——Agent 可以直接拿来用。"""

    kind: str  # model / script / runtime
    name: str
    path: str
    size_gb: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "name": self.name,
            "path": self.path, "size_gb": round(self.size_gb, 2),
        }


def _dir_size_gb(path: Path) -> float:
    total = 0
    try:
        for p in path.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    except OSError:
        return 0.0
    return total / (1 << 30)


@dataclass
class HostProfile:
    gpu_names: list[str] = field(default_factory=list)
    accelerators: list[Accelerator] = field(default_factory=list)
    assets: list[EngineAsset] = field(default_factory=list)
    searched_pythons: list[str] = field(default_factory=list)
    searched_roots: list[str] = field(default_factory=list)

    @property
    def best_accelerator(self) -> Accelerator | None:
        usable = [a for a in self.accelerators if a.usable]
        return max(usable, key=lambda a: a.free_gb) if usable else None

    @property
    def free_vram_gb(self) -> float:
        best = self.best_accelerator
        return best.free_gb if best else 0.0

    @property
    def render_python(self) -> Accelerator | None:
        """谁来跑渲染：有显卡用显卡，没显卡用能 import torch 的 CPU 解释器。

        不能沿用"没有加速后端就当作没有引擎"：ACE-Step 在 CPU 上慢，但能出声；
        把"慢"说成"没有"，等于替用户把唯一一条路掐掉。
        """
        best = self.best_accelerator
        if best is not None:
            return best
        cpu = [a for a in self.accelerators if a.backend == "cpu" and not a.error]
        return cpu[0] if cpu else None

    @property
    def engine_root(self) -> Path | None:
        """已发现渲染脚本所属的引擎根目录（脚本在 <root>/scripts/ 下）。"""
        scripts = [a for a in self.assets if a.kind == "script"]
        return Path(scripts[0].path).parents[1] if scripts else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "gpu_names": self.gpu_names,
            "accelerators": [a.as_dict() for a in self.accelerators],
            "assets": [a.as_dict() for a in self.assets],
            "searched_pythons": self.searched_pythons,
            "searched_roots": self.searched_roots,
            "best_free_vram_gb": round(self.free_vram_gb, 2),
        }


def _physical_gpus() -> list[str]:
    """真实硬件，不依赖 torch。"""
    names: list[str] = []
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | "
                 "Select-Object -ExpandProperty Name"],
                capture_output=True, text=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if out.returncode == 0:
                names = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        except Exception:
            pass
    if not names:
        for root in (Path("/sys/class/drm"),):
            if root.exists():
                for card in sorted(root.glob("card*/device/vendor")):
                    try:
                        names.append(card.read_text(encoding="ascii").strip())
                    except OSError:
                        continue
    return names


def _venv_python(project: Path) -> Path | None:
    """项目里任意一套可用解释器（按约定顺序取第一套存在的）。"""
    for name in _VENV_DIRS:
        base = project / name
        for rel in (("Scripts", "python.exe"), ("bin", "python")):
            exe = base.joinpath(*rel)
            if exe.exists():
                return exe
    return None


def _engine_roots() -> list[Path]:
    """引擎根：项目自带的 `engine/`，以及环境变量显式追加的目录。"""
    roots: list[Path] = []
    builtin = PROJECT_ROOT / "engine"
    if builtin.is_dir():
        roots.append(builtin)
    for raw in os.environ.get("AUDIOFLOW_ENGINE_ROOTS", "").split(os.pathsep):
        path = Path(raw.strip()) if raw.strip() else None
        if path and path.is_dir() and path not in roots:
            roots.append(path)
    return roots


def _candidate_pythons(extra: list[str] | None = None) -> tuple[list[str], list[Path]]:
    """自己找解释器：当前、配置指定、以及磁盘上带 .venv 的项目。"""
    found: list[str] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        resolved = str(path)
        if path.exists() and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)

    add(Path(sys.executable))
    for raw in os.environ.get("AUDIOFLOW_PYTHONS", "").split(os.pathsep):
        if raw.strip():
            add(Path(raw.strip()))
    for raw in extra or []:
        add(Path(raw))

    # 扫常见根目录下的项目 .venv —— 不靠人告诉它旧项目在哪。
    roots: list[Path] = []
    if sys.platform == "win32":
        for drive in "CDEFGH":
            p = Path(f"{drive}:/")
            if p.exists():
                roots.append(p)
    else:
        roots = [Path("/home"), Path("/opt"), Path("/workspace")]

    searched: list[Path] = []
    for root in roots:
        try:
            children = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child.name.startswith((".", "~", "$")):
                continue
            if child.name in ("Windows", "Program Files", "Program Files (x86)",
                              "ProgramData", "System Volume Information", "node_modules"):
                continue
            exe = _venv_python(child)
            if exe is not None:
                searched.append(child)
                add(exe)

    # 项目自带的 engine/ 不进上面那圈目录扫描（它不是盘符下的平级项目），
    # 单独认一次：引擎跑在自己那套 venv 里，宿主档案要能说清是哪一套。
    for engine in _engine_roots():
        exe = _venv_python(engine)
        if exe is not None:
            add(exe)
        if engine not in searched:
            searched.append(engine)
    return found, searched


def _probe_python(python: str) -> Accelerator:
    try:
        proc = subprocess.run(
            [python, "-c", _PROBE_CODE],
            capture_output=True, text=True, timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = next(
            (line for line in proc.stdout.splitlines()
             if line.startswith("AUDIOFLOW_PROBE=")),
            "",
        )
        if not line:
            return Accelerator(python, "cpu", None, None, 0.0, 0.0,
                               error=f"探测无输出: {proc.stderr[-200:]}")
        data = json.loads(line.split("=", 1)[1])
        return Accelerator(
            python=data.get("python", python),
            backend=data.get("backend", "cpu"),
            torch_version=data.get("torch"),
            device_name=data.get("device_name"),
            free_gb=float(data.get("free_gb", 0.0)),
            total_gb=float(data.get("total_gb", 0.0)),
            error=data.get("error"),
        )
    except Exception as exc:
        return Accelerator(python, "cpu", None, None, 0.0, 0.0,
                           error=f"{type(exc).__name__}: {exc}")


def _discover_assets(roots: list[Path], extra_roots: list[str] | None = None) -> list[EngineAsset]:
    """扫已下载的模型与可调用脚本——这些是 Agent 能自己拿来用的工具。"""
    assets: list[EngineAsset] = []
    candidates: list[Path] = list(roots)
    for raw in extra_roots or []:
        p = Path(raw)
        if p.exists():
            candidates.append(p)

    for root in candidates:
        model_dir = next(
            (root / name for name in _MODEL_DIRS if (root / name).is_dir()), None
        )
        if model_dir is None:
            continue
        files = list(model_dir.rglob("config.json"))
        size = _dir_size_gb(model_dir)
        if files or size > 0.5:
            assets.append(EngineAsset(
                kind="model", name=f"{model_dir.name}@{root.name}",
                path=str(model_dir), size_gb=size,
            ))
        scripts = root / "scripts" / "render_standalone.py"
        if scripts.exists():
            assets.append(EngineAsset(
                kind="script", name=f"render_standalone@{root.name}",
                path=str(scripts),
            ))
    return assets


_PROBE_CACHE: dict[tuple[tuple[str, ...], tuple[str, ...]], HostProfile] = {}


def probe_host(extra_pythons: list[str] | None = None,
               extra_roots: list[str] | None = None,
               *,
               refresh: bool = False) -> HostProfile:
    """跑一次完整宿主探测。真实、可解释、不缓存猜测。

    实测结果在同一进程里复用：ASR 与分轨各建一次工具时，原来各跑一遍
    （每次约 10 秒，子进程探测很贵），人第一次点「入库」就干等 19 秒。
    缓存的是刚测出来的事实，不是猜的；要重测传 refresh=True。
    """
    key = (tuple(extra_pythons or ()), tuple(extra_roots or ()))
    if not refresh:
        hit = _PROBE_CACHE.get(key)
        if hit is not None:
            return hit
    pythons, searched_projects = _candidate_pythons(extra_pythons)
    # 每个候选解释器都是一次独立子进程探测，串着跑要十几秒；并起来只等最慢那个。
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(pythons)))) as pool:
        accelerators = list(pool.map(_probe_python, pythons))
    profile = HostProfile(
        gpu_names=_physical_gpus(),
        accelerators=accelerators,
        assets=_discover_assets(searched_projects, extra_roots),
        searched_pythons=pythons,
        searched_roots=[str(p) for p in searched_projects],
    )
    _PROBE_CACHE[key] = profile
    return profile


if __name__ == "__main__":
    import pprint
    pprint.pp(probe_host().as_dict())
