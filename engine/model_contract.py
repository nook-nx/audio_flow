"""模型契约：引擎启动、下载、校验只认这一份声明。

为什么要有它：
- 之前模型名散在 `start_engine.py`、`render_standalone.py`、下载脚本和文档里，
  换一次模型就漏一处；旧项目删掉后没人能还原当时到底跑的是哪套。
- 现在“4B LM + XL SFT BF16”是一个具名 profile，启动前先校验，不在运行时随手换模型，
  也不在每次启动时重新下载。

机器可读的契约在 `model_profiles.json`；本模块只做读取、推导环境变量和校验，
不复制模型名。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CONTRACT_PATH = ROOT / "model_profiles.json"
DEFAULT_CHECKPOINTS = ROOT / "checkpoints"


class ModelContractError(RuntimeError):
    """契约缺失、损坏，或当前权重不满足契约。"""


def load_contract(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONTRACT_PATH
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelContractError(f"模型契约读不了：{target}（{exc}）") from exc
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ModelContractError(f"模型契约结构不对：{target}")
    return data


def active_profile_name(contract: dict[str, Any] | None = None) -> str:
    data = contract or load_contract()
    name = os.environ.get("ACESTEP_MODEL_PROFILE") or data.get("active_profile")
    if not name or name not in data["profiles"]:
        raise ModelContractError(f"模型 profile 不存在：{name!r}")
    return str(name)


def active_profile(contract: dict[str, Any] | None = None) -> dict[str, Any]:
    data = contract or load_contract()
    return dict(data["profiles"][active_profile_name(data)])


def checkpoint_root(root: str | Path | None = None) -> Path:
    env = os.environ.get("ACESTEP_CHECKPOINTS_DIR")
    if env:
        return Path(env)
    return Path(root) if root else DEFAULT_CHECKPOINTS


def runtime_env(profile: dict[str, Any] | None = None) -> dict[str, str]:
    """契约规定的运行时变量；它们是默认值，不是又一份模型名清单。"""
    data = profile or active_profile()
    runtime = data.get("runtime") or {}
    return {str(key): str(value) for key, value in runtime.items()}


def download_options(profile: dict[str, Any] | None = None) -> dict[str, int]:
    """下载并发与重试；环境变量只做显式覆盖，默认仍由契约给。"""
    data = profile or active_profile()
    options = data.get("download") or {}
    try:
        workers = int(os.environ.get("ACESTEP_DOWNLOAD_WORKERS", options.get("max_workers", 4)))
    except (TypeError, ValueError):
        workers = 4
    try:
        retries = int(options.get("retries", 3))
    except (TypeError, ValueError):
        retries = 3
    return {"max_workers": max(1, min(workers, 8)), "retries": max(1, retries)}


def download_plan(profile: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    data = profile or active_profile()
    plan: list[dict[str, Any]] = []
    for role in ("lm", "dit"):
        item = data.get(role) or {}
        if item.get("repo") and item.get("checkpoint"):
            plan_item = dict(item)
            # DiT 下载的是 FP32 源目录，转换后的 BF16 目录不是下载目标。
            plan_item["checkpoint"] = str(
                item.get("source_checkpoint") or item["checkpoint"]
            )
            plan.append(plan_item)
    return plan


def _weight_files(root: Path) -> list[Path]:
    index = root / "model.safetensors.index.json"
    if index.is_file():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        names = sorted(set((data.get("weight_map") or {}).values()))
        return [root / str(name) for name in names]
    single = root / "model.safetensors"
    return [single] if single.is_file() else []


def _header_dtypes(path: Path) -> set[str]:
    """只读 safetensors 头部，不把张量读进内存。"""
    try:
        with open(path, "rb") as handle:
            head = handle.read(8)
            if len(head) != 8:
                return set()
            length = int.from_bytes(head, "little")
            header = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return set()
    return {
        str(value.get("dtype")).upper()
        for key, value in header.items()
        if key != "__metadata__" and isinstance(value, dict) and value.get("dtype")
    }


def verify_profile(
    profile: dict[str, Any] | None = None,
    root: str | Path | None = None,
) -> list[str]:
    """返回不满足契约的原因；空列表才算可用。"""
    data = profile or active_profile()
    base = checkpoint_root(root)
    errors: list[str] = []
    for role in ("lm", "dit"):
        item = data.get(role) or {}
        name = item.get("checkpoint")
        if not name:
            errors.append(f"{role}: 契约没写 checkpoint")
            continue
        folder = base / str(name)
        if not folder.is_dir():
            errors.append(f"{role}: 缺少目录 {folder}")
            continue
        weights = _weight_files(folder)
        if not weights:
            errors.append(f"{role}: {folder} 下没有 safetensors 权重")
            continue
        missing = [str(path) for path in weights if not path.is_file()]
        if missing:
            errors.append(f"{role}: 权重分片缺失 {missing[:3]}")
            continue
        total = sum(path.stat().st_size for path in weights)
        minimum = int(item.get("min_bytes") or 0)
        if minimum and total < minimum:
            errors.append(
                f"{role}: 权重大小 {total / 2**30:.2f}GiB 小于契约下限 "
                f"{minimum / 2**30:.2f}GiB"
            )
        expected = str(item.get("dtype") or "").lower()
        if expected == "bfloat16":
            bad = sorted(
                dtype
                for path in weights
                for dtype in _header_dtypes(path)
                if dtype not in {"BF16", "U8", "I8", "I16", "I32", "I64", "BOOL"}
            )
            if bad:
                errors.append(f"{role}: 权重不是 BF16，发现 {sorted(set(bad))}")
    return errors


def require_profile(
    profile: dict[str, Any] | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    data = profile or active_profile()
    errors = verify_profile(data, root)
    if errors:
        raise ModelContractError(
            "当前权重不满足模型契约：\n- " + "\n- ".join(errors)
            +             "\n\n契约只认 ACE-Step/acestep-5Hz-lm-4B 与 ACE-Step/acestep-v15-xl-sft"
            "（转 BF16 后放 engine\\checkpoints）。"
        )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AudioFlow 模型契约")
    parser.add_argument("command", choices=["show", "env", "verify"])
    parser.add_argument("--profile", default=None)
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    if args.profile:
        os.environ["ACESTEP_MODEL_PROFILE"] = args.profile
    profile = active_profile()
    if args.command == "show":
        print(json.dumps(profile, ensure_ascii=False, indent=2))
        return 0
    if args.command == "env":
        for key, value in runtime_env(profile).items():
            print(f"{key}={value}")
        return 0
    errors = verify_profile(profile, args.root)
    if errors:
        print("不满足契约：", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("契约校验通过：" + active_profile_name())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
