"""Model auto-download helpers extracted from API server runtime.

本 fork 允许的模型仓库：acestep-5Hz-lm-4B、acestep-v15-xl-sft。
VAE / 文本编码器仍从 ACE-Step/Ace-Step1.5 取，但只拉对应子目录，
不会把其它模型一起带回本地。
"""

from __future__ import annotations

import os
from typing import Optional, Sequence


MODEL_REPO_MAPPING = {
    "acestep-5Hz-lm-4B": ("ACE-Step/acestep-5Hz-lm-4B", None),
    "acestep-v15-xl-sft": ("ACE-Step/acestep-v15-xl-sft", None),
    # 共享资产：只拉子目录，避免整仓下载
    "vae": ("ACE-Step/Ace-Step1.5", ["vae/*"]),
    "Qwen3-Embedding-0.6B": ("ACE-Step/Ace-Step1.5", ["Qwen3-Embedding-0.6B/*"]),
}


def can_access_google(timeout: float = 3.0) -> bool:
    """Check if Google is reachable to select preferred model source."""

    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(("www.google.com", 443))
        return True
    except (socket.timeout, socket.error, OSError):
        return False
    finally:
        sock.close()


def _download_dir(checkpoint_dir: str, model_name: str, shared_asset: bool) -> str:
    return checkpoint_dir if shared_asset else os.path.join(checkpoint_dir, model_name)


def download_from_huggingface(
    repo_id: str,
    local_dir: str,
    model_name: str,
    allow_patterns: Optional[Sequence[str]] = None,
) -> str:
    """Download model snapshot from HuggingFace Hub."""

    from huggingface_hub import snapshot_download

    shared_asset = allow_patterns is not None
    download_dir = _download_dir(local_dir, model_name, shared_asset)
    os.makedirs(download_dir, exist_ok=True)
    print(f"[Model Download] Downloading {model_name} from {repo_id} to {download_dir}...")

    kwargs = dict(
        repo_id=repo_id,
        local_dir=download_dir,
        local_dir_use_symlinks=False,
    )
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    snapshot_download(**kwargs)

    return os.path.join(local_dir, model_name)


def download_from_modelscope(
    repo_id: str,
    local_dir: str,
    model_name: str,
    allow_patterns: Optional[Sequence[str]] = None,
) -> str:
    """Download model snapshot from ModelScope."""

    from modelscope import snapshot_download

    shared_asset = allow_patterns is not None
    download_dir = _download_dir(local_dir, model_name, shared_asset)
    os.makedirs(download_dir, exist_ok=True)
    print(f"[Model Download] Downloading {model_name} from ModelScope {repo_id} to {download_dir}...")

    kwargs = dict(
        model_id=repo_id,
        local_dir=download_dir,
    )
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    result_path = snapshot_download(**kwargs)
    print(f"[Model Download] ModelScope download completed: {result_path}")

    return os.path.join(local_dir, model_name)


def ensure_model_downloaded(model_name: str, checkpoint_dir: str) -> str:
    """Ensure model exists locally, downloading from configured source if missing."""

    model_path = os.path.join(checkpoint_dir, model_name)

    if os.path.exists(model_path) and os.listdir(model_path):
        print(f"[Model Download] Model {model_name} already exists at {model_path}")
        return model_path

    entry = MODEL_REPO_MAPPING.get(model_name)
    if entry is None:
        raise ValueError(
            f"拒绝下载未知模型 {model_name!r}；本 fork 只允许 "
            + ", ".join(MODEL_REPO_MAPPING)
        )
    repo_id, allow_patterns = entry

    if os.environ.get("ACESTEP_AUTO_DOWNLOAD", "0").lower() not in ("1", "true", "yes"):
        raise RuntimeError(
            f"模型 {model_name!r} 缺失，且自动下载已关闭。"
            "请显式运行 engine/fetch_models.py，或设置 ACESTEP_AUTO_DOWNLOAD=1。"
        )

    print(f"[Model Download] Model {model_name} not found, checking network...")

    prefer_source = os.environ.get("ACESTEP_DOWNLOAD_SOURCE", "").lower()
    if prefer_source == "huggingface":
        use_huggingface = True
        print("[Model Download] User preference: HuggingFace Hub")
    elif prefer_source == "modelscope":
        use_huggingface = False
        print("[Model Download] User preference: ModelScope")
    else:
        use_huggingface = can_access_google()
        print(f"[Model Download] Auto-detected: {'HuggingFace Hub' if use_huggingface else 'ModelScope'}")

    if use_huggingface:
        print("[Model Download] Using HuggingFace Hub...")
        try:
            return download_from_huggingface(repo_id, checkpoint_dir, model_name, allow_patterns)
        except Exception as exc:
            print(f"[Model Download] HuggingFace download failed: {exc}")
            print("[Model Download] Falling back to ModelScope...")
            return download_from_modelscope(repo_id, checkpoint_dir, model_name, allow_patterns)

    print("[Model Download] Using ModelScope...")
    try:
        return download_from_modelscope(repo_id, checkpoint_dir, model_name, allow_patterns)
    except Exception as exc:
        print(f"[Model Download] ModelScope download failed: {exc}")
        print("[Model Download] Trying HuggingFace as fallback...")
        return download_from_huggingface(repo_id, checkpoint_dir, model_name, allow_patterns)
