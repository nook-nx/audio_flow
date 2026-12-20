"""下载 ACE-Step 1.5 渲染链路的全部权重（AudioFlow fork）。

仓库与落地目录（与 `acestep/api/model_download.py` 的 MODEL_REPO_MAPPING 一致）：

    lm    ACE-Step/acestep-5Hz-lm-4B                      -> checkpoints/acestep-5Hz-lm-4B          (约 7.9 GiB)
    dit   ACE-Step/acestep-v15-xl-sft                     -> checkpoints/acestep-v15-xl-sft         (FP32 源，约 18.6 GiB)
    vae   ACE-Step/Ace-Step1.5 的 vae/*                   -> checkpoints/vae                        (约 0.3 GiB)
    text  ACE-Step/Ace-Step1.5 的 Qwen3-Embedding-0.6B/*  -> checkpoints/Qwen3-Embedding-0.6B       (约 1.1 GiB)

DiT 下载下来的是 FP32 源，还要转成 BF16 才能满足模型契约：

    engine\\venv_xpu\\Scripts\\python.exe engine\\convert_sft_bf16.py
    engine\\venv_xpu\\Scripts\\python.exe engine\\model_contract.py verify

用法：
    python engine/fetch_models.py                    # 全部（默认走 ModelScope）
    python engine/fetch_models.py lm dit             # 只下 lm / dit
    python engine/fetch_models.py --source hf        # 走 HuggingFace Hub（海外网络）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
CKPT = ENGINE / "checkpoints"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from acestep.api.model_download import MODEL_REPO_MAPPING  # noqa: E402

# CLI 别名 -> MODEL_REPO_MAPPING 里的模型名
ALIASES = {
    "lm": "acestep-5Hz-lm-4B",
    "dit": "acestep-v15-xl-sft",
    "vae": "vae",
    "text": "Qwen3-Embedding-0.6B",
}


def fetch(name: str, source: str) -> None:
    repo_id, allow_patterns = MODEL_REPO_MAPPING[name]
    shared = allow_patterns is not None
    # 共享资产（vae / 文本编码器）落在 checkpoints 根下并保留仓内子目录路径；
    # 独立模型落在 checkpoints/<name>/。
    local_dir = CKPT if shared else CKPT / name
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] {name} <- {repo_id} ({source}) -> {local_dir}", flush=True)
    if source == "hf":
        from huggingface_hub import snapshot_download
    else:
        from modelscope import snapshot_download
    kwargs = {"local_dir": str(local_dir)}
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    if source == "hf":
        kwargs["repo_id"] = repo_id
    else:
        kwargs["model_id"] = repo_id
    result = snapshot_download(**kwargs)
    print(f"[fetch] {name} 完成：{result}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载 ACE-Step 1.5 权重（AudioFlow fork）")
    parser.add_argument(
        "models",
        nargs="*",
        choices=[*ALIASES, *ALIASES.values()],
        default=[],
        help="要下载的模型：lm / dit / vae / text（不填 = 全部）",
    )
    parser.add_argument(
        "--source",
        choices=("modelscope", "hf"),
        default="modelscope",
        help="下载源：modelscope（默认，国内直连）或 hf（HuggingFace Hub）",
    )
    args = parser.parse_args(argv)
    wanted: list[str] = []
    for item in args.models or list(ALIASES.values()):
        name = ALIASES.get(item, item)
        if name not in wanted:
            wanted.append(name)

    try:
        __import__("modelscope" if args.source == "modelscope" else "huggingface_hub")
    except ImportError as exc:
        print(
            f"缺少下载依赖 {exc.name}：请先在 engine 的 XPU 环境里安装 "
            + ("modelscope" if args.source == "modelscope" else "huggingface_hub"),
            file=sys.stderr,
        )
        return 1

    for name in wanted:
        try:
            fetch(name, args.source)
        except Exception as exc:  # noqa: BLE001 - 下载失败要把模型名和原因都亮出来
            print(f"[fetch] {name} 失败：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    print("\n下载完成。接下来：")
    if "acestep-v15-xl-sft" in wanted:
        print("  1) 把 FP32 DiT 转成 BF16：python engine/convert_sft_bf16.py")
        print("  2) 校验模型契约：          python engine/model_contract.py verify")
    else:
        print("  校验模型契约：python engine/model_contract.py verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())