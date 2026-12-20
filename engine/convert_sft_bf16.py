"""把 ACE-Step XL SFT 的 FP32 权重转成契约要求的 BF16（约 18.6 GiB → 9.3 GiB）。

用法（在 engine 的 XPU 环境里执行）：
    engine\\venv_xpu\\Scripts\\python.exe engine\\convert_sft_bf16.py
    engine\\venv_xpu\\Scripts\\python.exe engine\\convert_sft_bf16.py --src 源目录 --dst 目标目录 --force

做的事：
  1. 读 checkpoints/acestep-v15-xl-sft 下的 model-*.safetensors 分片；
  2. 浮点张量转 bfloat16（整数 / 布尔张量原样保留），按原文件名写到
     checkpoints/acestep-v15-xl-sft-bf16；
  3. 其余文件（config.json、modeling_*.py、silence_latent.pt 等）原样复制；
  4. 回读每个分片的张量类型，确认全部是 BF16 后落盘；
     终检再跑 engine\\model_contract.py verify。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
CKPT = ENGINE / "checkpoints"
DEFAULT_SRC = CKPT / "acestep-v15-xl-sft"
DEFAULT_DST = CKPT / "acestep-v15-xl-sft-bf16"
# 上游仓库里带、但转换产物不需要的文件
SKIP_NAMES = {"README.md", ".gitattributes"}
ALLOWED_DTYPES = {"BF16", "U8", "I8", "I16", "I32", "I64", "BOOL"}


def shard_files(folder: Path) -> list[Path]:
    """按 index.json 挑出权重分片；没有 index 就退回扫 *.safetensors。"""
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        names = sorted(set((data.get("weight_map") or {}).values()))
        found = [folder / str(name) for name in names if (folder / str(name)).is_file()]
        if found:
            return found
    return sorted(folder.glob("*.safetensors"))


def _shard_dtypes(path: Path) -> set[str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return {str(handle.get_slice(key).get_dtype()).upper() for key in handle.keys()}


def convert(src: Path, dst: Path, force: bool = False) -> int:
    import torch
    from safetensors.torch import load_file, save_file

    if not src.is_dir():
        raise SystemExit(f"源目录不存在：{src}（先跑 engine/fetch_models.py dit 下载 FP32 源）")
    shards = shard_files(src)
    if not shards:
        raise SystemExit(f"{src} 下没有 safetensors 权重分片，FP32 源没下完整")
    if dst.exists():
        if not force:
            raise SystemExit(f"目标目录已存在：{dst}\n确认要重新转换请加 --force（会整个删掉重写）")
        shutil.rmtree(dst)
    tmp = dst.with_name(dst.name + ".converting")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    print(f"[convert] {src} -> {dst}（{len(shards)} 个分片）", flush=True)
    for shard in shards:
        state = load_file(str(shard))
        out = {
            key: (value.to(torch.bfloat16) if value.is_floating_point() else value)
            for key, value in state.items()
        }
        target = tmp / shard.name
        save_file(out, str(target), metadata={"format": "pt"})
        print(
            f"[convert] {shard.name}: {len(out)} 个张量  "
            f"{shard.stat().st_size / 2**30:.2f} GiB -> {target.stat().st_size / 2**30:.2f} GiB",
            flush=True,
        )
        del state, out

    for item in src.iterdir():
        if item.name in SKIP_NAMES or item.suffix == ".safetensors":
            continue
        target = tmp / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)

    bad: list[str] = []
    for shard in sorted(tmp.glob("*.safetensors")):
        dtypes = _shard_dtypes(shard)
        if not dtypes or not dtypes <= ALLOWED_DTYPES:
            bad.append(f"{shard.name}: {sorted(dtypes - ALLOWED_DTYPES) or '空'}")
    if bad:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit("转换结果不是 BF16，已放弃：\n- " + "\n- ".join(bad))

    tmp.rename(dst)
    print(f"[convert] 完成：{dst}")
    print("[convert] 终检：python engine/model_contract.py verify")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ACE-Step XL SFT FP32 → BF16 转换")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="FP32 源目录")
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST, help="BF16 输出目录")
    parser.add_argument("--force", action="store_true", help="目标目录已存在时删掉重转")
    args = parser.parse_args(argv)
    return convert(args.src, args.dst, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())