# ACE-Step 1.5 · AudioFlow fork

这是 AudioFlow 内置的 ACE-Step 1.5 推理引擎。上游是 `ACE-Step/ACE-Step-1.5`，
本 fork 做过裁剪：**只保留一条渲染链路**。

## 模型

权重不随仓库提交，下载方式、来源链接、压缩/解压与转换见仓库根目录
[README「模型下载」](../README.md#模型下载)。

| 角色 | 本地目录 | 来源仓库（ModelScope / HuggingFace 同名） | 大小 |
| --- | --- | --- | --- |
| LM | `checkpoints/acestep-5Hz-lm-4B` | `ACE-Step/acestep-5Hz-lm-4B` | 约 7.9 GiB |
| DiT（FP32 源） | `checkpoints/acestep-v15-xl-sft` | `ACE-Step/acestep-v15-xl-sft` | 约 18.6 GiB |
| DiT（BF16，契约要求） | `checkpoints/acestep-v15-xl-sft-bf16` | 由上面的 FP32 源转换而来 | 约 9.3 GiB |
| VAE | `checkpoints/vae` | `ACE-Step/Ace-Step1.5` 的 `vae/` 子目录 | 约 0.3 GiB |
| 文本编码器 | `checkpoints/Qwen3-Embedding-0.6B` | `ACE-Step/Ace-Step1.5` 的 `Qwen3-Embedding-0.6B/` 子目录 | 约 1.1 GiB |

其余模型的代码、下载登记、GPU 档位选项、启动降级与多模型槽位（`ACESTEP_CONFIG_PATH2/3`）已删除。磁盘上残留的旧权重不会被加载，
启动时也不会自动下载（`ACESTEP_AUTO_DOWNLOAD=0`）。缺权重时显式执行：

```powershell
# 1) 下载 lm / dit / vae / text（默认 ModelScope；加 --source hf 走 HuggingFace）
venv_xpu\Scripts\python.exe fetch_models.py
# 2) 把 DiT 的 FP32 源转成 BF16（约 18.6 GiB → 9.3 GiB）
venv_xpu\Scripts\python.exe convert_sft_bf16.py
# 3) 校验模型契约
venv_xpu\Scripts\python.exe model_contract.py verify
```

## 唯一 profile

`model_profiles.json` 只有 `sft-4b-bf16`，`loading.mode = split`：
16.5GiB 的卡装不下 4B LM（7.9G）与 XL SFT BF16 DiT（9.3G）同时驻留，所以两个阶段
各自独占 XPU，不同时加载：

- codes 阶段：`scripts/lm_codes.py` 只起 4B LM（`ACESTEP_LM_DEVICE=xpu`）出 audio codes
- 渲染阶段：`scripts/render_standalone.py` 只起 DiT（`ACESTEP_INIT_LLM=false`）吃 codes 出整曲

启动前校验：

```powershell
venv_xpu\Scripts\python.exe model_contract.py verify
```

## 起服务

```powershell
venv_xpu\Scripts\python.exe -m acestep.api_server --host 127.0.0.1 --port 8001
```

AudioFlow 通过 `start_engine.py` 拉起同一个服务。渲染任务不再让 LM 现场抽 codes：
`thinking=False`，`audio_code_string` 必填。steps / guidance / shift / cover 不是
请求参数，由风格预设给出、`model_profiles.json` 兜底。

## 目录

- `acestep/models/xl_sft/`：唯一 DiT 模型代码（`common/` 为共享层）
- `acestep/api/`：FastAPI 服务与启动流程
- `acestep/core/generation/`：生成、VRAM 预检、下载前置检查
- `acestep/ui/gradio/`：可选 Web UI（模型下拉只列 XL SFT 与 4B）
- `scripts/lm_codes.py`：codes 阶段（4B LM 独占 XPU）
- `scripts/render_standalone.py`：AudioFlow 的渲染入口（DiT 独占 XPU）
- `training/`：LoRA / LoKR 训练，只支持从 XL SFT 起训（无 v2 分支）
- `docs/`：已删除（上游多模型文档，可在 git 历史里找回）

## XPU

Windows + Intel XPU 下的核心环境变量（`start_engine.py` 会自动注入）：

```bat
set SYCL_CACHE_PERSISTENT=1
set SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1
set PYTORCH_DEVICE=xpu
set TORCH_COMPILE_BACKEND=eager
```

引擎专用环境装在 `engine/venv_xpu`（`engine\venv_xpu\Scripts\python.exe`），
依赖清单见 `requirements-xpu.txt`（已带 PyTorch XPU 索引）。

## 上游更新

本目录不再单独带 `.git`；AudioFlow 根目录是唯一仓库，engine 作为普通目录一起入库。

上游更新后需要手工重放这次裁剪，重点检查：
- `model_profiles.json` 是否只剩 `sft-4b-bf16`
- `model_downloader.py` / `api/model_download.py` 是否只剩两个仓库
- `gpu_config.py` 的 LM 档位是否只剩 4B
- `api/startup_llm_init.py` 是否还有自动选型/降级
- `api/lifespan_runtime.py` 是否还在读 `ACESTEP_CONFIG_PATH2/3`
- `get_available_acestep_v15_models()` 是否只返回 `acestep-v15-xl-sft*`
