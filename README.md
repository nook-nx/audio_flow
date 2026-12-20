# AudioFlow

中文歌曲创作工作台：**聊天对齐想法 → 词/风格 brief → ACE 合成（4B LM 出 codes → XL SFT DiT 渲染）→ 质检 → 母带 → 成品**，外加后期换声、分轨、专辑导出、音色训练与曲库管理。

- **前端**：Electron 桌面端的三栏「制作台」（作品栏 / 主舞台 / 工作台），以及曲库、后期、声音工坊、设置四个全屏页。
- **后端**：`interface/api.py` 挂载的 FastAPI —— `/api/core/*` 一条创作链路 + `/api/studio/*`、`/api/voice/*`、`/api/albums/*`、`/api/stems/*` 数据面。
- **引擎**：内置裁剪版 ACE-Step 1.5（Intel XPU）。**模型权重不随仓库提交**，按本文 [模型下载](#模型下载) 自行获取。

> 仓库只包含代码与文档。模型权重、运行数据 `data/`、密钥 `.env`、视频素材 `video/`、`engine/checkpoints`、`engine/venv_xpu`、`desktop/node_modules` 等均已写入 `.gitignore`。

---

## 一、目录地图

```
AudioFlow/
├── README.md                 本文件
├── 启动 AudioFlow.bat        一键启动（Electron 桌面壳，后端随壳启停）
├── .env.example              对话模型配置模板（复制为 .env；.env 不入库）
├── requirements.txt          主后端依赖
├── core/                     v2 内核：agent（自主思考/调工具/答复）、dialog 规则兜底、store、queue（单通道队列 + 运行中可中断）、lyrics、prompts/
├── engine_bridge/            内核 ↔ 引擎的只读文件桥（渲染/母带/字级时间轴）
├── audio_agent/              引擎侧编排：ace_workflow（ACE 节点链）、presets、artifact_versions、project_state、guard、paths（数据目录约定）、tools/（ASR/分轨/响度等 loader）
├── interface/                HTTP 接口：api（入口）、core_api、studio、voice、albums、stems、lyrics_timing
├── engine/                   ACE 合成引擎（Intel XPU）
│   ├── acestep/              裁剪后的上游模型代码
│   ├── scripts/              lm_codes.py、render_standalone.py、separate_stems.py、bench_stems.py
│   ├── fetch_models.py       下载 ACE-Step 权重（lm / dit / vae / text）
│   ├── convert_sft_bf16.py   DiT FP32 → BF16 转换（契约要求）
│   ├── model_contract.py     模型契约校验（verify / env / show）
│   ├── model_profiles.json   唯一 profile：sft-4b-bf16
│   ├── start_engine.py       DiT 服务（acestep.api_server）启停
│   ├── requirements-xpu.txt  引擎环境依赖（PyTorch XPU）
│   ├── checkpoints/          ← 模型权重放这里（不入库，见「模型下载」）
│   ├── venv_xpu/             ← 引擎专用 Python 环境（不入库）
│   └── README.md             引擎裁剪说明
├── tools/                    外部工具
│   ├── rvc/                  RVC 换声（infer.py、bootstrap.py、运行时配置）
│   ├── soulx_singer/         SoulX-Singer / SoulX-SVC 推理代码（权重放 pretrained_models/，不入库）
│   ├── soulx_svc/            AudioFlow 的参考声线换声入口 convert.py
│   └── tag_audio.py
├── desktop/                  唯一前端：Electron 壳 + React/Vite + Tailwind（极简暗色 Amber）
│   ├── src/                  App / Workbench（SongRail、LyricsStage、ProducerCard、composer）/ StudioPanel / FullPage（曲库、后期、声音工坊、设置）
│   ├── electron/main.cjs     主进程（后端生命周期、托盘、窗口）
│   └── dist/                 构建产物（npm run build 生成，不入库）
├── tests/                    pytest 测试
├── video/                    视频素材与分镜剧本（独立创作资产，不参与运行，不入库）
└── data/                     运行时可写数据（不入库，见「data/ 目录约定」）
```

---

## 二、环境要求

| 组件 | 要求 |
| --- | --- |
| 操作系统 | Windows 10/11 x64（开发与实测环境） |
| 主后端 | Python 3.11+（项目内 `.venv`），依赖 `requirements.txt`：FastAPI / uvicorn / numpy / scipy / soundfile / librosa / requests |
| 引擎环境 | Python 3.11（`engine/venv_xpu`），依赖 `engine/requirements-xpu.txt`（PyTorch XPU 版）；默认按 Intel XPU（16.5 GiB 级显卡）配置，其他设备需自行替换对应 PyTorch 版本与设备变量 |
| 前端 | Node.js 18+（建议 20 / 22 LTS）、npm；Electron 45 |
| 磁盘 | ACE-Step 权重下载约 28 GiB、BF16 转换产物约 9.3 GiB；建议预留 40 GiB+ 空闲（含转换中间态）；算上音色模型建议 50 GiB+ |
| 内存 | 建议 32 GB+（4B LM 约 7.9 GiB、XL SFT BF16 DiT 约 9.3 GiB，分阶段独占设备） |

---

## 三、模型下载

**模型权重全部不入库。** 本项目涉及四类模型：

1. **ACE-Step 1.5 渲染链路（引擎必需，见 3.1）**
2. Whisper small —— 咬字评估、逐字时间轴（可选，见 3.2）
3. Demucs `htdemucs` —— 后期分轨（可选，见 3.2）
4. RVC 基础模型 / 内置音色、SoulX-Singer-SVC —— 后期换声、声音工坊（可选，见 3.2）

### 3.1 ACE-Step 渲染链路（`engine/checkpoints/`，必须）

| 子模型 | 用途 | 来源仓库（ModelScope 与 HuggingFace 同名） | 原始大小 | 放到哪里 |
| --- | --- | --- | --- | --- |
| `acestep-5Hz-lm-4B` | codes 阶段生成 audio codes | `ACE-Step/acestep-5Hz-lm-4B` | ≈ 7.85 GiB | `engine/checkpoints/acestep-5Hz-lm-4B/` |
| `acestep-v15-xl-sft`（FP32 源） | 渲染阶段生成整曲（下载后需转换） | `ACE-Step/acestep-v15-xl-sft` | ≈ 18.58 GiB | `engine/checkpoints/acestep-v15-xl-sft/` |
| `acestep-v15-xl-sft-bf16`（契约要求的 BF16） | 实际加载的 DiT | 由上一行经 `convert_sft_bf16.py` 转换得到 | ≈ 9.29 GiB | `engine/checkpoints/acestep-v15-xl-sft-bf16/` |
| `vae` | 音频编解码 | `ACE-Step/Ace-Step1.5` 仓库的 `vae/` 子目录 | ≈ 0.31 GiB | `engine/checkpoints/vae/` |
| `Qwen3-Embedding-0.6B` | 文本 / 歌词语义编码 | `ACE-Step/Ace-Step1.5` 仓库的 `Qwen3-Embedding-0.6B/` 子目录 | ≈ 1.12 GiB | `engine/checkpoints/Qwen3-Embedding-0.6B/` |

**下载地址**

- ModelScope（国内直连，推荐）：
  - <https://modelscope.cn/models/ACE-Step/acestep-5Hz-lm-4B>
  - <https://modelscope.cn/models/ACE-Step/acestep-v15-xl-sft>
  - <https://modelscope.cn/models/ACE-Step/Ace-Step1.5>（只取 `vae/` 和 `Qwen3-Embedding-0.6B/` 两个子目录）
- HuggingFace（海外网络）：
  - <https://huggingface.co/ACE-Step/acestep-5Hz-lm-4B>
  - <https://huggingface.co/ACE-Step/acestep-v15-xl-sft>
  - <https://huggingface.co/ACE-Step/Ace-Step1.5>
  - 国内镜像把域名换成 <https://hf-mirror.com> 即可（例：<https://hf-mirror.com/ACE-Step/acestep-5Hz-lm-4B>）。

#### 方式 A：脚本下载（推荐，一条命令全覆盖）

在引擎 XPU 环境（已装 `modelscope` / `huggingface_hub`，见 `engine/requirements-xpu.txt`）里执行：

```powershell
# 全部四项：lm / dit / vae / text，默认走 ModelScope
engine\venv_xpu\Scripts\python.exe engine\fetch_models.py
# 只下其中几项（lm / dit / vae / text）
engine\venv_xpu\Scripts\python.exe engine\fetch_models.py lm dit
# 海外网络可改走 HuggingFace Hub
engine\venv_xpu\Scripts\python.exe engine\fetch_models.py --source hf
```

下载完成后还有两步（**DiT 必须转换**）：

```powershell
# 1) 把 DiT 的 FP32 源转成 BF16（约 18.6 GiB → 9.3 GiB）
engine\venv_xpu\Scripts\python.exe engine\convert_sft_bf16.py
# 2) 校验模型契约，输出「契约校验通过：sft-4b-bf16」即就绪
engine\venv_xpu\Scripts\python.exe engine\model_contract.py verify
```

#### 方式 B：HuggingFace CLI 手动下载

```powershell
pip install -U huggingface_hub
$env:HF_ENDPOINT = "https://hf-mirror.com"   # 海外网络可去掉这行

hf download ACE-Step/acestep-5Hz-lm-4B --local-dir engine\checkpoints\acestep-5Hz-lm-4B
hf download ACE-Step/acestep-v15-xl-sft --local-dir engine\checkpoints\acestep-v15-xl-sft
hf download ACE-Step/Ace-Step1.5 "vae/*" --local-dir engine\checkpoints
hf download ACE-Step/Ace-Step1.5 "Qwen3-Embedding-0.6B/*" --local-dir engine\checkpoints
```

#### 方式 C：网页手动下载

打开上面的仓库页面，在「文件 / Files」里逐个下载，按 3.1 表格的目录放好（`Ace-Step1.5` 只下 `vae/` 和 `Qwen3-Embedding-0.6B/` 两个子目录里的文件）。

#### 放好后的目录结构

```
engine/checkpoints/
├── acestep-5Hz-lm-4B/            # 下载（model-00001/00002-of-00002.safetensors 等）
├── acestep-v15-xl-sft/           # 下载：FP32 源（转换并校验通过后可删，省 18.6 GiB）
├── acestep-v15-xl-sft-bf16/      # convert_sft_bf16.py 生成：model-00001..00004-of-00004.safetensors（BF16）
├── vae/                          # 下载：config.json + diffusion_pytorch_model.safetensors
└── Qwen3-Embedding-0.6B/         # 下载：model.safetensors + tokenizer 等
```

> 旧版的 `models/`（指向 `engine/checkpoints` 的 junction）是历史遗留，不入库也不必需；引擎只读 `engine/checkpoints/`。

#### 压缩、解压与 FP32 → BF16 转换

- **官方不分发压缩包**：ModelScope / HuggingFace 上全是散文件（`.safetensors`、`.pt`、`.json`、`.py` 等），按上面的方式直接落到对应目录即可，不需要解压。
- **自己打包搬迁时**：
  - 权重几乎压不动，建议 7-Zip 用 `-mx=0`（仅存储）或 `-mx=1`（最快），别用极限压缩白耗时间；大文件请用 7-Zip / `tar`，不建议用老式 zip 工具（4 GB 上限）。
  - 打包示例：`7z a -mx=1 checkpoints.7z engine\checkpoints\acestep-v15-xl-sft-bf16`，或 `tar -cf checkpoints.tar engine\checkpoints\acestep-v15-xl-sft-bf16`
- **解压示例**（PowerShell / 7-Zip / tar）：

  ```powershell
  Expand-Archive -LiteralPath checkpoints.zip -DestinationPath .
  7z x checkpoints.7z -o.
  tar -xf checkpoints.tar
  tar -xzf checkpoints.tar.gz
  ```

  - `MoQingxian.zip`（内置 RVC 音色「晴岚」）不用手动解：`tools/rvc/bootstrap.py` 会解压并挑出 `.pth` / `.index`；手动处理时用 `Expand-Archive` 或 `7z x` 解到 `data/voice/models/晴岚/`，其中 `.pth` 命名为 `qinglan.pth`、`.index` 命名为 `qinglan.index`（晚星对应 `wanxing.pth` / `wanxing.index`）。
  - 解压后检查层级：`engine\checkpoints\acestep-v15-xl-sft-bf16\model-00001-of-00004.safetensors` 应直接存在（不要多套一层 `checkpoints\checkpoints\`），然后跑 `model_contract.py verify`。
- **FP32 → BF16 转换（体积约减半，契约必需）**：
  - 原因：上游 `ACE-Step/acestep-v15-xl-sft` 发布的是 FP32（18.58 GiB），本 fork 的模型契约要求 BF16 的 `acestep-v15-xl-sft-bf16`（约 9.29 GiB，显存与加载压力减半）。
  - 命令：`engine\venv_xpu\Scripts\python.exe engine\convert_sft_bf16.py`（目标目录已存在时加 `--force` 重转；`--src` / `--dst` 可改路径）。
  - 脚本做的事：逐分片把浮点张量转成 `bfloat16`（整数 / 布尔张量原样保留），复制 `config.json`、`modeling_*.py`、`silence_latent.pt`、`model.safetensors.index.json` 等非权重文件，最后回读分片头确认全部是 BF16。
  - 转换并 `verify` 通过后，FP32 源目录 `engine\checkpoints\acestep-v15-xl-sft` 可删掉省空间（要重转再重下）。

### 3.2 其他模型（按功能可选）

| 功能 | 模型 | 来源 / 下载地址 | 本地位置 | 获取方式 |
| --- | --- | --- | --- | --- |
| 咬字评估、逐字时间轴 | faster-whisper `small`（int8，约 0.5 GiB） | <https://huggingface.co/Systran/faster-whisper-small>（镜像 <https://hf-mirror.com/Systran/faster-whisper-small>） | `%USERPROFILE%\.cache\huggingface\hub\models--Systran--faster-whisper-small\` | 首次转写自动下载；也可按下方命令预下载。需要 `engine\venv_xpu` 里安装 `faster-whisper` |
| 后期分轨 | Demucs `htdemucs`（约 80 MiB） | <https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th> | `%USERPROFILE%\.cache\torch\hub\checkpoints\955717e8-8726e21a.th` | 首次分轨自动下载；也可手动下载后改名放到该路径。需要 `.venv` 里安装 `demucs` |
| RVC 内容编码器 | `vec-768-layer-12.onnx`（约 360 MB） | <https://huggingface.co/ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx>（镜像 <https://hf-mirror.com/ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx>） | `tools/rvc/base/vec-768-layer-12.onnx` | 跑 `tools/rvc/bootstrap.py` 自动下；或手动下载 |
| RVC 音高提取 | `rmvpe.pt`（约 173 MB） | <https://huggingface.co/Huxleyy/rvc_onnx_version/resolve/main/baseline/rmvpe.pt>（镜像前缀同上） | `tools/rvc/runtime/base_model/rmvpe.pt` | 同上（bootstrap 先下到 `tools/rvc/base/rmvpe.pt` 再复制到 runtime） |
| 内置 RVC 音色「晴岚」 | `FanFierik/MoQingxian` 的 `MoQingxian.zip`（zip 内含 `.pth` + `.index`） | <https://huggingface.co/FanFierik/MoQingxian> | `data/voice/models/晴岚/`（`qinglan.pth`、`qinglan.index`、`meta.json`） | `bootstrap.py` 自动下载并解压；仅本地使用，商用 / 分发需自行确认授权 |
| 内置 RVC 音色「晚星」 | `dishen0129/GemT` 的 `GemT.pth` + `added_IVF923_Flat_nprobe_1_My-Voice_v2.index` | <https://huggingface.co/dishen0129/GemT> | `data/voice/models/晚星/`（`wanxing.pth`、`wanxing.index`、`meta.json`） | 同上 |
| 参考声线换声（SoulX-Singer-SVC） | `Soul-AILab/SoulX-Singer` 的 `model-svc.pt`（约 2.6 GiB）；同仓 `model.pt`（约 2.6 GiB，SVS 用） | <https://huggingface.co/Soul-AILab/SoulX-Singer>（镜像 <https://hf-mirror.com/Soul-AILab/SoulX-Singer>） | `tools/soulx_singer/pretrained_models/SoulX-Singer/` | `hf download Soul-AILab/SoulX-Singer model-svc.pt --local-dir tools\soulx_singer\pretrained_models\SoulX-Singer`；预处理模型 `Soul-AILab/SoulX-Singer-Preprocess` 仅训练 / 预处理需要 |

预下载命令（PowerShell）：

```powershell
# Whisper small（引擎环境；首次会下载到用户目录的 huggingface 缓存）
$env:HF_ENDPOINT = "https://hf-mirror.com"
engine\venv_xpu\Scripts\python.exe -c "from faster_whisper import WhisperModel; WhisperModel('small')"

# RVC 基础模型 vec-768-layer-12.onnx / rmvpe.pt + 两套内置中文音色（先装好 .venv 的 rvc-python / onnxruntime / faiss-cpu / pyworld / praat-parselmouth / torchcrepe / av）
.venv\Scripts\python.exe tools\rvc\bootstrap.py

# SoulX-Singer-SVC 换声权重（默认先走 hf-mirror.com，失败回退 huggingface.co；hf 命令来自 pip install -U huggingface_hub）
$env:HF_ENDPOINT = "https://hf-mirror.com"
hf download Soul-AILab/SoulX-Singer model-svc.pt --local-dir tools\soulx_singer\pretrained_models\SoulX-Singer
```

---

## 四、快速开始（从零到能启动）

```powershell
git clone https://github.com/nook-nx/audio_flow.git
cd audio_flow

# 1) 对话模型配置：复制模板，填入自己的 Key（.env 已在 .gitignore 中，不会被提交）
Copy-Item .env.example .env
#    编辑 .env：CHAT_API_KEY / CHAT_BASE_URL / CHAT_MODEL（OpenAI 兼容协议）

# 2) 主后端环境（项目根 .venv）
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 可选：后期分轨（Demucs，权重见 3.2）
.venv\Scripts\python.exe -m pip install demucs
# 可选：RVC 换声（rvc-python 不装它自己的 fairseq 依赖）
.venv\Scripts\python.exe -m pip install --no-deps rvc-python==0.1.5
.venv\Scripts\python.exe -m pip install onnxruntime faiss-cpu pyworld praat-parselmouth torchcrepe av soundfile

# 3) 引擎环境（engine\venv_xpu，PyTorch XPU）
python -m venv engine\venv_xpu
engine\venv_xpu\Scripts\python.exe -m pip install -r engine\requirements-xpu.txt

# 4) 下载 ACE-Step 权重并转换、校验（详见「模型下载 3.1」）
engine\venv_xpu\Scripts\python.exe engine\fetch_models.py
engine\venv_xpu\Scripts\python.exe engine\convert_sft_bf16.py
engine\venv_xpu\Scripts\python.exe engine\model_contract.py verify

# 5) 构建前端
cd desktop
npm install
npm run build
cd ..

# 6) 启动：双击「启动 AudioFlow.bat」（缺 node_modules / dist 时会自动安装、构建）
```

- 后端入口由 Electron 主进程拉起（`python -m uvicorn interface.api:app`），会自动寻找项目根 `.venv\Scripts\python.exe`（也可用环境变量 `AUDIOFLOW_PYTHON` 显式指定解释器）。
- 首次渲染时 `engine/start_engine.py` 会用 `engine\venv_xpu\Scripts\python.exe` 拉起 `acestep.api_server`（模型按契约分阶段加载，启动需要几分钟）。

---

## 五、data/ 目录约定

`data/` 是运行时可写数据，**不入库**；运行后只有这 11 个固定目录，不再往根目录散放文件，路径一律从 `audio_agent/paths.py` 取。

| 目录 | 内容 |
| --- | --- |
| `projects/` | 工程（`<pid>/project.json`、`_bindings.json`） |
| `songs/` | 作品：每首歌一个目录，整条链路产物都在里面（`brief.json`、`nodes.json`、`codes/`、`render/`、`review/`、`master/`、`versions/`） |
| `jobs/` | 队列任务记录（`j_*.json`） |
| `library/` | 曲库（`index.json` + `<lib_id>/<hash>.wav` 入架副本） |
| `voice/` | 音色工坊：`models/` 音色、`datasets/` 训练集、`outputs/` 换声原始输出 |
| `renders/` | 后期换声成品（被作品库扫描成曲目） |
| `stems/` | 后期拆出的分轨（`<track_id>/vocals.wav`、`instrumental.wav`） |
| `exports/` | 导出成品（专辑混音等） |
| `chats/` | 对话备份（`backups/<pid>-<ts>.json`，清空对话前自动备份） |
| `state/` | 状态与配置：`audioflow.db`（消息库）、`albums.json`、`profile.json`、`presets.json`、`current_project.json`、`stems_bench.json` |
| `trash/` | 回收站（删除的工程 / 歌目录、清过的旧渲染、孤立旧分轨；「清空回收站」才真正释放） |

自动生成的临时 / 中间文件不要新增顶层目录：放 `state/`（配置 / 缓存）或 `songs/<sid>/`（歌的产物）里。

---

## 六、启动与校验

1. 双击 `启动 AudioFlow.bat`（Electron 桌面壳会拉起 `interface.api:app` 后端并托管 `desktop/dist`）。
2. 校验命令：

```bat
engine\venv_xpu\Scripts\python.exe engine\model_contract.py verify
.venv\Scripts\python.exe -m pytest tests -q --ignore=tests\test_ace_workflow.py
cd desktop && npm run build
```

---

## 七、说明

- **模型契约**：`engine/model_profiles.json` 只有 `sft-4b-bf16`（XL SFT BF16 + 4B LM），启动前 `model_contract.py verify` 校验权重存在性、大小下限与 BF16 类型；缺权重时拒绝启动，而不是静默降级或自动下载（`ACESTEP_AUTO_DOWNLOAD=0`）。
- **密钥不入库**：`.env`（对话模型 Key）已在 `.gitignore` 中；仓库里只有 `.env.example` 模板与测试用的假 Key。
- **运行中任务可中断**：`core/queue.py` 的取消会中断在跑任务（置 `cancel_requested` + 取消事件），引擎子进程会被 kill 并收掉 `acestep.api_server`，落 `cancelled` 回执。
- **音色训练**：`interface/voice.py` 的数据集 / 训练任务协议已就绪，训练命令需配 `AUDIOFLOW_RVC_TRAIN_CMD`。
- **旧聊天链路已删除**：`/api/chat*`、`/api/profile`、`/api/project/current`、`/api/song/status`、`/api/settings/chat-provider` 以及 `agent_chat / chatlog / song_chat / prompts` 模块均已移除；`/api/song/confirm` 保留（实现在 `interface/api.py`），`/api/core/*` 是唯一创作链路。
- **第三方模型授权**：ACE-Step、Whisper、Demucs、SoulX-Singer 遵循各自上游许可；RVC 内置音色（晴岚 / 晚星）来自 HuggingFace 社区模型，仅本地使用，商用 / 分发需自行确认授权。