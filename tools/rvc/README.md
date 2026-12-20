# 内置 RVC 音色

`infer.py` 是 AudioFlow 的本地换声入口，`interface/voice.py` 直接调用它，不再依赖
RVC WebUI 或 `rvc-python` 的下载器。

## 组成

- `base/vec-768-layer-12.onnx`：ContentVec 内容编码器，替代 fairseq HuBERT；
- `runtime/base_model/rmvpe.pt`：RMVPE 音高；
- `tools/rvc/runtime/configs`：rvc-python 的模型结构配置；
- `data/voice_models/<音色>/`：`.pth` + `.index` + `audition.wav` + `meta.json`。

## 已内置

| 名称 | 标签 | 试听变调 |
| --- | --- | --- |
| 晴岚 | 女声 · 清亮 | 0 |
| 晚星 | 女声 · 成熟 | 0 |

两套都是中文演唱模型：`晴岚` 来自 `FanFierik/MoQingxian`（中文虚拟歌手，咬字清晰），
`晚星` 来自 `dishen0129/GemT`（中文女声）。`meta.json` 里记录了来源和授权提示；
内置试听只用于选音色，不写入工程，实际换声在后期调校。

试听和换声默认检索比例都是 25%，优先保留中文咬字；调到 75% 会更像目标音色，但
容易出现把“呆”唱成“呗/对”的问题。男声模型暂时撤掉，不再用咬字坏的模型占位。

`audition.wav` 是一段 7.8 秒、两句歌词的试听，不参与换声任务；后期调校里选择音色后
才会对整首歌做 RVC。

## 新机器恢复

```bash
# 1. 依赖（rvc-python 不装它自己的 fairseq 依赖）
uv pip install --python .venv/Scripts/python.exe --no-deps rvc-python==0.1.5
uv pip install --python .venv/Scripts/python.exe onnxruntime faiss-cpu pyworld praat-parselmouth torchcrepe av soundfile

# 2. 下载基础模型和三套音色，并生成试听
.venv/Scripts/python.exe tools/rvc/bootstrap.py
```

模型权重不提交到 Git；`data/` 已在 `.gitignore` 中。Windows 下 `faiss` 不认中文路径，
`infer.py` 会把 `.index` 复制到临时 ASCII 路径再加载。
