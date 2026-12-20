"""运行期可写目录：源码树里是 `./data`，装成桌面应用后是用户数据目录。

打包后的程序目录（`Program Files`）是只读的：歌曲项目、渲染产物都不能
往那里写，否则第一次跑就 `PermissionError`——而且看起来像"智能体坏了"。
所以落盘的路径一律从这里取，不再出现 `parents[1]/"data"`。

用函数而不是常量：测试里改 `AUDIOFLOW_DATA_DIR` 之后不必重新导入模块，
与 `_audio_roots()` 同一个理由。

data/ 下的目录是固定的这几项，新代码不要再往根目录散放文件：

    projects/   工程（project.json、_bindings.json）
    songs/      每首歌一个目录：brief / codes / render / review / master / versions…
    jobs/       队列任务记录（j_*.json）
    library/    曲库（index.json + 音频副本）
    voice/      音色工坊：models/ 音色、datasets/ 训练集、outputs/ 换声原始输出
    renders/    后期换声成品（被作品库扫描）
    stems/      后期拆出的分轨（stems/<track_id>/vocals.wav、instrumental.wav）
    exports/    导出成品（专辑混音等，不被作品库扫描）
    chats/      对话备份（backups/<pid>-<ts>.json）
    trash/      回收站
    state/      状态与配置（audioflow.db、albums.json、profile.json、presets.json、current_project.json）
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    """可写数据根目录。环境变量优先（桌面壳会指到 userData）。"""
    raw = os.environ.get("AUDIOFLOW_DATA_DIR", "").strip()
    return Path(raw).expanduser() if raw else PROJECT_ROOT / "data"


def songs_dir() -> Path:
    """作品目录：一首歌一个文件夹，整条链路的产物都在里面。"""
    return data_dir() / "songs"


def jobs_dir() -> Path:
    return data_dir() / "jobs"


def library_dir() -> Path:
    return data_dir() / "library"


def voice_dir() -> Path:
    return data_dir() / "voice"


def voice_models_dir() -> Path:
    return voice_dir() / "models"


def voice_datasets_dir() -> Path:
    return voice_dir() / "datasets"


def voice_outputs_dir() -> Path:
    return voice_dir() / "outputs"


def renders_dir() -> Path:
    return data_dir() / "renders"


def stems_dir() -> Path:
    return data_dir() / "stems"


def exports_dir() -> Path:
    """导出的成品（专辑混音等），不进作品库扫描。"""
    return data_dir() / "exports"


def chats_dir() -> Path:
    return data_dir() / "chats"


def chat_backups_dir() -> Path:
    return chats_dir() / "backups"


def trash_dir() -> Path:
    return data_dir() / "trash"


def state_dir() -> Path:
    return data_dir() / "state"


def state_file(name: str) -> Path:
    """data/state/ 下的一个状态文件（db 或 json）。"""
    return state_dir() / name