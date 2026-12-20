"""配置加载：环境变量优先，其次项目根目录的本地 .env。

密钥只从环境变量 / .env 读取；本模块不打印、不落日志、不进异常文本。
不引入 python-dotenv，避免为读三行配置多一个依赖。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .errors import AgentError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def env_file() -> Path:
    """`.env` 的位置。每次现算而不是模块级常量：测试与打包版都要能改它，
    而模块级常量在 import 那一刻就定死了，改环境变量不会生效。"""
    override = os.getenv("AUDIOFLOW_ENV_FILE", "").strip()
    return Path(override) if override else PROJECT_ROOT / ".env"


def load_dotenv(path: Path | None = None) -> None:
    """把 .env 里的键补进 os.environ（已存在的环境变量优先）。"""
    target = path or env_file()
    if not target.exists():
        return
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class DeepSeekConfig:
    """OpenAI 兼容的对话接口配置（默认给 DeepSeek 的地址，可换任意厂商）。

    api_key 不参与 repr，防止误打印泄密。历史环境变量名沿用 DEEPSEEK_*，
    同时认 CHAT_* 这组通用名，填哪一套都行。
    """

    api_key: str = field(repr=False)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    timeout: float = 30.0

    def __post_init__(self) -> None:
        if not self.api_key.strip():
            raise AgentError("CHAT_API_KEY 不能为空")
        if not self.base_url.startswith(("http://", "https://")):
            raise AgentError("CHAT_BASE_URL 必须是 http(s) URL")
        if not self.model.strip():
            raise AgentError("CHAT_MODEL 不能为空")

    def masked_key(self) -> str:
        """只在需要向用户显示配置时调用。"""
        key = self.api_key
        return f"{key[:6]}...{key[-4:]}" if len(key) > 10 else "***"


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def deepseek_config(*, required: bool = True) -> DeepSeekConfig | None:
    """读取对话模型配置。缺 key 时 required=True 显式报错，不静默换 provider。"""
    load_dotenv()
    key = _env("CHAT_API_KEY", "DEEPSEEK_API_KEY")
    if not key:
        if required:
            raise AgentError(
                "缺少对话模型 API Key：请在设置页填接口地址、模型名和 Key，"
                "或在本项目 .env 配置 CHAT_API_KEY。推理层不会在缺配置时静默换成 mock。"
            )
        return None
    return DeepSeekConfig(
        api_key=key,
        base_url=_env("CHAT_BASE_URL", "DEEPSEEK_BASE_URL", default="https://api.deepseek.com"),
        model=_env("CHAT_MODEL", "DEEPSEEK_MODEL", default="deepseek-flash"),
        timeout=float(_env("CHAT_TIMEOUT", "DEEPSEEK_TIMEOUT", default="30")),
    )
