"""定位"跑得动旧项目脚本"的解释器与引擎根目录。

三处工具（分轨、ASR 回读、旋律生成）都要回答同一个问题：用哪个 python、
在哪个根目录下执行旧项目的验证过的脚本。答案来自宿主探测，不来自硬编码路径
——换一台机器、换一个 venv，扫描结果就变了，硬编码只会得到"文件不存在"。

不提供"找不到就用当前解释器"的兜底：当前解释器没有 torch-xpu / faster-whisper，
用它跑出来的是 ImportError 而不是结果。缺能力就显式报错。
"""
from __future__ import annotations

from pathlib import Path

from ...errors import AgentError
from ...probes.host_probe import HostProfile


def engine_python_and_root(host: HostProfile) -> tuple[str, Path]:
    """返回 (引擎解释器, 引擎根目录)；找不到就抛错。"""
    acc = host.best_accelerator
    if acc is None:
        raise AgentError("没有可用的加速后端——无法调用本机引擎，也不假装能调")
    scripts = [a for a in host.assets if a.kind == "script"]
    if not scripts:
        raise AgentError("本机未发现引擎脚本，无法定位引擎根目录")
    root = Path(scripts[0].path).parents[1]
    if not root.is_dir():
        raise AgentError(f"引擎根目录不存在：{root}")
    return acc.python, root
