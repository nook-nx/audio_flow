"""AgentState — ACE 工具链最小工作台。

V1 的节点工具只读两样：这次要处理的文件在 `artifacts` 里，事件写第几轮。
其余旧的目标画像、感知报告、人机闸口状态都已不在主链。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentState:
    intent: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
