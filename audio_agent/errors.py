"""智能体异常：失败一律显式，禁止静默降级。

只留一个异常类型：调用方能抓住的只有“这一步没成功，原因在这句话里”。
以前还分 ToolUnavailable / CapabilityNotFound 等四个子类，全仓没有任何一处
按类型分支，等于四个名字加四段注释，删掉不损失任何行为。
"""
from __future__ import annotations


class AgentError(Exception):
    """智能体主路径失败。不得被吞掉，不得静默换路径。"""
