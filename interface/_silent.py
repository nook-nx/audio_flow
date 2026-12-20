"""让后端拉起的每个子进程都静默：不在桌面上弹控制台窗口。

桌面壳（Electron）是 GUI 进程，本身没有控制台可继承。它 spawn 出来的
uvicorn 又是用 windowsHide 起的，于是 uvicorn 再 spawn 引擎 python / ffmpeg /
ASR 时，Windows 会给每个控制台程序新建一个黑窗——用户坐在那儿看歌，屏幕上
一个个控制台往外冒。

这里在进程级给 subprocess.run / Popen 统一补 CREATE_NO_WINDOW。显式要求
分离进程（DETACHED_PROCESS）的调用跳过：这两个标志互斥，混用会让 Popen 直接
抛 ValueError。
"""
from __future__ import annotations

import subprocess

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DETACHED = getattr(subprocess, "DETACHED_PROCESS", 0)


def install() -> None:
    """幂等安装；非 Windows 上什么也不做。"""
    if not _NO_WINDOW or getattr(subprocess, "_audioflow_silent", False):
        return

    original_run = subprocess.run
    original_popen = subprocess.Popen

    def _apply(kwargs: dict) -> None:
        flags = int(kwargs.get("creationflags") or 0)
        if flags & _DETACHED:
            return
        kwargs["creationflags"] = flags | _NO_WINDOW

    def silent_run(*args, **kwargs):
        _apply(kwargs)
        return original_run(*args, **kwargs)

    class SilentPopen(original_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            _apply(kwargs)
            super().__init__(*args, **kwargs)

    subprocess.run = silent_run  # type: ignore[assignment]
    subprocess.Popen = SilentPopen  # type: ignore[assignment]
    subprocess._audioflow_silent = True  # type: ignore[attr-defined]
