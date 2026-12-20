"""把 ACE-Step 的 REST 服务拉起来，并等到模型真的可用。

为什么要单独一层：渲染是"一段一次子进程"，但模型加载要好几分钟。每次渲染
都重新加载等于把一首歌的等待时间乘以段数。这里保证服务常驻——第一次调用
启动它，后面的调用直接复用。

设备策略：先按 XPU 起；如果进程在加载阶段就死了（驱动/显存不满足），落到
CPU 再起一次。落哪个设备要写在返回值和日志里，不能让人以为一直在用显卡。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from model_contract import ModelContractError, active_profile, require_profile, runtime_env

ROOT = Path(__file__).resolve().parent
HOST = os.environ.get("ACESTEP_API_HOST", "127.0.0.1")
PORT = int(os.environ.get("ACESTEP_API_PORT", "8001"))
BASE_URL = os.environ.get("ACESTEP_API_URL", f"http://{HOST}:{PORT}")
LOG_DIR = ROOT / "logs"


def _api(path: str, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None
    data = payload.get("data") if isinstance(payload, dict) else None
    return data if isinstance(data, dict) else None


def server_health(timeout: float = 3.0) -> dict | None:
    """服务在不在、模型加载完没有。没起来返回 None。"""
    return _api("/health", timeout=timeout)


def _wait_ready(proc: subprocess.Popen | None, wait_s: float) -> bool:
    deadline = time.time() + wait_s
    while time.time() < deadline:
        info = server_health()
        if info and info.get("models_initialized"):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(3)
    return bool((server_health() or {}).get("models_initialized"))


def _engine_python() -> str:
    """选真正装了 XPU 依赖的解释器。

    应用后端跑在 .venv 里（只有 FastAPI 依赖），不能拿它的 sys.executable
    去起 acestep，否则会缺 loguru/torch-xpu。优先显式环境变量，其次
    engine/venv_xpu。
    """
    configured = os.environ.get("ACESTEP_ENGINE_PYTHON", "").strip()
    if configured and Path(configured).is_file():
        return configured
    venv = ROOT / "venv_xpu"
    candidate = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if candidate.is_file():
        return str(candidate)
    return sys.executable


def _spawn(device: str) -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"api_server_{device}.log"
    # 模型名只认契约，不在启动函数里再写一份默认值。
    try:
        profile = require_profile(active_profile(), ROOT / "checkpoints")
    except ModelContractError as exc:
        log_path.write_text(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 模型契约不满足，拒绝启动\n{exc}\n",
            encoding="utf-8",
        )
        raise
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    # 契约值覆盖进程环境：换模型要改契约，不能在 shell 里临时 export 一个
    # 别的名字，让下一次启动又变成另一套。
    env.update(runtime_env(profile))
    env.update({
        "PYTORCH_DEVICE": device,
        "ACESTEP_NO_INIT": "false",
        "ACESTEP_DOWNLOAD_SOURCE": "modelscope",
        "ACESTEP_AUTO_DOWNLOAD": "0",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCH_COMPILE_BACKEND": "eager",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "SYCL_CACHE_PERSISTENT": "1",
        "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "1",
    })
    creation = 0
    breakaway = 0
    if sys.platform == "win32":
        # CREATE_NO_WINDOW 才是“别在桌面弹黑窗”；DETACHED_PROCESS 只是脱离控制台，
        # 控制台程序没了控制台，Windows 反而会给它新建一个窗口。
        creation = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        # 计划任务结束后，同 job 内的子进程会被一起收掉：日志里服务明明
        # ready 过，任务一退出 /health 就连接被拒。让引擎进程脱离 job。
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    handle = open(log_path, "a", encoding="utf-8")
    handle.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} device={device} =====\n")
    handle.flush()
    cmd = [
        _engine_python(), "-u", "-m", "acestep.api_server",
        "--host", HOST, "--port", str(PORT),
        "--download-source", "modelscope",
    ]
    kwargs = dict(cwd=str(ROOT), env=env, stdout=handle,
                  stderr=subprocess.STDOUT)
    try:
        return subprocess.Popen(cmd, creationflags=creation | breakaway, **kwargs)
    except OSError:
        # 某些 job 不允许 breakaway，退回到普通分离进程。
        return subprocess.Popen(cmd, creationflags=creation, **kwargs)


STATE_FILE = LOG_DIR / "engine_state.json"


def _remember_device(device: str) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps({"device": device}), encoding="utf-8")


def _recall_device() -> str:
    try:
        return str(json.loads(STATE_FILE.read_text(encoding="utf-8")).get("device") or "unknown")
    except (OSError, json.JSONDecodeError):
        return "unknown"


def _health_matches_contract(info: dict, profile: dict) -> bool:
    """服务里正在跑的模型必须是契约这一套；否则不拿它渲染。"""
    runtime = runtime_env(profile)
    want_dit = runtime.get("ACESTEP_CONFIG_PATH", "")
    want_lm = runtime.get("ACESTEP_LM_MODEL_PATH", "")
    got_dit = str(info.get("loaded_model") or "")
    got_lm = str(info.get("loaded_lm_model") or "")
    if want_dit and want_dit not in got_dit and got_dit not in want_dit:
        return False
    # split 模式下渲染服务本来就不加载 LM（codes 由上一阶段单独生成），
    # 健康检查只认 DiT；together 模式仍然要求 LM 在同一个进程里。
    if (profile.get("loading") or {}).get("mode") == "split":
        return True
    if want_lm and want_lm not in got_lm:
        return False
    return True


def stop_server(timeout: float = 20.0) -> None:
    """停掉本引擎的 ACE 服务进程，给换模型/清理腾出显存。

    完整 SFT 链路允许 4B LM 与 XL SFT DiT 同驻留（LM CPU offload）；停服务用于
    显式换模型和清理显存，不能靠“等服务自己卸载”。
    """
    try:
        import psutil
    except ImportError:
        return
    victims = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "acestep.api_server" in cmdline:
            victims.append(proc)
    for proc in victims:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    deadline = time.time() + timeout
    while time.time() < deadline and any(p.is_running() for p in victims):
        time.sleep(0.5)
    for proc in victims:
        try:
            if proc.is_running():
                proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    deadline = time.time() + 10
    while time.time() < deadline:
        if server_health(timeout=1.0) is None:
            return
        time.sleep(0.5)


def ensure_server(wait_s: float = 900.0) -> dict:
    """返回 {base_url, device, reused}。模型没就绪就抛错，不返回半个服务。"""
    profile = active_profile()
    # 本项目只有两条合法的加载方式：
    #   split   —— 16.5GiB 的卡：codes 阶段 LM 独占 XPU，渲染阶段 DiT 独占 XPU；
    #   together—— 大显存卡：LM + DiT 同驻留。
    # api_server 没有 sequential_unload 实现，别的一律拒绝，不假装它会自动卸载。
    mode = (profile.get("loading") or {}).get("mode")
    if mode not in {"split", "together"}:
        raise RuntimeError(
            "模型契约只支持 sft-4b-bf16（split / together）；"
            f"当前 profile 的 loading.mode={mode!r}，拒绝启动。"
        )
    info = server_health()
    if info and info.get("models_initialized"):
        if not _health_matches_contract(info, profile):
            raise RuntimeError(
                "当前引擎加载的不是契约模型："
                f"loaded_model={info.get('loaded_model')!r}, "
                f"loaded_lm_model={info.get('loaded_lm_model')!r}；"
                f"契约要求 {runtime_env(profile)}。先卸掉旧服务再启动。"
            )
        device = _recall_device()
        if device == "unknown":
            # Reused servers are always the XPU service; the state file is only
            # missing when a server was started by hand outside start_engine.
            device = "xpu"
            _remember_device(device)
        return {"base_url": BASE_URL, "device": device, "reused": True}
    if info:
        # 服务在，可能还在加载模型：等它，不重复起第二个。
        if _wait_ready(None, wait_s):
            ready = server_health() or {}
            if not _health_matches_contract(ready, profile):
                raise RuntimeError(
                    "服务就绪了，但加载的不是契约模型："
                    f"loaded_model={ready.get('loaded_model')!r}, "
                    f"loaded_lm_model={ready.get('loaded_lm_model')!r}"
                )
            device = _recall_device()
            if device == "unknown":
                device = "xpu"
                _remember_device(device)
            return {"base_url": BASE_URL, "device": device, "reused": True}
        raise RuntimeError(f"服务在 {BASE_URL} 有响应，但 {wait_s:.0f}s 内模型未就绪")

    proc = _spawn("xpu")
    if _wait_ready(proc, min(wait_s, 600.0)):
        _remember_device("xpu")
        return {"base_url": BASE_URL, "device": "xpu", "reused": False}

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()

    # 用户约束：ACE 必须跑在 XPU 上。CPU 回退会悄悄改掉执行设备，
    # 默认关闭；只有显式设置 ACESTEP_ALLOW_CPU_FALLBACK=1 才允许。
    allow_cpu = os.environ.get("ACESTEP_ALLOW_CPU_FALLBACK", "").strip().lower() in (
        "1", "true", "yes",
    )
    if not allow_cpu:
        raise RuntimeError(
            "ACE XPU 服务未就绪；按约束不回退 CPU。"
            f"看日志：{LOG_DIR / 'api_server_xpu.log'}"
        )

    proc = _spawn("cpu")
    if _wait_ready(proc, wait_s):
        _remember_device("cpu")
        return {"base_url": BASE_URL, "device": "cpu", "reused": False}

    log_hint = LOG_DIR / "api_server_cpu.log"
    raise RuntimeError(
        "ACE-Step 服务起不来（XPU 与 CPU 都失败）。"
        f"看日志：{LOG_DIR / 'api_server_xpu.log'}、{log_hint}"
    )


if __name__ == "__main__":
    print(json.dumps(ensure_server(), ensure_ascii=False))
