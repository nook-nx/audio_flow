"""v2 内核接口：工程 / 歌曲 / 任务 / 事件。

与老接口并存，路径都在 /api/core 下，前端切过来之前互不影响。
读接口随时可用；真正派活（POST /jobs）要求开 AF_CORE_EXEC=1，避免新旧两条通道同时抢 XPU。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core import EventBus, JobCancelled, JobQueue, Store
from core.events import format_sse
from engine_bridge import EngineBridge

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATA = Path(
    os.environ.get("AF_DATA_DIR")
    or os.environ.get("AUDIOFLOW_DATA_DIR")
    or (_PROJECT_ROOT / "data")
)

store = Store(_DATA)
bus = EventBus()
bridge = EngineBridge(_DATA / "songs")
queue = JobQueue(bus, persist_dir=_DATA / "jobs")

# ── 旧店铺工程 id ↔ core 工程 绑定 ──────────────────────────────
# 旧页传的“店铺工程 id”实际就是 song_id；core 工程是 p_ 开头、可挂多首歌。
# 绑定表只增不删、原子写。解析顺序：绑定表 → 扫描现有工程 → 都没有才新建一次。
_BINDINGS_PATH = _DATA / "projects" / "_bindings.json"
_shop_lock = threading.RLock()


def _load_bindings() -> dict[str, Any]:
    row = store.read_json(_BINDINGS_PATH, {})
    return row if isinstance(row, dict) else {}


def _save_bindings(row: dict[str, Any]) -> None:
    store.write_json(_BINDINGS_PATH, row)


def _scan_project_by_song(song_id: str) -> str:
    if not song_id:
        return ""
    for folder in store.projects_dir.iterdir():
        if not folder.is_dir() or folder.name.startswith("_"):
            continue
        project = store.get_project(folder.name)
        if project and song_id in project.songs:
            return project.id
    return ""


_FRAGMENT = re.compile(r"^[0-9a-f]{6,24}$")


def _song_real_title(sid: str) -> str:
    """歌名：song.json → brief.json → song_title；id 片段一律不算标题。"""
    if not sid:
        return ""
    meta = store.get_song(sid)
    brief = store.read_json(store.song_dir(sid) / "brief.json", {}) or {}
    candidates: list[str] = []
    if meta and meta.title:
        candidates.append(str(meta.title))
    if brief.get("title"):
        candidates.append(str(brief["title"]))
    candidates.append(store.song_title(sid))
    for title in candidates:
        title = title.strip()
        if not title or _FRAGMENT.match(title):
            continue
        if title == sid or title.startswith(sid[:8]):
            continue
        return title
    return ""


def resolve_shop(shop_id: str, title: str = "") -> tuple[str, str]:
    """把旧店铺工程 id 稳定映射到唯一一个 core 工程；返回 (project_id, song_id)。"""
    shop = (shop_id or "").strip()
    with _shop_lock:
        # 本来就是 core 工程 id：原样放行。
        if shop.startswith("p_") and store.get_project(shop):
            return shop, ""
        bindings = _load_bindings()
        bound = bindings.get(shop)
        if isinstance(bound, dict):
            pid = str(bound.get("project_id") or "")
            if pid and store.get_project(pid):
                return pid, str(bound.get("song_id") or shop)
        pid = _scan_project_by_song(shop)
        real_title = (title or "").strip() or _song_real_title(shop)
        if not pid:
            # 都没命中：只新建一次工程，复用已存在的 data/songs/<song_id> 目录。
            project = store.create_project(real_title or "未命名工程")
            store.create_song(project.id, real_title, sid=shop)
            pid = project.id
        else:
            # 旧工程标题若被写成 id 片段，按真实歌名纠正（修数据，不清内容）。
            project = store.get_project(pid)
            if project is not None and real_title:
                old = str(project.title or "").strip()
                if not old or _FRAGMENT.match(old) or old.startswith(shop[:8]):
                    project.title = real_title
                    store.save_project(project)
        bindings[shop] = {"project_id": pid, "song_id": shop, "bound_at": time.time()}
        _save_bindings(bindings)
        return pid, shop


def resolve_shop_read(shop_id: str) -> str:
    """只读解析：绑定表 / 扫描命中才返回，绝不为此新建工程。"""
    shop = (shop_id or "").strip()
    if not shop:
        return ""
    if shop.startswith("p_") and store.get_project(shop):
        return shop
    bindings = _load_bindings()
    bound = bindings.get(shop)
    if isinstance(bound, dict):
        pid = str(bound.get("project_id") or "")
        if pid and store.get_project(pid):
            return pid
    return _scan_project_by_song(shop)


def backfill_legacy(pid: str, shop_id: str) -> int:
    """首绑时把老聊天记录一次性回填进 core chat.json；幂等，重复调用不重复追加。"""
    shop = (shop_id or "").strip()
    if not shop:
        return 0
    legacy_path = _DATA / "chats" / f"{shop}.json"
    if not legacy_path.exists():
        return 0
    legacy = store.read_json(legacy_path, [])
    if not isinstance(legacy, list) or not legacy:
        return 0
    with _shop_lock:
        current = store.messages(pid)
        # 条数已经不少于老记录就不再回填：core 后续自己追加的消息不算重复。
        if len(current) >= len(legacy):
            return 0
        rows: list[dict[str, Any]] = []
        for item in legacy:
            if not isinstance(item, dict):
                continue
            role = item.get("role") if item.get("role") in ("user", "assistant") else "assistant"
            row: dict[str, Any] = {
                "role": role,
                "text": str(item.get("content") or ""),
                "at": float(item.get("at") or time.time()),
            }
            if item.get("lyrics"):
                row["lyrics"] = str(item["lyrics"])
            audio = str(item.get("audio") or "")
            if audio:
                row["attachments"] = [audio]
            rows.append(row)
        store.write_messages(pid, (rows + current)[-400:])
        return len(rows)


def _raise_if_cancelled(job) -> None:
    """执行器在节点之间/关键写入前的统一中断检查点。"""
    event = getattr(job, "cancel_event", None)
    if event is not None and event.is_set():
        raise JobCancelled("用户中断")


def _run_demo(job, report):
    """小样：没词就先写词，再按给定秒数跑一版。一个 job 里做完，不拆两句。"""
    from core import lyrics as lyric_tool
    from core.domain import make_job

    _raise_if_cancelled(job)
    folder = store.song_dir(job.song_id)
    brief = store.read_json(folder / "brief.json", {}) or {}
    params = dict(job.params or {})
    lyrics = str(brief.get("lyrics") or params.get("lyrics") or "").strip()
    if not lyrics:
        report("lyrics")
        song = store.get_song(job.song_id)
        compose_kwargs = dict(
            prompt=str(params.get("prompt") or ""),
            title=(song.title if song and song.title else str(params.get("title") or "")),
            style=str(params.get("style") or ""),
            bpm=int(params.get("bpm") or 96),
        )
        event = getattr(job, "cancel_event", None)
        if event is None:
            out = lyric_tool.compose(**compose_kwargs)
        else:
            # 写词是一次阻塞的模型调用：放旁路线程等，用户按「中断」立刻收工
            box: dict[str, Any] = {}

            def _work() -> None:
                try:
                    box["out"] = lyric_tool.compose(**compose_kwargs)
                except BaseException as exc:  # noqa: BLE001 - 旁路线程异常带回主线程
                    box["err"] = exc

            worker = threading.Thread(target=_work, name="af-demo-lyrics", daemon=True)
            worker.start()
            while worker.is_alive():
                worker.join(timeout=0.2)
                if event.is_set():
                    raise JobCancelled("用户中断")
            if "err" in box:
                raise box["err"]
            out = box["out"]
        _raise_if_cancelled(job)  # 词写完时已被中断：别落盘、别开唱
        lyric_tool.save(folder, title=out["title"], lyrics=out["lyrics"],
                        style=str(params.get("style") or ""), bpm=int(params.get("bpm") or 96),
                        store=store, intent=str(params.get("title") or out["title"]))
        brief = store.read_json(folder / "brief.json", {}) or {}
        lyrics = str(brief.get("lyrics") or "")
    inner = make_job("start", job.song_id, job.project_id, {
        "lyrics": lyrics,
        "title": str(brief.get("title") or params.get("title") or ""),
        "style": str(brief.get("style") or params.get("style") or ""),
        "bpm": int(brief.get("bpm") or params.get("bpm") or 96),
        "duration": float(params.get("duration") or 30),
        "stop_after": "review",
    })
    # 小样的内层 start 也要挂上同一个中断信号，否则在渲染阶段按「中断」杀不掉引擎
    inner.cancel_event = getattr(job, "cancel_event", None)
    return bridge.execute(inner, report)


def _review_dismiss_path(sid: str) -> Path:
    return store.song_dir(sid) / "review.dismiss.json"


def _review_code(issue: dict[str, Any]) -> str:
    evidence = str(issue.get("evidence") or "")
    digest = hashlib.sha1(evidence.encode("utf-8")).hexdigest()[:6]
    return f"{issue.get('area') or 'review'}:{issue.get('action') or 'review'}:{digest}"


def _review_state(sid: str) -> dict[str, Any]:
    """评审真实状态：读最新 review 产物 + master 节点，处置留痕单独存盘。

    前端不再从 attachments 里猜有没有警告；这里给出 verdict / 未处置警告 /
    master 是否已出 / 是否被拦截。已 dismissed 的 code 不再重复弹。
    """
    folder = store.song_dir(sid)
    base: dict[str, Any] = {
        "song_id": sid,
        "title": _song_real_title(sid),
        "status": "missing",
        "blocking": False,
        "warnings": [],
        "all_warnings": [],
        "master": {"present": False, "audio": ""},
        "dismissed": [],
    }
    if not folder.exists():
        return base
    review_dir = folder / "review"
    reviews = sorted(
        (review_dir.glob("*.json")) if review_dir.exists() else [],
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    reviews = [path for path in reviews if not path.name.endswith(".metrics.json")]
    review = store.read_json(reviews[0], {}) if reviews else {}
    if review:
        base["status"] = str(review.get("verdict") or "unknown")
    nodes = store.read_json(folder / "nodes.json", {}) or {}
    master_node = (nodes.get("nodes") or {}).get("master") or {}
    master_out = str(master_node.get("output") or "")
    base["master"] = {"present": bool(master_out), "audio": master_out}

    dismiss = store.read_json(_review_dismiss_path(sid), {"codes": []}) or {}
    dismissed = set(str(code) for code in (dismiss.get("codes") or []))
    base["dismissed"] = sorted(dismissed)

    issues = review.get("issues") or review.get("warnings") or []
    warnings: list[dict[str, Any]] = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        detail = issue.get("detail")
        warnings.append({
            "code": _review_code(issue),
            "area": str(issue.get("area") or ""),
            "action": str(issue.get("action") or ""),
            "severity": str(issue.get("severity") or "warning"),
            "text": str(issue.get("evidence") or ""),
            "hint": str(detail) if isinstance(detail, dict) else "",
            "resolved": _review_code(issue) in dismissed,
        })
    base["all_warnings"] = warnings
    base["warnings"] = [item for item in warnings if not item["resolved"]]
    base["blocking"] = any(
        item["severity"] == "blocking" and not item["resolved"] for item in warnings
    )
    return base


def _run_stems(job, report):
    """伴奏：把已经出过的那一版拆成人声/伴奏，给伴奏文件。"""
    from audio_agent.events import EventLog
    from audio_agent.state import AgentState
    from audio_agent.tools.loaders.stems import StemSplitTool

    audio = str((job.params or {}).get("audio") or "")
    if not audio:
        raise RuntimeError("要拆伴奏，但这条任务没带音频")
    _raise_if_cancelled(job)
    report("stems")
    state = AgentState(intent="", artifacts={"audio_path": audio})
    out = StemSplitTool().execute(
        state,
        {"output_dir": str(store.song_dir(job.song_id) / "stems"),
         "_cancel": getattr(job, "cancel_event", None)},
        EventLog(),
    )
    if out.get("_cancelled"):
        raise JobCancelled("用户中断")
    if out.get("_unavailable"):
        raise RuntimeError(str(out.get("_reason") or "分轨不可用")[:200])
    return {"audio": str(out.get("accompaniment_path") or ""),
            "vocal": str(out.get("vocal_path") or ""), "source": audio}


def _executor(job, report):
    """单通道执行：一次只跑一个 Job。写词/小样/拆伴奏也排在同一条通道里。"""
    _raise_if_cancelled(job)
    if job.action == "lyrics":
        from core import lyrics

        return lyrics.run(job, store, report)
    if job.action == "demo":
        return _run_demo(job, report)
    if job.action == "stems":
        return _run_stems(job, report)
    return bridge.execute(job, report)


def _sweep_timing(job, result: dict, report=None) -> None:
    """这一单落地后的时间轴维护：改词即作废，出成品即补建。

    挂在 job 成功返回之后（不是等 job.status 变 done——那一刻还没发生）。
    转写在后台跑、不拖交付：任务完成先把成品交出去，轴好了再推一条
    timing.ready，让播放卡原地从静态词升级成滚动。
    """
    from interface import lyrics_timing

    folder = store.song_dir(job.song_id)
    if not folder.is_dir():
        return
    if job.action == "lyrics":
        lyrics_timing.invalidate(folder)
        return
    audio = str((result or {}).get("audio") or "")
    if not audio or not Path(audio).is_file():
        return
    brief = store.read_json(folder / "brief.json", {}) or {}
    key = store.read_json(folder / "dirkey.json", {}) or {}
    lyrics = str(brief.get("lyrics") or key.get("lyrics") or "").strip()
    if not lyrics:
        return
    try:
        state = lyrics_timing.ensure_async(folder, Path(audio), lyrics)
    except Exception:
        return
    if state == "ready":
        bus.publish("timing.ready", {"song_id": job.song_id, "audio": audio})
        return

    def wait() -> None:
        for _ in range(180):
            time.sleep(2)
            try:
                if lyrics_timing.status(folder)["state"] == "ready":
                    bus.publish("timing.ready", {"song_id": job.song_id, "audio": audio})
                    return
            except Exception:
                return

    threading.Thread(target=wait, name="af-timing-watch", daemon=True).start()


def _executor_wrapped(job, report):
    result = _executor(job, report)
    try:
        # 只在成功时维护；失败单的中间产物不做时间轴，别把半成品当成品。
        _sweep_timing(job, result or {}, report)
    except Exception:
        pass
    return result


queue.set_executor(_executor_wrapped)
EXEC_ENABLED = os.environ.get("AF_CORE_EXEC", "1") != "0"


_ACTION_WORD = {"start": "整版渲染", "tune": "改版", "master": "母带",
                "lyrics": "写词", "demo": "小样", "stems": "分轨"}


def _cancelled_receipt(job) -> str:
    """正在跑的任务被中断后补进对话的回执（规则文本，不再过模型编原因）。"""
    title = _song_real_title(job.song_id)
    name = f"《{title}》" if title else "这首歌"
    what = _ACTION_WORD.get(job.action, "任务")
    return f"已中断{name}这单{what}，没跑完的步骤作废，之前出的版本都还在。要接着做，跟我说一声就行。"


def _watch_jobs() -> None:
    """任务跑完后，把结果作为一条新消息补进对话。

    提交那一刻只能回“排在队里”；真正的“出来了/没跑成”发生在之后。
    没有这条，气泡会永远停在“正在写”，人不知道它死没死。
    """
    from core import nlu

    mapping = {"start": "start", "tune": "tune", "master": "master",
               "lyrics": "write_lyrics", "demo": "demo", "stems": "stems"}
    sub = bus.subscribe()
    while True:
        try:
            item = sub.get(timeout=60)
        except Exception:
            continue
        kind = str(item.get("type") or "")
        if kind not in {"job.done", "job.failed", "job.cancelled"}:
            continue
        row = item.get("job") or {}
        job = queue.job(str(row.get("id") or ""))
        if job is None:
            continue
        if kind == "job.cancelled":
            # 正在跑的那单被用户中断：补一条回执收尾；排队撤单不在这报（对话里的撤单回复已经说了）
            if not item.get("interrupted"):
                continue
            try:
                rows = store.messages(job.project_id)
                if any(str(r.get("job_id") or "") == job.id
                       and str(r.get("status") or "") == "cancelled"
                       for r in rows):
                    continue
                store.append_message(job.project_id, "assistant", _cancelled_receipt(job),
                                     job_id=job.id, song_id=job.song_id,
                                     status="cancelled", options=[], attachments=[], lyrics="")
                bus.publish("chat.appended", {"project_id": job.project_id, "job_id": job.id})
            except Exception:
                pass
            continue
        try:
            rows = store.messages(job.project_id)
            if any(str(row.get("job_id") or "") == job.id
                   and str(row.get("status") or "") in {"done", "failed", "cancelled", "cancel"}
                   for row in rows):
                continue
            plan = {"intent": mapping.get(job.action, "chat"), "song_id": job.song_id,
                    "project_id": job.project_id, "params": job.params or {},
                    "ask": "", "options": [], "blocked": "", "note": ""}
            # 收尾轮：把结果再喂一次模型，由它自主答复（报数据/说败因/补一单）。
            # 模型不可用就退回规则模板，聊天不许开天窗。
            text = ""
            options: list[dict[str, str]] = []
            status = ""
            attachments: list[str] = []
            lyrics_field = ""
            attach_job_id = job.id
            try:
                from core import agent as agent_layer

                finish = agent_layer.run_finish(job, store=store, queue=queue,
                                                exec_enabled=EXEC_ENABLED)
            except Exception:
                finish = None
            if finish is not None:
                rep = finish.get("reply") or {}
                text = str(rep.get("text") or "")
                options = rep.get("options") or []
                status = str(rep.get("status") or "")
                attachments = [str(item) for item in (rep.get("attachments") or [])]
                lyrics_field = str(rep.get("lyrics") or "")
                if rep.get("job_id"):
                    attach_job_id = str(rep["job_id"])
            if not text:
                reply = nlu.render_reply(plan, job, store, queue.snapshot())
                text = str(reply["text"] or "")
                options = reply.get("options") or []
                status = str(reply.get("status") or "")
                attachments = [str(item) for item in (reply.get("attachments") or [])]
                lyrics_field = lyrics_field or str(reply.get("lyrics") or "")
            # 回执消息的 status 跟着这单的终态走：收尾轮模型可能回个 chat/ask，
            # 但这条消息的事实是"这一单交付了/失败了"，前端靠终态把回执并进任务气泡。
            if job.status in {"done", "failed", "cancelled"} and status not in {"failed", "cancelled"}:
                status = job.status
            # 回执这一单自己的成品音频不能丢（收尾轮没派活时 attachments 是空的）
            if job.action in {"start", "demo", "tune", "master", "stems"}:
                audio = str((getattr(job, "result", None) or {}).get("audio") or "")
                if audio and audio not in attachments:
                    attachments = [audio] + attachments
            if job.action == "lyrics":
                # 写词这活儿，用户要的就是看见词：词放进消息的 lyrics 字段（前端画歌词卡，按行/段落显示），
                # 正文只留模型说的那两句。模型若自己把词贴进正文，先把贴的那段剥掉，别让同一份词出现两遍。
                lyric_text = str((getattr(job, "result", None) or {}).get("lyrics") or "")
                if not lyric_text.strip():
                    brief = store.read_json(store.song_dir(job.song_id) / "brief.json", {}) or {}
                    lyric_text = str(brief.get("lyrics") or "")
                lyric_text = lyric_text.strip()
                if lyric_text:
                    lyrics_field = lyric_text
                    try:
                        from core import agent as agent_layer

                        if agent_layer._norm_text(lyric_text) in agent_layer._norm_text(text):
                            stripped = agent_layer._strip_lyrics_block(text, lyric_text)
                            text = stripped if stripped.strip() else ""
                    except Exception:  # noqa: BLE001 - 剥词失败顶多正文多一份，不能拖垮回执
                        pass
                    if not text.strip():
                        text = f"词好了，共 {len([row for row in lyric_text.splitlines() if row.strip()])} 行，看下面这版。"
            store.append_message(job.project_id, "assistant", text,
                                 job_id=attach_job_id, song_id=job.song_id,
                                 status=status or "done",
                                 options=options,
                                 attachments=attachments,
                                 lyrics=lyrics_field)
            bus.publish("chat.appended", {"project_id": job.project_id, "job_id": attach_job_id})
        except Exception:
            continue


threading.Thread(target=_watch_jobs, daemon=True, name="af-job-reports").start()

router = APIRouter(prefix="/api/core", tags=["core"])


class ProjectIn(BaseModel):
    title: str = ""


class SongIn(BaseModel):
    title: str = ""


class FocusIn(BaseModel):
    song_id: str = ""


class JobIn(BaseModel):
    action: str
    params: dict[str, Any] = {}


class ChatIn(BaseModel):
    text: str
    project_id: str = ""
    song_id: str = ""
    shop_id: str = ""


class BindIn(BaseModel):
    shop_id: str
    title: str = ""


class CancelIn(BaseModel):
    job_id: str = ""
    project_id: str = ""
    song_id: str = ""


@router.post("/chat")
def chat(body: ChatIn) -> dict[str, Any]:
    """一句话 → plan → 最多派一个 job。回复只说 job 与文件里的事实。"""
    from core import nlu, planner

    text = (body.text or "").strip()
    ref = (body.shop_id or body.project_id or "").strip()
    project_id = ""
    if ref:
        if ref.startswith("p_") and store.get_project(ref):
            project_id = ref
        else:
            project_id, _ = resolve_shop(ref)
            backfill_legacy(project_id, ref)
    if not project_id:
        projects = store.list_projects()
        project_id = projects[0].id if projects else store.create_project("第一个工程").id
    selected = body.song_id or ""

    store.append_message(project_id, "user", text, song_id=selected)

    # ── Agent 通道：自主思考 → 自主调用工具 → 自主答复 ──────────────────
    # 模型不可用/协议出错时返回 None，回落到下面的规则版；聊天不许开天窗。
    agent_out = None
    try:
        from core import agent as agent_layer

        owner = store.get_project(project_id)
        rows = store.messages(project_id)
        history = rows[:-1] if rows and rows[-1].get("role") == "user" else rows
        agent_out = agent_layer.run_turn(
            text, store=store, project_id=project_id, queue=queue,
            song_id=selected or (owner.focus_song if owner else ""),
            history=history, exec_enabled=EXEC_ENABLED,
        )
    except Exception:
        agent_out = None
    if agent_out is not None:
        reply = agent_out["reply"]
        store.append_message(project_id, "assistant", reply["text"],
                             job_id=reply.get("job_id", ""), song_id=reply.get("song_id", ""),
                             status=reply.get("status", ""),
                             options=reply.get("options") or [],
                             lyrics=reply.get("lyrics") or "",
                             trace=agent_out["trace"], thoughts=agent_out["thoughts"])
        jobs = agent_out["jobs"]
        snap = queue.snapshot()
        return {
            "ok": True, "reply": reply, "plan": agent_out["plan"],
            "job": jobs[0] if jobs else None,
            "jobs": jobs,
            "snapshot": {"running": snap.get("running"), "queue_len": snap.get("queue_len", 0)},
            "trace": agent_out["trace"], "thoughts": agent_out["thoughts"],
            "source": "agent",
        }

    plan = planner.plan_text(text, store, project_id, selected)
    job = None
    song_row = None

    # 承接短句（出吧/你来/做吧…）：这条通道已经有一条在跑时，不再重复派活，
    # job 留空，交给回执层的承接状态分支报当前实况（阶段 + 已用时），不插队 duplicates。
    running_now = queue.snapshot().get("running")
    continuation_busy = bool(
        plan.get("continuation") and running_now
        and running_now.get("project_id") == project_id
    )

    # 会话记忆：这一句回答了上一句的哪个问题，或者又抛出了哪个问题
    if plan.get("clear_pending"):
        store.clear_pending(project_id)
    if plan.get("pending"):
        store.set_pending(project_id, plan["pending"])

    if plan["intent"] == "create_song":
        params = plan["params"]
        title = str(params.get("title") or "").strip() or "新歌"
        song = store.create_song(project_id, title)
        song_row = store.song_state(song.id)
        bus.publish("song.created", {"song": song.to_dict()})
        store.set_focus(project_id, song.id)
        plan["song_id"] = song.id
        if params.get("lyrics"):
            if EXEC_ENABLED:
                # 出整版的参数从 brief 补齐：只带歌词开工会把标题/风格/速度丢在默认值上。
                from core.agent import start_params
                job = queue.submit("start", song.id, project_id,
                                   start_params(store, song.id, params))
        else:
            # 歌落了，但没词不开工——必须说清楚，并给出唯一那一步。
            plan["ask"] = f"《{song.title}》记在这个工程里了，还没有词。发一段词就开唱。"
            plan["options"] = [{"label": "发一段词", "say": "我发词"}]
            store.set_pending(project_id, {"kind": "lyrics", "song_id": song.id})
    elif plan["intent"] == "tune" and plan.get("params"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "tune", plan["params"])
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("tune", plan["song_id"], project_id, plan["params"])
    elif plan["intent"] == "master" and plan.get("params"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "master", {"node": "master"})
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("master", plan["song_id"], project_id, {"node": "master"})
    elif plan["intent"] == "demo" and plan.get("params"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "demo", plan["params"])
        store.clear_pending(project_id)
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("demo", plan["song_id"], project_id, plan["params"])
    elif plan["intent"] == "stems" and plan.get("params"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "stems", plan["params"])
        store.clear_pending(project_id)
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("stems", plan["song_id"], project_id, plan["params"])
    elif plan["intent"] == "write_lyrics" and plan.get("song_id"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "lyrics", plan["params"])
        store.clear_pending(project_id)
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("lyrics", plan["song_id"], project_id, plan["params"])
    elif plan["intent"] == "start" and plan.get("params"):
        store.set_focus(project_id, plan["song_id"])
        store.set_last(project_id, "start", plan["params"])
        store.clear_pending(project_id)
        if EXEC_ENABLED and not continuation_busy:
            job = queue.submit("start", plan["song_id"], project_id, plan["params"])
    elif plan["intent"] == "lyrics" and plan.get("song_id"):
        # 上一句问“词呢”，这一句整段就是词
        sid = plan["song_id"]
        store.set_focus(project_id, sid)
        store.clear_pending(project_id)
        params = {"lyrics": plan["params"].get("lyrics", "")}
        store.set_last(project_id, "start", params)
        if EXEC_ENABLED and params["lyrics"]:
            # 贴词开唱同样要带上 brief 里的标题/风格/速度，不能只喂歌词。
            from core.agent import start_params
            job = queue.submit("start", sid, project_id, start_params(store, sid, params))
    elif plan["intent"] == "retry":
        recent = [row for row in queue.snapshot().get("recent", [])
                  if row.get("project_id") == project_id and row.get("status") == "failed"]
        if recent and EXEC_ENABLED:
            last = recent[-1]
            plan["song_id"] = last.get("song_id", "")
            job = queue.submit(str(last.get("action") or "tune"), last.get("song_id", ""),
                               project_id, last.get("params") or {})
    elif plan["intent"] == "requeue":
        owner = store.get_project(project_id)
        if owner is not None and owner.last_action and EXEC_ENABLED:
            sid = owner.focus_song or owner.current_song
            plan["song_id"] = sid
            job = queue.submit(owner.last_action, sid, project_id, owner.last_params)
    elif plan["intent"] == "cancel":
        removed = queue.cancel(project_id=project_id, song_id=plan.get("song_id") or "")
        if removed is not None:
            job = removed
    elif plan["intent"] == "chat":
        # 聊天就好好聊：模型只回话，结构上拿不到任何工具。
        owner = store.get_project(project_id)
        rows = store.messages(project_id)
        history = rows[:-1] if rows and rows[-1].get("role") == "user" else rows
        try:
            from core import chat as chat_layer

            plan["chat_text"] = chat_layer.say(
                text, store=store, project=owner,
                song_id=selected or (owner.focus_song if owner else ""),
                history=history,
            )
        except Exception as error:  # 聊天失败不能把这句话变成一段报错
            plan["chat_text"] = ""
            plan["chat_error"] = f"{type(error).__name__}: {error}"[:120]

    # 提交那一刻可能已经被 worker 领走：按现在真实状态回话。
    if job is not None and plan["intent"] != "cancel":
        time.sleep(0.25)
        live = queue.job(job.id)
        if live is not None:
            job = live

    snapshot = queue.snapshot()
    reply = nlu.render_reply(plan, job, store, snapshot)
    store.append_message(project_id, "assistant", reply["text"],
                         job_id=reply.get("job_id", ""), song_id=reply.get("song_id", ""),
                         status=reply.get("status", ""),
                         options=reply.get("options") or [])
    payload: dict[str, Any] = {
        "reply": reply,
        "plan": plan,
        "job": job.to_dict() if job else None,
        "snapshot": {"running": snapshot.get("running"), "queue_len": snapshot.get("queue_len", 0)},
    }
    if song_row:
        payload["song"] = song_row
    return payload


def _project_payload(project) -> dict[str, Any]:
    songs = [store.song_state(sid) for sid in project.songs]
    return {
        **project.to_dict(),
        "songs": songs,
        "song_count": len(songs),
    }


@router.get("/projects")
def list_projects() -> dict[str, Any]:
    return {"projects": [_project_payload(item) for item in store.list_projects()]}


@router.post("/projects")
def create_project(body: ProjectIn) -> dict[str, Any]:
    project = store.create_project(body.title.strip() or "未命名工程")
    bus.publish("project.created", {"project": project.to_dict()})
    return {"project": _project_payload(project)}


@router.get("/projects/{pid}")
def get_project(pid: str) -> dict[str, Any]:
    project = store.get_project(pid)
    if not project:
        raise HTTPException(status_code=404, detail="没有这个工程")
    return {"project": _project_payload(project)}


@router.delete("/projects/{pid}")
def delete_project(pid: str) -> dict[str, Any]:
    if not store.delete_project(pid):
        raise HTTPException(status_code=404, detail="没有这个工程")
    bus.publish("project.deleted", {"project_id": pid})
    return {"ok": True}


@router.post("/projects/{pid}/songs")
def create_song(pid: str, body: SongIn) -> dict[str, Any]:
    if not store.get_project(pid):
        raise HTTPException(status_code=404, detail="没有这个工程")
    song = store.create_song(pid, body.title.strip() or "未命名")
    bus.publish("song.created", {"song": song.to_dict()})
    return {"song": store.song_state(song.id)}


@router.post("/projects/{pid}/focus")
def set_focus(pid: str, body: FocusIn) -> dict[str, Any]:
    """主舞台切换当前作品：焦点跟着走，下一句「这首/它」就指它。"""
    project = store.get_project(pid)
    if not project:
        raise HTTPException(status_code=404, detail="没有这个工程")
    sid = (body.song_id or "").strip()
    if sid and sid in project.songs:
        store.set_focus(pid, sid)
        bus.publish("project.focus", {"project_id": pid, "song_id": sid})
    return {"ok": True, "focus_song": store.focus_song_id(pid)}


@router.get("/projects/{pid}/messages")
def messages(pid: str) -> dict[str, Any]:
    if not store.get_project(pid):
        pid = resolve_shop_read(pid)
    if not store.get_project(pid):
        raise HTTPException(status_code=404, detail="没有这个工程")
    return {"messages": store.messages(pid)}


class ClearChatIn(BaseModel):
    project_id: str = ""


@router.post("/chat/clear")
def clear_chat(body: ClearChatIn) -> dict[str, Any]:
    """清空聊天记录：只删消息，不碰任何作品、曲库副本和磁盘文件。

    消息是消息，产物是产物。以前按“是否跟入库歌有关”留一部分，等于让清理
    逻辑去读曲库，既容易误删用户想留的闲聊，也容易把“消息”跟“文件”混成
    一件事。现在就一条规则：这个范围里的消息全清，删前逐工程备份。
    """
    pids = [body.project_id] if body.project_id else [item.id for item in store.list_projects()]
    result: list[dict[str, Any]] = []
    backups = _DATA / "chats" / "backups"
    for pid in pids:
        rows = store.messages(pid)
        if not rows:
            continue
        try:
            backups.mkdir(parents=True, exist_ok=True)
            (backups / f"{pid}-{int(time.time())}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass
        removed = store.clear_messages(pid)
        result.append({"project_id": pid, "removed": removed, "kept": 0})
    return {
        "ok": True,
        "removed": sum(item["removed"] for item in result),
        "kept": 0,
        "projects": result,
    }


@router.post("/bind")
def bind(body: BindIn) -> dict[str, Any]:
    """旧店铺工程 id ↔ core 工程：解析 / 绑定 / 老聊天回填一次完成。"""
    shop = body.shop_id.strip()
    if not shop:
        raise HTTPException(status_code=400, detail="缺少 shop_id")
    pid, sid = resolve_shop(shop, body.title)
    backfill_legacy(pid, shop)
    project = store.get_project(pid)
    return {
        "project_id": pid,
        "song_id": sid,
        "project": _project_payload(project) if project else None,
        "messages": store.messages(pid),
    }


@router.get("/songs/{sid}")
def get_song(sid: str) -> dict[str, Any]:
    if not store.song_dir(sid).exists():
        raise HTTPException(status_code=404, detail="没有这首歌")
    return {"song": store.song_state(sid)}


class LyricsIn(BaseModel):
    lyrics: str


@router.post("/songs/{sid}/lyrics")
def update_lyrics(sid: str, body: LyricsIn) -> dict[str, Any]:
    """就地改词：写回 brief，并作废旧时间轴（旧轴配的是旧词）。"""
    folder = store.song_dir(sid)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="没有这首歌")
    text = (body.lyrics or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="词不能为空")
    path = folder / "brief.json"
    brief = store.read_json(path, {}) or {}
    brief["lyrics"] = text
    brief["singable"] = text
    store.write_json(path, brief)
    try:
        from core import lyrics as lyrics_layer

        # 词改了，后面的谱 / 渲染 / 质检 / 母带配的都是旧词：统一标 stale，
        # 界面上别再拿旧音轨冒充这版新词（和写词任务落盘走同一套规则）。
        lyrics_layer._stale_downstream(folder, store)
    except Exception:
        pass
    dirkey = folder / "dirkey.json"
    if dirkey.exists():
        try:
            row = store.read_json(dirkey, {}) or {}
            row["lyrics"] = text
            store.write_json(dirkey, row)
        except Exception:
            pass
    try:
        from interface import lyrics_timing

        lyrics_timing.invalidate(folder)
    except Exception:
        pass
    bus.publish("song.lyrics", {"song_id": sid})
    return {"ok": True, "lyrics": text}


@router.get("/songs/{sid}/review")
def song_review(sid: str) -> dict[str, Any]:
    if not store.song_dir(sid).exists():
        raise HTTPException(status_code=404, detail="没有这首歌")
    return {"review": _review_state(sid)}


class ReviewDismissIn(BaseModel):
    codes: list[str] = []


@router.post("/songs/{sid}/review/dismiss")
def dismiss_review(sid: str, body: ReviewDismissIn) -> dict[str, Any]:
    """处置留痕：这批警告标记 resolved/dismissed，刷新后不再重复弹同一批。"""
    if not store.song_dir(sid).exists():
        raise HTTPException(status_code=404, detail="没有这首歌")
    state = _review_state(sid)
    active_codes = [item["code"] for item in state["all_warnings"]]
    target = body.codes or active_codes
    dismissed = set(state["dismissed"]) | set(target)
    store.write_json(_review_dismiss_path(sid), {"codes": sorted(dismissed), "at": time.time()})
    return {"review": _review_state(sid)}


@router.post("/songs/{sid}/jobs")
def submit_job(sid: str, body: JobIn) -> dict[str, Any]:
    song = store.get_song(sid)
    if not song:
        raise HTTPException(status_code=404, detail="没有这首歌")
    if not EXEC_ENABLED:
        raise HTTPException(status_code=409, detail="内核执行通道未开启（AF_CORE_EXEC=1）")
    if body.action not in {"tune", "master", "lyrics", "demo", "start"}:
        raise HTTPException(status_code=400, detail=f"不支持直接提交 {body.action} 任务")
    job = queue.submit(body.action, sid, song.project_id, body.params)
    return {"job": job.to_dict()}


@router.get("/jobs")
def jobs(sid: str = "") -> dict[str, Any]:
    return queue.snapshot(song_id=sid)


@router.post("/jobs/cancel")
def cancel_job(body: CancelIn) -> dict[str, Any]:
    """撤单/中断：排队的直接撤；正在跑的置中断信号（执行器杀引擎子进程，几秒内落 cancelled）。
    撤没撤成以返回的快照为准。"""
    removed = queue.cancel(project_id=body.project_id, song_id=body.song_id, job_id=body.job_id)
    return {"job": removed.to_dict() if removed else None, "snapshot": queue.snapshot()}


@router.get("/events")
def events(since: int = 0, last_event_id: str = Header(default="")) -> StreamingResponse:
    """事件流。

    `since` 由前端重连时带上；EventSource 自己发的 Last-Event-ID 也认。
    首连且都没给时不重放历史：400 条旧事件一次性倒给前端，每条又触发一次
    全量刷新，等于每开一次窗口打几百个请求。
    """
    if not since and last_event_id.strip().isdigit():
        since = int(last_event_id.strip())
    backlog = bus.since(since) if since else []

    def stream():
        # 先把断线期间的事件补齐，再挂着等新的；切页面不影响这条连接。
        for item in backlog:
            yield format_sse(item)
        sub = bus.subscribe()
        try:
            while True:
                try:
                    item = sub.get(timeout=15)
                except Exception:
                    yield ": ping\n\n"
                    continue
                yield format_sse(item)
        finally:
            bus.unsubscribe(sub)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    })


@router.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "projects": len(store.list_projects()),
        "exec": EXEC_ENABLED,
        "seq": bus.next_seq(),
        "time": time.time(),
    }
