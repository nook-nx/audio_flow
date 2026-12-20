"""逐字歌词时间轴：把成品转写回的时间戳对齐到目标歌词，写进作品元数据。

数据从哪来：引擎解释器里的 faster-whisper（small/int8，与咬字评估同一份权重）
打开 `word_timestamps=True`，拿到每个词的起止时间。对齐在**本进程**用
`difflib.SequenceMatcher` 完成——ASR 会听错、会漏字，直接按顺序硬配会越错越偏，
必须先把"听出来的字"和"该唱的字"对上，再把没对上的字在前后已知点之间插值。

落到哪：歌曲目录下的 `歌词时间轴.json`。`studio.py::_scan_song_tracks()` 本来
就会合并同目录的元数据，前端只读这一份文件，不重新跑 ASR。

为什么不每次播放现算：一次转写几十秒到几分钟，界面等不起；时间轴是成品的
派生数据，跟着成品一起落盘才对得上。
"""
from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from audio_agent.paths import data_dir
from audio_agent.probes.host_probe import probe_host
from audio_agent.tools.loaders._engine import engine_python_and_root

TIMING_NAME = "歌词时间轴.json"
BRIDGE = Path(__file__).resolve().parents[1] / "audio_agent" / "tools" / "loaders" / "_timing_bridge.py"
TIMEOUT_S = 900
# BREAKAWAY 让子进程拿到自己的 Job 额度；NO_WINDOW 保证它不在桌面上弹控制台。
_BREAKAWAY = (0x01000000 | 0x08000000) if os.name == "nt" else 0

# 中文标点与空白：不发音，不参与对齐，也不出现在时间轴里。
_SKIP = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\[\]【】<>《》—\-…·~～|/\\0-9０-９]+")
_TAG = re.compile(r"^\s*\[[^\]]+\]\s*$")

# 同一条歌里只跑一次；失败也别每分钟重试一次。
_LOCK = threading.Lock()
_INFLIGHT: set[str] = set()
_FAILED: dict[str, float] = {}
RETRY_AFTER_S = 600


# ---------------------------------------------------------------- 纯函数：对齐


def _lyric_spans(lyrics: str) -> list[dict[str, Any]]:
    """把歌词拆成"行 → 字"，跳过段落标签与文件头，保留和声标记。"""
    spans: list[dict[str, Any]] = []
    for raw in str(lyrics or "").splitlines():
        line = raw.strip()
        if not line or _TAG.match(line):
            continue
        # 歌词文件本身是 markdown：标题行和"风格 / 声部 / BPM / 基调"那种摘要是
        # 编排信息，不是唱出来的字，混进时间轴会把第一句顶到 0 秒。
        if line.startswith("#") or line.count("/") >= 2:
            continue
        backing = bool(re.match(r"^[(（].*[)）]$", line))
        chars = [ch for ch in line if not _SKIP.match(ch)]
        if not chars:
            continue
        spans.append({"text": line, "chars": chars, "backing": backing})
    return spans


def _word_chars(words: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    """ASR 词 → 逐字时间：一个词里的字平分它的时长。"""
    out: list[tuple[str, float, float]] = []
    for item in words:
        text = str(item.get("w") or "")
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        chars = [ch for ch in text if not _SKIP.match(ch)]
        if not chars:
            continue
        step = max(0.0, end - start) / len(chars)
        for index, ch in enumerate(chars):
            out.append((ch, start + step * index, start + step * (index + 1)))
    return out


def align(lyrics: str, words: list[dict[str, Any]], *, duration: float = 0.0) -> dict[str, Any]:
    """目标歌词 × ASR 逐字时间 → 行/字两级时间轴。没有歌词或没有词就抛错。"""
    spans = _lyric_spans(lyrics)
    if not spans:
        raise ValueError("歌词为空，没有可对齐的对象")
    heard = _word_chars(words)
    if not heard:
        raise ValueError("转写没有返回任何词，无法生成时间轴")

    expected = [ch for span in spans for ch in span["chars"]]
    matcher = SequenceMatcher(None, "".join(expected), "".join(item[0] for item in heard), autojunk=False)

    starts: list[float | None] = [None] * len(expected)
    ends: list[float | None] = [None] * len(expected)
    matched_flags = [False] * len(expected)
    matched = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                _, start, end = heard[j1 + offset]
                starts[i1 + offset] = start
                ends[i1 + offset] = end
                matched_flags[i1 + offset] = True
                matched += 1
        elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            # 听错的那几个字：把这段听到的时间按字数摊给目标字，顺序不变。
            start = heard[j1][1]
            end = heard[j2 - 1][2]
            step = max(0.0, end - start) / (i2 - i1)
            for offset in range(i2 - i1):
                starts[i1 + offset] = start + step * offset
                ends[i1 + offset] = start + step * (offset + 1)

    # ---- 行级重排 ----
    # 字级插值在“整段没被听清”时会出事：上一句最后一个字在 44 秒、下一句第一个字
    # 在 98 秒，中间那句就被拉成 54 秒长，界面上看起来就是“歌词卡住不动”。
    # 所以先按行找锚点（这一行有没有字被对上），再把中间的行按字数分摊，
    # 一行最多占“字数 × 上限”的时间，剩下的留给静音，而不是塞给某一句。
    counts = [len(span["chars"]) for span in spans]
    line_anchor: list[float | None] = []
    cursor = 0
    for count in counts:
        hits = [starts[cursor + i] for i in range(count) if matched_flags[cursor + i]]
        line_anchor.append(min(h for h in hits if h is not None) if hits else None)
        cursor += count

    # 重复句会认错遍：副歌第一遍没唱清时，ASR 会把这几句对到**第二遍**上，
    # 于是「雨天的公交站」之后直接跳到 100 秒，中间几行全挤在后面。
    # 判据是这一行离上一行太远（超过平均字长的 2.2 倍），把它当误锚丢掉，
    # 让它在间隔里按字数分摊——宁可差一点，也不能半分钟不动。
    known_chars: list[int] = []
    known_times: list[float] = []
    seen = 0
    for count, anchor in zip(counts, line_anchor):
        if anchor is not None:
            known_chars.append(seen)
            known_times.append(anchor)
        seen += count
    avg_char = 0.7
    if len(known_times) >= 2 and known_chars[-1] > known_chars[0]:
        spread = (known_times[-1] - known_times[0]) / (known_chars[-1] - known_chars[0])
        if 0.2 <= spread <= 1.6:
            avg_char = spread
    last_time = 0.0
    last_chars = 0
    seen = 0
    for index, (count, anchor) in enumerate(zip(counts, line_anchor)):
        if anchor is not None:
            expect_span = (seen - last_chars) * avg_char
            if last_time and expect_span > 0 and anchor - last_time > expect_span * 2.2 + 1.5:
                line_anchor[index] = None
            else:
                last_time, last_chars = anchor, seen
        seen += count

    # 基线：有“有声区间”就按字数铺到唱出来的部分上（伴奏不占句），
    # 没有就退回按 ASR 锚点分摊。
    total_chars = sum(counts) or 1
    # 基线按“人声乐句”摊，且**每到一个乐句边界就重新对齐**：
    # 只在全局按字数摊的话，前面漏听一句，后面每一句都会跟着偏，
    # 到第二段副歌已经差出十几秒。乐句边界是可信的锚，用它截断误差。
    baseline = _spread_lines(line_anchor, counts, duration)

    # 再用 ASR 锚点校正：只接受“和基线差不多”的锚点（±2.5 秒），
    # 差太远说明它认到另一遍去了，宁可用基线。
    line_starts = []
    for base, anchor in zip(baseline, line_anchor):
        if anchor is not None and abs(anchor - base) <= 2.5:
            line_starts.append(float(anchor))
        else:
            line_starts.append(float(base))

    # 乐句级重排优先：ASR 的换气边界比逐字命中可靠得多。
    blocks = _phrase_blocks([span["text"] for span in spans], counts, words)
    if blocks is not None:
        line_starts = [round(start, 3) for start, _ in blocks]
        line_ends = [round(end, 3) for _, end in blocks]
    for index in range(1, len(line_starts)):
        line_starts[index] = max(line_starts[index], line_starts[index - 1] + 0.05)

    line_ends: list[float] = []
    for index, count in enumerate(counts):
        cap = max(0.55, 0.62 * count + 0.35)
        if index + 1 < len(counts):
            end = min(line_starts[index + 1], line_starts[index] + cap)
        else:
            end = line_starts[index] + cap
        line_ends.append(round(max(end, line_starts[index] + 0.3), 3))

    lines: list[dict[str, Any]] = []
    cursor = 0
    for span, count, start, end in zip(spans, counts, line_starts, line_ends):
        # 行内逐字：在这行的起止之间按字数均分，逐字模式才有东西点亮。
        step = (end - start) / max(1, count)
        chunk = [
            {"c": span["chars"][i],
             "start": round(start + step * i, 3),
             "end": round(start + step * (i + 1), 3)}
            for i in range(count)
        ]
        lines.append({
            "text": span["text"],
            "backing": span["backing"],
            "start": round(start, 3),
            "end": round(end, 3),
            "chars": chunk,
        })
        cursor += count

    return {
        "lines": lines,
        "stats": {
            "chars": len(expected),
            "matched": matched,
            "similarity": round(matched / len(expected), 4) if expected else 0.0,
        },
    }


def _phrase_blocks(
    lines: list[str], counts: list[int], words: list[dict[str, Any]],
) -> list[tuple[float, float]] | None:
    """把歌词行分配到“人声乐句”上，返回每行的起止时间。

    为什么不在全局按字数摊：副歌重复、唱腔认不全的时候，一句听漏，
    后面整段都会跟着漂，第二段副歌能差十几秒。ASR 给出的乐句边界是
    可信的——句子之间一定隔着换气停顿——所以用乐句当锚，逐段重排。

    做法是动态规划：乐句按顺序匹配连续的若干行，代价由“文字像不像”
    和“这行占的时长撑不撑得满这个乐句”合成；听漏的行不硬塞，
    事后在相邻两个乐句的空档里按字数均分。
    """
    phrases = _phrase_ranges(words)
    if len(phrases) < 3 or len(lines) < 4:
        return None

    texts: list[str] = []
    for item in words:
        text = str(item.get("w") or "").strip()
        if text:
            texts.append(text)
    phr_text = _phrase_texts(words, phrases)
    kept = [(span, text) for span, text in zip(phrases, phr_text) if len(text) >= 4]
    if len(kept) < 2:
        return None
    phrases = [span for span, _ in kept]
    phr_text = [text for _, text in kept]

    n, m = len(lines), len(phrases)
    inf = float("inf")
    cost = [[inf] * (n + 1) for _ in range(m + 1)]
    step: dict[tuple[int, int], tuple[int, int, tuple[int, int] | None]] = {}
    cost[0][0] = 0.0
    for pi in range(m + 1):
        for li in range(n + 1):
            base = cost[pi][li]
            if base == inf:
                continue
            if pi < m and base + 1.6 < cost[pi + 1][li]:
                cost[pi + 1][li] = base + 1.6
                step[(pi + 1, li)] = (pi, li, None)
            if li < n and base + 0.5 < cost[pi][li + 1]:
                cost[pi][li + 1] = base + 0.5
                step[(pi, li + 1)] = (pi, li, None)
            if pi >= m:
                continue
            start, end = phrases[pi]
            capacity = (end - start) / 0.42
            joined = 0
            for j in range(li + 1, n + 1):
                joined += counts[j - 1]
                if joined > capacity * 1.9:
                    break
                block = "".join(lines[li:j])
                matcher = difflib.SequenceMatcher(None, block, phr_text[pi])
                hit = sum(blk.size for blk in matcher.get_matching_blocks())
                like = hit / max(1, len(block))
                fit = abs(joined - capacity) / max(1.0, capacity)
                cand = base + (1 - like) * 2.0 + min(fit, 1.5)
                if cand < cost[pi + 1][j]:
                    cost[pi + 1][j] = cand
                    step[(pi + 1, j)] = (pi, li, (li, j))

    if cost[m][n] == inf:
        return None
    assigned: list[tuple[int, int, int]] = []
    cursor = (m, n)
    while cursor != (0, 0) and cursor in step:
        prev = step[cursor]
        if prev[2] is not None:
            assigned.append((prev[0], prev[2][0], prev[2][1]))
        cursor = (prev[0], prev[1])
    assigned.reverse()
    if not assigned:
        return None

    spans: list[tuple[float, float] | None] = [None] * n
    for pi, a, b in assigned:
        phr_start, phr_end = phrases[pi]
        weight = sum(counts[a:b]) or 1
        walked = 0.0
        for index in range(a, b):
            share = counts[index] / weight
            begin = phr_start + (phr_end - phr_start) * walked
            walked += share
            finish = phr_start + (phr_end - phr_start) * walked
            spans[index] = (round(begin, 3), round(max(finish, begin + 0.3), 3))

    # 没被任何乐句认领的行：夹在前后已知行之间按字数均分。
    known = [i for i, span in enumerate(spans) if span is not None]
    if not known:
        return None
    for index in range(known[0] - 1, -1, -1):
        tail = spans[index + 1] or (0.0, 0.0)
        step_len = max(0.4, 0.62 * counts[index] + 0.35)
        begin = max(0.0, tail[0] - step_len)
        spans[index] = (round(begin, 3), round(tail[0], 3))
    # 结尾几句没被认领、而后面还有一段很远的人声乐句（尾段的重复句/ad-lib），
    # 就放到那一段里——比从上一句后面硬推几秒要准。
    tail_from = known[-1] + 1
    last_phrase_start, last_phrase_end = phrases[-1]
    if tail_from < n and last_phrase_start - (spans[known[-1]] or (0.0, 0.0))[1] > 10:
        tail_counts = counts[tail_from:]
        weight = sum(tail_counts) or 1
        walked = 0.0
        for offset, index in enumerate(range(tail_from, n)):
            share = tail_counts[offset] / weight
            begin = last_phrase_start + (last_phrase_end - last_phrase_start) * walked
            walked += share
            finish = last_phrase_start + (last_phrase_end - last_phrase_start) * walked
            spans[index] = (round(begin, 3), round(max(finish, begin + 0.3), 3))
    for index in range(known[-1] + 1, n):
        if spans[index] is not None:
            continue
        head = spans[index - 1] or (0.0, 0.0)
        step_len = max(0.4, 0.62 * counts[index] + 0.35)
        spans[index] = (round(head[1], 3), round(head[1] + step_len, 3))
    left = known[0]
    for right in known[1:]:
        if right - left > 1:
            begin = (spans[left] or (0.0, 0.0))[1]
            end = (spans[right] or (0.0, 0.0))[0]
            if end <= begin:
                end = begin + 0.4 * (right - left)
            chars = sum(counts[left + 1:right]) or 1
            walked = 0.0
            for index in range(left + 1, right):
                share = counts[index] / chars
                begin_i = begin + (end - begin) * walked
                walked += share
                spans[index] = (
                    round(begin_i, 3),
                    round(max(begin + (end - begin) * walked, begin_i + 0.3), 3),
                )
        left = right

    return [span if span is not None else (0.0, 0.5) for span in spans]


def _phrase_ranges(words: list[dict[str, Any]], gap: float = 0.6) -> list[tuple[float, float]]:
    """按换气停顿把 ASR 词切成人声乐句区间。"""
    ranges: list[tuple[float, float]] = []
    current: list[float] | None = None
    for item in words:
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        if current is None:
            current = [start, end]
        elif start - current[1] <= gap:
            current[1] = max(current[1], end)
        else:
            ranges.append((current[0], current[1]))
            current = [start, end]
    if current is not None:
        ranges.append((current[0], current[1]))
    return [(start, end) for start, end in ranges if end > start]


def _phrase_texts(words: list[dict[str, Any]], phrases: list[tuple[float, float]]) -> list[str]:
    """人声乐句里听出来的字，噪声太短的乐句丢掉。"""
    out: list[str] = []
    index = 0
    for start, end in phrases:
        buf: list[str] = []
        while index < len(words):
            item = words[index]
            word_start = float(item.get("start") or 0.0)
            if word_start < start - 0.01:
                index += 1
                continue
            if word_start > end + 0.01:
                break
            text = str(item.get("w") or "").strip()
            if text:
                buf.append(text)
            index += 1
        out.append("".join(buf))
    return out

def _spread_lines(
    anchors: list[float | None], counts: list[int], duration: float,
) -> list[float]:
    """行起点：有锚点的行用锚点，锚点之间按字数分摊，两端按平均字长外推。

    平均字长限制在 0.22–1.1 秒之间：唱出来的字不会半秒一个字那么快，
    也不会一个字磨两秒——超出的部分当伴奏留白，不硬塞给某一行。
    """
    total = len(counts)
    known = [i for i, value in enumerate(anchors) if value is not None]
    if not known:
        span = total and (max(duration, total * 0.6) / total) or 0.6
        return [round(i * span, 3) for i in range(total)]
    out = [float(value) if value is not None else 0.0 for value in anchors]

    def per_char(chars: int, seconds: float) -> float:
        if chars <= 0:
            return 0.35
        return max(0.22, min(1.1, seconds / chars))

    # 第一个锚点之前：按平均字长往前推，不越过 0。
    first = known[0]
    if first > 0:
        chars = sum(counts[:first])
        step = per_char(chars, out[first])
        for i in range(first - 1, -1, -1):
            out[i] = max(0.0, round(out[i + 1] - step * counts[i], 3))
    # 锚点之间：**整段**按字数分摊，不做上限。
    # 这里刻意不套 per_char：整段被听漏时（比如第一遍副歌没转出来），
    # 保守上限会把时间留在空档里，界面就一直停在上一句——正是“歌词卡住”。
    # 分散得不准也胜过不动：至少每一句都会轮到。
    for left, right in zip(known, known[1:]):
        gap = right - left
        if gap <= 1:
            continue
        chars = sum(counts[left + 1:right]) or 1
        step = (out[right] - out[left]) / chars
        cursor = out[left]
        for i in range(left + 1, right):
            cursor = cursor + step * counts[i]
            out[i] = round(min(cursor, out[right] - 0.05), 3)
    # 最后一个锚点之后：按平均字长往后推，不越过音频结尾。
    last = known[-1]
    if last < total - 1:
        chars = sum(counts[last + 1:])
        step = per_char(chars, (duration - out[last]) if duration > out[last] else 0.0)
        cursor = out[last]
        for i in range(last + 1, total):
            cursor = cursor + step * counts[i]
            out[i] = round(min(cursor, duration) if duration else cursor, 3)
    # 单调性兜底：任何情况下后一行都不能早于前一行。
    for i in range(1, total):
        out[i] = max(out[i], out[i - 1] + 0.05)
    return out


# ---------------------------------------------------------------- 跑桥 + 落盘


def _run_bridge(audio: Path, hint: str = "") -> dict[str, Any]:
    host = probe_host()
    python, root = engine_python_and_root(host)
    request = {"audio": str(audio), "engine_root": str(root), "language": "zh", "hint": hint}
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", encoding="utf-8", delete=False,
    ) as handle:
        json.dump(request, handle, ensure_ascii=False)
        request_path = Path(handle.name)
    try:
        proc = subprocess.run(
            [python, str(BRIDGE), str(request_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=TIMEOUT_S, creationflags=_BREAKAWAY,
        )
    finally:
        request_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "逐字转写失败（不拿假时间轴顶替）："
            f"exit {proc.returncode}; {(proc.stderr or proc.stdout or '')[-600:]}"
        )
    line = next(
        (ln for ln in (proc.stdout or "").splitlines() if ln.startswith("AUDIOFLOW_TIMING=")),
        "",
    )
    if not line:
        raise RuntimeError(
            "逐字桥没有返回结果行。" + f"stdout 尾部：{(proc.stdout or '')[-300:]}"
        )
    return json.loads(line.split("=", 1)[1])


def _profile_name() -> str:
    path = data_dir() / "state" / "profile.json"
    if not path.is_file():
        return ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(raw.get("name") or "").strip() if isinstance(raw, dict) else ""


def timing_path(directory: Path) -> Path:
    return directory / TIMING_NAME


def _norm_lyrics(text: str) -> str:
    """词指纹：去掉空白与段落标签。只用于判断'词变了没有'，不参与对齐。"""
    return re.sub(r"\s+", "", re.sub(r"\[[^\]]+\]", "", str(text or "")))


def invalidate(directory: Path) -> None:
    """词改了：旧时间轴作废。确保下次 build 之前不会拿旧词冒充新词。"""
    path = timing_path(directory)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        (directory / "歌词时间轴.error.txt").unlink(missing_ok=True)
    except OSError:
        pass
    _FAILED.pop(str(directory.resolve()), None)


def load(directory: Path) -> dict[str, Any]:
    path = timing_path(directory)
    if not path.is_file():
        return {"available": False}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"available": False}
    if not isinstance(raw, dict) or not raw.get("lines"):
        return {"available": False}
    return {"available": True, **raw}


def build(
    directory: Path,
    audio: Path,
    lyrics: str,
    *,
    creator: str = "",
    extra: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """跑一次转写 + 对齐，把 `歌词时间轴.json` 写进歌曲目录。"""
    if not force:
        cached = load(directory)
        if cached.get("available"):
            return cached
    if not str(lyrics or "").strip():
        raise ValueError("这首歌没有歌词，无法生成逐字时间轴")

    raw = _run_bridge(audio, hint=str(lyrics)[:180])
    duration = float(raw.get("duration_s") or 0.0)
    aligned = align(lyrics, list(raw.get("words") or []), duration=duration)
    payload = {
        "version": 1,
        "song": directory.name,
        "creator": creator or _profile_name() or "未署名",
        "audio": str(audio.resolve()),
        "source_lyrics": str(lyrics),
        "duration_s": duration,
        "language": str(raw.get("language") or "zh"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "asr": "faster-whisper small / int8 / word_timestamps",
        "mode": "char",
        "stats": aligned["stats"],
        "lines": aligned["lines"],
        "words": [
            {"w": str(item.get("w") or ""), "start": float(item.get("start") or 0.0),
             "end": float(item.get("end") or 0.0)}
            for item in (raw.get("words") or [])
        ],
    }
    if extra:
        payload.update({key: value for key, value in extra.items() if value})
    path = timing_path(directory)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return {"available": True, **payload}


def ensure_async(directory: Path, audio: Path, lyrics: str) -> str:
    """在后台补一份缺失/过期的时间轴；返回状态给 overview 用（building / ready / failed）。"""
    key = str(directory.resolve())
    path = timing_path(directory)
    if path.is_file():
        cached = load(directory)
        source = str((cached or {}).get("source_lyrics") or "")
        if not source:
            # 旧格式没有词指纹、或文件坏了：作废重建。
            invalidate(directory)
        elif lyrics.strip() and _norm_lyrics(source) != _norm_lyrics(lyrics):
            # 词改过：旧时间轴作废重建，别拿旧词滚动。
            invalidate(directory)
        else:
            return "ready"
    with _LOCK:
        if key in _INFLIGHT:
            return "building"
        failed_at = _FAILED.get(key)
        if failed_at and time.time() - failed_at < RETRY_AFTER_S:
            return "failed"
        _INFLIGHT.add(key)

    def worker() -> None:
        try:
            build(directory, audio, lyrics, force=False)
            _FAILED.pop(key, None)
        except Exception as exc:  # noqa: BLE001 - 后台失败只记录，不影响列表
            _FAILED[key] = time.time()
            try:
                (directory / "歌词时间轴.error.txt").write_text(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} {type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
            except OSError:
                pass
        finally:
            with _LOCK:
                _INFLIGHT.discard(key)

    threading.Thread(target=worker, name="lyrics-timing", daemon=True).start()
    return "building"


def status(directory: Path) -> dict[str, Any]:
    key = str(directory.resolve())
    with _LOCK:
        building = key in _INFLIGHT
    if timing_path(directory).is_file():
        cached = load(directory)
        stats = cached.get("stats") if cached.get("available") else None
        return {"state": "ready", "available": True, "stats": stats}
    if building:
        return {"state": "building", "available": False}
    if _FAILED.get(key):
        return {"state": "failed", "available": False}
    return {"state": "missing", "available": False}
