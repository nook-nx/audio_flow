"""把标题/作者/歌词写进音频文件本身，而不是只放在旁边的 JSON 里。

现状问题：渲染和母带只产出 WAV，标题和歌词全在 `nodes.json` / `brief.json` /
`master.json` 里，文件拷走以后播放器看不到任何信息，更没有滚动歌词。

两条写入路径：

- mp3 / flac / m4a：ffmpeg 重封装（`-c copy`）写标准标签；mp3 的歌词落到
  ID3 `USLT` 帧，flac 落到 Vorbis comment 的 `LYRICS`。
- wav：ffmpeg 只能写 RIFF INFO（title/artist），没有歌词字段；所以 WAV 的
  歌词由这里手写一个 `id3 ` chunk（ID3v2.3 + USLT），插在 `data` 之前，
  并修正 RIFF 长度。播放器/DAW 能读到，ffprobe 也能看到。

只做标签，不重编码；WAV 只在必要时插入 chunk，音频数据原样保留。
"""
from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

_META_KEYS = ("title", "artist", "album", "comment")


def _ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
        Path(__file__).resolve().parents[1] / "tools" / "ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    return None


# ---------------------------------------------------------------- ID3 写入
def _syncsafe(size: int) -> bytes:
    return bytes(((size >> 21) & 0x7F, (size >> 14) & 0x7F, (size >> 7) & 0x7F, size & 0x7F))


def _text_frame(frame_id: str, text: str) -> bytes:
    if not text:
        return b""
    body = b"\x03" + text.encode("utf-8")  # 3 = UTF-8
    return frame_id.encode("ascii") + struct.pack(">IH", len(body), 0) + body


def _uslt_frame(lyrics: str, lang: str = "chi") -> bytes:
    if not lyrics:
        return b""
    # encoding(1) + language(3) + content descriptor(空, 1) + 正文
    body = b"\x03" + lang.encode("ascii", "replace")[:3].ljust(3, b" ") + b"\x00" + lyrics.encode("utf-8")
    return b"USLT" + struct.pack(">IH", len(body), 0) + body


def build_id3(*, title: str = "", artist: str = "", album: str = "", lyrics: str = "") -> bytes:
    frames = (
        _text_frame("TIT2", title)
        + _text_frame("TPE1", artist)
        + _text_frame("TALB", album)
        + _uslt_frame(lyrics)
    )
    return b"ID3\x03\x00\x00" + _syncsafe(len(frames)) + frames


def _wav_insert_id3(data: bytes, tag: bytes) -> bytes:
    """把 `id3 ` chunk 插到 data 之前；已有就替换。返回新的完整 WAV 字节。"""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("不是合法的 WAV 文件")

    pos = 12
    chunks: list[tuple[bytes, bytes]] = []
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        pad = b"\x00" if size % 2 else b""
        chunks.append((chunk_id, body))
        pos += 8 + size + (len(pad))

    out = bytearray(b"RIFF\x00\x00\x00\x00WAVE")
    wrote_id3 = False
    for chunk_id, body in chunks:
        if chunk_id == b"id3 ":
            continue
        if chunk_id == b"data" and not wrote_id3:
            out += b"id3 " + struct.pack("<I", len(tag)) + tag + (b"\x00" if len(tag) % 2 else b"")
            wrote_id3 = True
        out += chunk_id + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) % 2 else b"")
    if not wrote_id3:
        out += b"id3 " + struct.pack("<I", len(tag)) + tag + (b"\x00" if len(tag) % 2 else b"")

    struct.pack_into("<I", out, 4, len(out) - 8)
    return bytes(out)


def _parse_id3(tag: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 10  # header
    while pos + 10 <= len(tag):
        frame_id = tag[pos:pos + 4].decode("latin-1", "replace")
        size = int.from_bytes(tag[pos + 4:pos + 8], "big")
        body = tag[pos + 10:pos + 10 + size]
        if not body:
            break
        text = body[1:].decode("utf-8", "replace") if frame_id != "USLT" else body[4:].decode("utf-8", "replace")
        out[frame_id] = text.lstrip("\x00")
        pos += 10 + size
    return out


def read_wav_id3(path: str | Path) -> dict[str, str]:
    """读回 WAV 里手写的 `id3 ` chunk；没有标签返回空字典。键是帧名（TIT2/USLT…）。"""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return {}
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return {}
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos:pos + 4]
        (size,) = struct.unpack("<I", data[pos + 4:pos + 8])
        if chunk_id == b"id3 ":
            return _parse_id3(data[pos + 8:pos + 8 + size])
        pos += 8 + size + (size % 2)
    return {}


# ---------------------------------------------------------------- 对外接口
def _ffmpeg_tag(path: Path, meta: dict[str, str]) -> dict[str, Any]:
    binary = _ffmpeg()
    if not binary:
        return {"ok": False, "reason": "本机没有 ffmpeg"}
    suffix = path.suffix or ".mp3"
    tmp = Path(tempfile.gettempdir()) / f"audioflow_tag_{path.stem}{suffix}"
    args = [binary, "-y", "-loglevel", "error", "-i", str(path), "-map", "0", "-c", "copy"]
    for key in _META_KEYS:
        if meta.get(key):
            args += ["-metadata", f"{key}={meta[key]}"]
    if meta.get("lyrics"):
        args += ["-metadata", f"lyrics={meta['lyrics']}"]
    args.append(str(tmp))
    # 后台工具：不要在桌面上弹 ffmpeg 控制台窗口
    proc = subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not tmp.is_file():
        tmp.unlink(missing_ok=True)
        return {"ok": False, "reason": (proc.stderr or "ffmpeg 失败")[-400:]}
    shutil.move(str(tmp), str(path))
    return {"ok": True, "via": "ffmpeg", "frames": sorted(meta)}


def tag_audio(
    path: str | Path, *, title: str = "", lyrics: str = "",
    artist: str = "AudioFlow", album: str = "", comment: str = "",
) -> dict[str, Any]:
    """给一个音频文件写标题/作者/专辑/歌词；按后缀选写入方式。"""
    target = Path(path)
    if not target.is_file():
        return {"ok": False, "reason": f"文件不存在：{target}"}
    meta = {"title": title, "artist": artist, "album": album, "comment": comment, "lyrics": lyrics}

    if target.suffix.lower() == ".wav":
        tag = build_id3(title=title, artist=artist, album=album, lyrics=lyrics)
        if not tag[10:]:
            return {"ok": False, "reason": "没有要写的字段"}
        target.write_bytes(_wav_insert_id3(target.read_bytes(), tag))
        return {
            "ok": True, "via": "id3-chunk",
            "frames": [k for k in ("title", "artist", "album", "lyrics") if meta.get(k)],
        }

    if target.suffix.lower() in {".mp3", ".flac", ".m4a", ".ogg"}:
        return _ffmpeg_tag(target, meta)

    return {"ok": False, "reason": f"不支持写标签的格式：{target.suffix}"}
