"""给已有音频补标签（标题/作者/专辑/歌词）。

    python tools/tag_audio.py --audio <wav|mp3|flac> --brief <brief.json>
    python tools/tag_audio.py --audio <file> --title "歌名" --lyrics-file 歌词.md

`--brief` 从工作流的 brief.json 里取 title / lyrics / intent，避免手抄。
只写标签，不重编码（mp3/flac 走 ffmpeg -c copy，wav 插 ID3 chunk）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio_agent.tagging import tag_audio  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="给音频文件写标题/作者/歌词标签")
    parser.add_argument("--audio", required=True, help="目标音频文件")
    parser.add_argument("--brief", default="", help="工作流 brief.json 路径")
    parser.add_argument("--title", default="")
    parser.add_argument("--artist", default="AudioFlow")
    parser.add_argument("--album", default="")
    parser.add_argument("--comment", default="ACE-Step 1.5 · XL SFT BF16")
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--lyrics-file", default="")
    args = parser.parse_args()

    title, lyrics, album = args.title, args.lyrics, args.album
    if args.brief:
        brief = json.loads(Path(args.brief).read_text(encoding="utf-8"))
        title = title or str(brief.get("title") or brief.get("intent") or "")
        lyrics = lyrics or str(brief.get("lyrics") or "")
        album = album or str(brief.get("intent") or "")
    if args.lyrics_file:
        lyrics = Path(args.lyrics_file).read_text(encoding="utf-8")

    result = tag_audio(
        args.audio, title=title, lyrics=lyrics,
        artist=args.artist, album=album, comment=args.comment,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
