"""Command line: `video-breakdown run film.mp4` or `video-breakdown serve`."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

from .config import Settings


def add_settings(parser: argparse.ArgumentParser) -> None:
    for f in fields(Settings):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(flag, default=f.default, metavar="N" if not isinstance(f.default, str) else "NAME",
                                help=f"default: {f.default if f.default is not None else 'automatic'}")


class Display:
    """One line for each finished step, and one moving line for the steps at work."""

    def __init__(self, names: dict[str, str]):
        self.names = names
        self.start = time.monotonic()
        self.active: dict[str, float] = {}
        self.done: set[str] = set()
        self.last = 0.0

    def __call__(self, step: str, fraction: float) -> None:
        now = time.monotonic()
        if step in self.done:
            return
        if fraction >= 1:
            self.active.pop(step, None)
            self.done.add(step)
            print(f"\r{self.names[step] + ': done at ' + self._clock(now):<78}", flush=True)
            return
        self.active[step] = fraction
        if now - self.last > 0.5:
            self.last = now
            line = ", ".join(f"{self.names[s]} {int(f * 100)}%" for s, f in self.active.items())
            print(f"\r{self._clock(now)}  {line:<70}", end="", flush=True)

    def _clock(self, now: float) -> str:
        minutes, seconds = divmod(int(now - self.start), 60)
        return f"{minutes}:{seconds:02d}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="video-breakdown", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="analyse one video")
    one.add_argument("video", type=Path)
    one.add_argument("-o", "--output", type=Path, help="result folder (default: results/<video name>)")
    one.add_argument("--title", help="title of the results page (default: the file name)")
    one.add_argument("--cache", type=Path, help="where finished steps are kept, for example on Google Drive")
    one.add_argument("--zip", type=Path, help="also save everything in this zip file")
    add_settings(one)
    web = commands.add_parser("serve", help="open the web interface")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--data", type=Path, default=Path("results"), help="where results are kept")
    web.add_argument("--cache", type=Path, help="where finished steps are kept (default: inside --data)")
    web.add_argument("--videos", type=Path, help="folder of videos that can be picked without uploading")
    web.add_argument("--copies", type=Path, help="folder where the zip of each finished video is also saved")
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        from .server import create_app

        print(f"Open http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}", flush=True)
        uvicorn.run(create_app(args.data, args.videos, args.cache, args.copies), host=args.host, port=args.port, log_level="warning")
        return 0

    from .export import pack
    from .pipeline import STEPS, run

    show = Display(STEPS)
    try:
        settings = Settings.from_dict({f.name: getattr(args, f.name) for f in fields(Settings)})
        folder = args.output or Path("results") / args.video.stem
        page = run(args.video, folder, settings, show, args.title, args.cache)
        if args.zip:
            print(f"Saved: {pack(folder, args.zip)}")
    except (ValueError, RuntimeError, OSError) as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to go on from here.", file=sys.stderr)
        return 130
    print(f"Done: {page}")
    return 0
