"""Run one analysis in its own process.

When it ends, the system takes back all its memory, also on the graphics card. If memory runs out, only
the analysis stops, not the web interface. And it can be stopped at any moment.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

OUT_OF_MEMORY = ("The system stopped the analysis, most likely because memory ran out. Continue goes on from the last "
                 "finished step.")


def _work(connection: Any, video: str, folder: str, settings: dict[str, Any], title: str, cache: str) -> None:
    if hasattr(os, "setsid"):
        os.setsid()  # its own group, so that ffmpeg stops with it
    from .config import Settings
    from .pipeline import run

    last: dict[str, float] = {}

    def report(step: str, fraction: float) -> None:
        now = time.monotonic()
        if fraction in (0, 1) or now - last.get(step, 0) > 0.3:
            last[step] = now
            connection.send((step, fraction))

    try:
        run(Path(video), Path(folder), Settings.from_dict(settings), report, title, Path(cache))
        connection.send(("done", ""))
    except Exception as error:  # shown to the person; the details go to the terminal
        traceback.print_exc()
        connection.send(("failed", str(error) or type(error).__name__))


def _assist(connection: Any, settings: dict[str, Any]) -> None:
    """Keeps the language model loaded and answers one question after the other."""
    if hasattr(os, "setsid"):
        os.setsid()
    import json

    from .brain import Brain, answer
    from .config import Settings

    model = None
    while True:
        try:
            question, folder, now = connection.recv()
        except EOFError:
            return
        try:
            model = model or Brain(Settings.from_dict(settings))
            result = json.loads((Path(folder) / "result.json").read_text(encoding="utf-8"))
            connection.send((True, answer(model, question, result, Path(folder), now)))
        except Exception as error:
            traceback.print_exc()
            connection.send((False, str(error) or type(error).__name__))


class Assistant:
    """The language model in its own process. It is closed when an analysis needs the graphics card."""

    PATIENCE = 900  # seconds; the first question also downloads and loads the model

    def __init__(self, settings: dict[str, Any]):
        context = multiprocessing.get_context("spawn")
        self.model = settings["language_model"]
        self.connection, theirs = context.Pipe()
        self.process = context.Process(target=_assist, args=(theirs, settings), daemon=True)
        self.process.start()
        theirs.close()
        self.lock = threading.Lock()

    def ask(self, question: str, folder: Path, now: float | None) -> str:
        with self.lock:
            try:
                self.connection.send((question, str(folder), now))
                if not self.connection.poll(self.PATIENCE):
                    self.close()
                    raise RuntimeError("The model took too long. Try again.")
                good, text = self.connection.recv()
            except (EOFError, OSError):
                raise RuntimeError("The model was closed, because memory ran out or an analysis started. Try again.") from None
        if not good:
            raise RuntimeError(text)
        return text

    def close(self) -> None:
        if self.process.is_alive():
            self.process.kill()
        self.process.join()


class Worker:
    def __init__(self, video: Path, folder: Path, settings: dict[str, Any], title: str, cache: Path):
        context = multiprocessing.get_context("spawn")
        self.connection, theirs = context.Pipe(duplex=False)
        self.process = context.Process(target=_work, args=(theirs, str(video), str(folder), settings, title, str(cache)))
        self.process.start()
        theirs.close()  # so that reading ends when the process does
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True
        try:
            if hasattr(os, "killpg") and os.getpgid(self.process.pid) == self.process.pid:
                os.killpg(self.process.pid, signal.SIGKILL)
            else:
                self.process.kill()
        except ProcessLookupError:
            pass

    def follow(self, report: Callable[[str, float], None]) -> tuple[str, str]:
        """Wait for the end and return (state, message)."""
        outcome = None
        try:
            while True:
                kind, value = self.connection.recv()
                if kind in ("done", "failed"):
                    outcome = (kind, value)
                else:
                    report(kind, value)
        except EOFError:
            pass
        self.process.join()
        if outcome:
            return outcome
        return ("stopped", "Stopped. Finished steps are kept.") if self.stopped else ("failed", OUT_OF_MEMORY)
