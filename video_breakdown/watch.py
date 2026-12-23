"""Read the pictures of the video once, and show them to everything that looks at them.

Each watcher keeps its own small files, one for each five minutes. A stopped run goes on after the last one,
and changing one watcher does not make the others work again.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .media import VideoInfo, read_frames

CHUNK_SECONDS = 300
# A new shot changes both the picture (0-255) and its colours (0-1). Movement alone changes only the first,
# and dark scenes change little, so one high limit would miss their cuts.
CUT_PICTURE, CUT_COLOURS = 12, 0.15

Look = tuple[np.ndarray, np.ndarray]


def look(frame: np.ndarray) -> Look:
    """A tiny copy of the frame and its colour histogram, to compare with the next one."""
    tiny = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_AREA).astype(np.int16)
    small = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    colours = cv2.calcHist([small], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
    return tiny, cv2.normalize(colours, colours, 1, 0, cv2.NORM_L1)


def is_cut(before: Look, now: Look) -> bool:
    return bool(np.abs(now[0] - before[0]).mean() > CUT_PICTURE
                and cv2.compareHist(before[1], now[1], cv2.HISTCMP_BHATTACHARYYA) > CUT_COLOURS)


class Watcher:
    """Base class. `see` gets every frame; what `finish` returns is saved with the images added on the way."""

    data = "data.json"

    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)

    def saved(self, number: int) -> Path:
        return self.cache / f"{number:04d}.zip"

    def start(self, first: int, archive: zipfile.ZipFile) -> None:
        self.archive = archive

    def see(self, index: int, time: float, frame: np.ndarray, cut: bool, seen: Look) -> None:
        raise NotImplementedError

    def finish(self) -> Any:
        raise NotImplementedError

    def add_image(self, name: str, image: np.ndarray, quality: int = 90) -> None:
        self.archive.writestr(name, cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes())

    def pieces(self) -> list[Any]:
        """What was saved, piece by piece."""
        out = []
        for path in sorted(self.cache.glob("*.zip")):
            with zipfile.ZipFile(path) as archive:
                out.append(json.loads(archive.read(self.data)))
        return out


def watch(video: Path, info: VideoInfo, watchers: list[Watcher], fps: float, width: int, work: Path,
          progress: Callable[[float], None]) -> None:
    work.mkdir(parents=True, exist_ok=True)
    chunk_frames = max(1, round(CHUNK_SECONDS * fps))
    total = max(1, int(info.duration * fps + 1e-6))
    for number, first in enumerate(range(0, total, chunk_frames)):
        busy = [w for w in watchers if not w.saved(number).exists()]
        if not busy:
            progress(min(1, (first + chunk_frames) / total))
            continue
        count = min(chunk_frames, total - first)
        early = 1 if first else 0  # one frame of the previous piece, to see a cut between the two
        archives = [zipfile.ZipFile(work / f"piece{i}.zip", "w", zipfile.ZIP_STORED) for i in range(len(busy))]
        for w, archive in zip(busy, archives, strict=True):
            w.start(first, archive)
        before: Look | None = None
        for k, frame in enumerate(read_frames(video, info, (first - early) / fps, count + early, fps, width)):
            index = first - early + k
            seen = look(frame)
            if index >= first:
                cut = before is not None and is_cut(before, seen)
                for w in busy:
                    w.see(index, index / fps, frame, cut, seen)
                progress((index + 1) / total)
            before = seen
        for w, archive in zip(busy, archives, strict=True):
            archive.writestr(w.data, json.dumps(w.finish()))
            archive.close()
            part = w.saved(number).with_suffix(".part")
            shutil.copyfile(archive.filename, part)
            part.replace(w.saved(number))
            Path(archive.filename).unlink()


def unpack(cache: Path, folder: Path) -> None:
    """Put the images of a finished watcher in `folder`."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for saved in sorted(cache.glob("*.zip")):
        with zipfile.ZipFile(saved) as archive:
            archive.extractall(folder, [n for n in archive.namelist() if n.endswith(".jpg")])
