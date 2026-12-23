"""What the picture shows: shots, scenes, objects and text on screen."""

from __future__ import annotations

import os
import re
import threading
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import Settings
from .watch import Look, Watcher

MOST_SCENES = 240
PICTURE = 640        # width of the saved pictures
PICTURE_EVERY = 10   # seconds between two saved pictures of a long shot
SETTLE = 0.6         # seconds after a cut before the picture is kept: titles and fades need time to appear
STILL = 2.5          # mean difference (0-255) under which the screen has not changed since it was last read
READ_WIDTH = 960
BATCH = 8            # frames given to the object model at once on a graphics card
SURE_TEXT = 0.75     # score a line of text needs

CLEAN = {"Moniter/TV": "TV", "Cabinet/shelf": "Shelf", "Handbag/Satchel": "Handbag", "Picture/Frame": "Picture",
         "Bowl/Basin": "Bowl", "Trash bin Can": "Bin", "Barrel/bucket": "Bucket", "Bakset": "Basket",
         "Pen/Pencil": "Pencil", "Other Shoes": "Shoes", "Leather Shoes": "Shoes", "Street Lights": "Street light",
         "Dinning Table": "Table", "Head Phone": "Headphones"}


def nice_label(name: str) -> str:
    name = CLEAN.get(name, name.split("/")[0]).strip()
    return name[:1].upper() + name[1:].lower() if name.upper() != name else name


class Objects:
    def __init__(self, settings: Settings):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        from .speech import pick_device

        self.torch, self.device = torch, pick_device(settings.device)
        self.prepare = AutoImageProcessor.from_pretrained(settings.object_model, use_fast=True)
        self.model = AutoModelForObjectDetection.from_pretrained(settings.object_model).to(self.device).eval()
        self.score = settings.object_score

    def __call__(self, frames: list[np.ndarray]) -> list[list[list[Any]]]:
        """For each frame, return [label, score, x, y, width, height], from 0 to 1, the surest first."""
        images = [self.torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1) for f in frames]
        try:
            seen = self._look(images)
        except self.torch.OutOfMemoryError:  # another step needs the graphics card more: go on without it
            self.device = "cpu"
            self.model = self.model.to("cpu")
            seen = self._look(images)
        return [self._read(found) for found in self.prepare.post_process_object_detection(
            seen, threshold=self.score, target_sizes=[(1, 1)] * len(frames))]

    def _look(self, images: list[Any]) -> Any:
        with self.torch.inference_mode():
            return self.model(**self.prepare(images=images, return_tensors="pt", device=self.device))

    def _read(self, found: dict[str, Any]) -> list[list[Any]]:
        out: list[list[Any]] = []
        for score, label, box in sorted(zip(found["scores"].tolist(), found["labels"].tolist(), found["boxes"].tolist(),
                                            strict=True), reverse=True):
            x1, y1, x2, y2 = (min(1.0, max(0.0, v)) for v in box)
            name = nice_label(self.model.config.id2label[label])
            same = any(o[0] == name and _covers(o[2:], (x1, y1, x2 - x1, y2 - y1)) for o in out)
            if name != "None" and not same and x2 > x1 and y2 > y1:
                out.append([name, round(score, 2), round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)])
        return out


def _covers(a: Any, b: Any) -> bool:
    """Do two boxes with the same label show the same thing?"""
    w, h = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]), min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w > 0 and h > 0 and w * h > 0.6 * min(a[2] * a[3], b[2] * b[3])


class Reader:
    """Reads the text on screen with RapidOCR. Its models come inside the package."""

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            raise RuntimeError('Reading the text on screen needs: pip install --no-deps rapidocr-onnxruntime '
                               "&& pip install pyclipper shapely six") from None
        self.read = RapidOCR(intra_op_num_threads=1)

    def __call__(self, frame: np.ndarray) -> list[list[Any]]:
        """Return [text, score, x, y, width, height], from 0 to 1, top to bottom."""
        h, w = frame.shape[:2]
        if w > READ_WIDTH:
            frame = cv2.resize(frame, (READ_WIDTH, round(h * READ_WIDTH / w)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        lines = []
        for points, text, score in self.read(np.ascontiguousarray(frame), use_cls=False)[0] or []:
            p = np.array(points, float)
            (x1, y1), (x2, y2) = p.min(0), p.max(0)
            text = spaced(str(text))
            if float(score) >= SURE_TEXT and sum(c.isalnum() for c in text) >= 2:
                lines.append([text, round(float(score), 2), *(round(float(v), 4) for v in (
                    x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h))])
        return lines


_GLUED = re.compile(r"(?<=[a-z])(for|and|of|the|in|to|on|by|with)(?=[A-Z])|(?<=[a-z]t)(of)$")


def spaced(text: str) -> str:
    """Put back the spaces the reader drops: "CentersforDisease" to "Centers for Disease"."""
    text = re.sub(r"(?<=[a-z]{4}[yhne])and(?= [A-Z])", " and", text)  # Healthand Human
    text = _GLUED.sub(lambda m: f" {m[0]} ", text)
    text = re.sub(r"(?<=[A-Z]{2})(?=[A-Z][a-z]{2})", " ", text)      # CDCDeputy to CDC Deputy
    text = re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", text)
    text = re.sub(r"(?<=[a-z])(?=[A-Z]\.)", " ", text)               # MichaelF. to Michael F.
    text = re.sub(r"(?<=[A-Z]\.)(?=[A-Za-z][a-z]{2})", " ", text)    # F.Iademarco to F. Iademarco
    text = re.sub(r"([,;:])(?=[^\s\d])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


class Queue:
    """Work for a few threads. `add` waits when too much is unfinished, so that the frames do not fill the memory."""

    def __init__(self, threads: int, most: int):
        self.pool, self.room = ThreadPoolExecutor(threads), threading.Semaphore(most)

    def add(self, work: Callable[[Any], Any], item: Any, now: bool = False) -> Future:
        if now:
            done: Future = Future()
            done.set_result(work(item))
            return done
        self.room.acquire()
        job = self.pool.submit(work, item)
        job.add_done_callback(lambda _: self.room.release())
        return job


class PictureWatcher(Watcher):
    """Notes the cuts, saves a picture of each shot, detects objects and reads the screen."""

    def __init__(self, cache: Path, settings: Settings):
        super().__init__(cache)
        self.settings, self.fps = settings, settings.detect_fps
        self.objects: Objects | None = None
        self.reader: Reader | None = None
        self.step = max(1, round(self.fps / settings.objects_fps))
        # Finding objects and reading text run beside the reading of the video, on the other processor cores.
        self.finders = Queue(1, 4)
        self.readers = Queue(max(1, min(6, (os.cpu_count() or 2) - 1)), 12)

    def start(self, first: int, archive: zipfile.ZipFile) -> None:
        super().start(first, archive)
        if self.settings.objects and self.objects is None:
            self.objects = Objects(self.settings)
        if self.settings.read_text and self.reader is None:
            self.reader = Reader()
        self.out: dict[str, Any] = {"cuts": [], "pictures": [], "objects": [], "text": []}
        self.shot = self.taken = self.read_at = -1e9
        self.shot = first / self.fps
        self.new = True
        self.last_read: np.ndarray | None = None
        self.waiting: list[tuple[float, np.ndarray]] = []

    def see(self, index: int, time: float, frame: np.ndarray, cut: bool, seen: Look) -> None:
        if cut:
            self.out["cuts"].append(round(time, 3))
            self.shot, self.new = time, True
        settled = time - self.shot >= SETTLE - 1e-6
        if self.new or time - self.taken >= PICTURE_EVERY:
            # The first frame of a shot is kept at once, and replaced when the picture has settled.
            if not self.new or settled:
                self._picture(time, frame, seen)
                self.new = False
            elif not self.out["pictures"] or self.out["pictures"][-1]["t"] < self.shot:
                self._picture(time, frame, seen)
        if self.objects and index % self.step == 0:
            self.waiting.append((time, frame))
            if len(self.waiting) == (1 if self._on_processor() else BATCH):
                self._find()
        if self.reader and settled and (time - self.read_at >= self.settings.text_every or self.shot > self.read_at):
            tiny = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (192, 108), interpolation=cv2.INTER_AREA).astype(np.int16)
            if self.last_read is None or np.abs(tiny - self.last_read).mean() > STILL:
                self.last_read = tiny
                self.out["text"].append([round(time, 3), self.readers.add(self.reader, frame)])
            elif self.out["text"]:  # nothing changed: the same text is still there
                self.out["text"].append([round(time, 3), self.out["text"][-1][1]])
            self.read_at = time

    def _picture(self, time: float, frame: np.ndarray, seen: Look) -> None:
        from .faces import stamp

        name = f"{stamp(time)}.jpg"
        h, w = frame.shape[:2]
        if w > PICTURE:
            frame = cv2.resize(frame, (PICTURE, round(h * PICTURE / w)), interpolation=cv2.INTER_AREA)
        self.add_image(name, frame, 85)
        self.taken = time
        colours = np.round(seen[1].ravel() * 255).astype(int)
        self.out["pictures"].append({"t": round(time, 3), "name": name, "colours": colours.tolist()})

    def _on_processor(self) -> bool:
        """Without a graphics card, the model already keeps every core busy."""
        return getattr(self.objects, "device", "cpu") != "cuda"

    def _find(self) -> None:
        if self.waiting:
            times, frames = zip(*self.waiting, strict=True)
            self.out["objects"].append((times, self.finders.add(self.objects, list(frames), now=self._on_processor())))
            self.waiting = []

    def finish(self) -> dict[str, Any]:
        self._find()
        self.out["objects"] = [[round(t, 3), boxes] for times, found in self.out["objects"]
                               for t, boxes in zip(times, found.result(), strict=True)]
        self.out["text"] = [[t, lines.result()] for t, lines in self.out["text"]]
        return self.out


def join(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    return {k: [x for p in pieces for x in p[k]] for k in ("cuts", "pictures", "objects", "text")}


def find_shots(seen: dict[str, Any], duration: float) -> list[dict[str, Any]]:
    """Every shot with its pictures. Shots shorter than 0.4 s are joined to the one before."""
    edges = [0.0]
    for t in seen["cuts"]:
        if t - edges[-1] >= 0.4 and duration - t >= 0.2:
            edges.append(t)
    shots = [{"start": a, "end": b, "pictures": []} for a, b in zip(edges, [*edges[1:], round(duration, 3)], strict=True)]
    i = 0
    for picture in seen["pictures"]:
        while i + 1 < len(shots) and picture["t"] >= shots[i + 1]["start"]:
            i += 1
        shots[i]["pictures"].append(picture)
    for shot in shots:  # the early picture is only useful when nothing better came
        good = [p for p in shot["pictures"] if p["t"] - shot["start"] >= SETTLE - 0.01]
        shot["pictures"] = good or shot["pictures"]
    return shots


def find_scenes(shots: list[dict[str, Any]], wanted: float) -> list[dict[str, Any]]:
    """Join neighbouring shots into scenes of about `wanted` seconds.

    The most similar neighbours are joined first, so a dialogue that goes back and forth between two people
    stays together. Long shots are cut, so that a two-hour lecture is not one scene.
    """
    parts: list[dict[str, Any]] = []
    for shot in shots:
        length = shot["end"] - shot["start"]
        n = max(1, round(length / (wanted * 2)))
        for k in range(n):
            a, b = shot["start"] + k * length / n, shot["start"] + (k + 1) * length / n
            own = [p for p in shot["pictures"] if a <= p["t"] < b] or shot["pictures"][:1]
            parts.append({"start": a, "end": b, "shots": 1, "pictures": own, "fixed": n > 1})

    wanted = max(wanted, (shots[-1]["end"] - shots[0]["start"]) / MOST_SCENES)

    def colours(part: dict[str, Any]) -> list[np.ndarray]:
        return [np.asarray(p["colours"], np.float32) for p in part["pictures"]] or [np.ones(432, np.float32)]

    def distance(a: dict[str, Any], b: dict[str, Any]) -> float:
        """The closest pair of pictures, and a penalty that keeps the lengths even."""
        if (a["fixed"] or b["fixed"]) and a["end"] - a["start"] + b["end"] - b["start"] > wanted:
            return float("inf")
        length = (b["end"] - a["start"]) / wanted
        if length > 2:
            return float("inf")
        near = min(cv2.compareHist(x, y, cv2.HISTCMP_BHATTACHARYYA) for x in colours(a)[-4:] for y in colours(b)[:4])
        return float(near) * 0.8 + length * 0.5

    duration = shots[-1]["end"] - shots[0]["start"]
    most = min(MOST_SCENES, round(duration / (wanted / 2)) + 3)  # each scene costs the language model a few seconds
    far = [distance(a, b) for a, b in zip(parts, parts[1:], strict=False)]
    while far:
        i = int(np.argmin(far))
        short = min(p["end"] - p["start"] for p in parts) < 3
        if far[i] == float("inf") or (len(parts) <= most and far[i] > (0.75 if not short else 1.4)):
            break
        a, b = parts[i], parts.pop(i + 1)
        parts[i] = {"start": a["start"], "end": b["end"], "shots": a["shots"] + b["shots"],
                    "pictures": a["pictures"] + b["pictures"], "fixed": a["fixed"] or b["fixed"]}
        far.pop(i)
        for j in (i - 1, i):  # only the neighbours of the new scene have changed
            if 0 <= j < len(far):
                far[j] = distance(parts[j], parts[j + 1])
    return [{"id": i, "start": round(p["start"], 3), "end": round(p["end"], 3), "shots": p["shots"],
             "pictures": [q["name"] for q in _spread(p["pictures"], 4)]} for i, p in enumerate(parts, 1)]


def _spread(items: list[Any], most: int) -> list[Any]:
    if len(items) <= most:
        return items
    return [items[round(i * (len(items) - 1) / (most - 1))] for i in range(most)]


def object_table(objects: list[Any], step: float) -> list[dict[str, Any]]:
    """For each kind of object: how long it is visible, when, and how many at once at most."""
    times: dict[str, list[float]] = defaultdict(list)
    most: Counter = Counter()
    best: dict[str, tuple[float, float]] = {}
    for t, boxes in objects:
        for name, n in Counter(b[0] for b in boxes).items():
            times[name].append(t)
            most[name] = max(most[name], n)
        for b in boxes:
            if b[1] > best.get(b[0], (0, 0))[0]:
                best[b[0]] = (b[1], t)
    table = []
    for name, at in times.items():
        ranges: list[list[float]] = []
        for t in at:
            if ranges and t - ranges[-1][1] <= max(2.0, step * 3):  # a short miss is not an absence
                ranges[-1][1] = t
            else:
                ranges.append([t, t])
        if len(at) >= 2:
            table.append({"name": name, "seconds": round(len(at) * step, 1), "most": most[name], "clearest": best[name][1],
                          "ranges": [[round(a, 2), round(b + step, 2)] for a, b in ranges]})
    return sorted(table, key=lambda o: -o["seconds"])


def _same(a: str, b: str) -> bool:
    from difflib import SequenceMatcher

    a, b = (re.sub(r"\W", "", x.lower()) for x in (a, b))
    return a == b or SequenceMatcher(None, a, b).ratio() > 0.8


def text_on_screen(readings: list[Any], every: float) -> list[dict[str, Any]]:
    """One row for each piece of text, with the time it stays on screen."""
    rows: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for t, lines in readings:
        live = [r for r in live if t - r["end"] <= every * 1.5]
        now = []
        for text, score, x, y, w, h in lines:
            old = next((r for r in live if r not in now and _same(r["text"], text)
                        and abs(r["box"][1] - y) < 0.05 and abs(r["box"][0] - x) < 0.1), None)
            if old:
                old["end"] = t
                if score > old["score"]:
                    old.update(text=text, score=score)
            else:
                old = {"start": t, "end": t, "text": text, "score": score, "box": [x, y, w, h]}
                rows.append(old)
            now.append(old)
        live = list({id(r): r for r in now + live}.values())
    for r in rows:
        r["end"] = round(r["end"] + 0.5, 3)
    return [r for r in rows if r["end"] - r["start"] > 0.6 or r["score"] >= 0.9]  # letters that still move are misread


NOT_NAMES = set("""about academy administration agency america american and association bank board breaking bureau business
by center centers centre channel chapter chief city college commission committee company congress control corporation council
country county day department director disease division editor education episode executive federal for foundation from general
government group health hospital house human inc institute international journal laboratory laboratories live manager media
medical medicine member minister ministry morning music national network new news office officer order original part party
people police president prevention production productions professor program project public publishing report research room school
science sciences scientific secretary senate senator series service services show society special state states station story
street studio studios subscribe summit support surveillance system team technology television the times tonight trust united
university video vice week weekly with world year""".split())
DEGREES = re.compile(r"\b(M\.?D|Ph\.?D|M\.?P\.?H|M\.?B\.?A|M\.?S\.?c?|B\.?S\.?c?|FAC[A-Z]|R\.?N|Esq|Jr|Sr|J\.?D|D\.?O|CPA|MA|BA)\b\.?")
WORD = re.compile(r"^(?:[A-Z]\.|(?:Mc|Mac|O'|De|Le|La|Van|Al-)?[A-Z][a-z'’\-]+(?:-[A-Z][a-z]+)?)$")


def person_name(line: str) -> str:
    """"Michael F. lademarco, MD, MPH" to "Michael F. Iademarco". Empty when the line is not a name."""
    line = re.sub(r",\s*[A-Z][A-Z., ]*$", "", line)  # degrees: ", MD, MPH"
    line = re.sub(r"^(Dr|Prof|Mr|Mrs|Ms|Sir)\.?\s+", "", DEGREES.sub("", line))
    line = re.sub(r"[,;:|]+\s*$", "", re.sub(r"\s*,\s*(?=,|$)", "", line)).strip(" ,.-")
    words = line.split()
    if line.isupper():
        words = [w.title() for w in words]
    words = [re.sub(r"^l(?=[a-z]{3})", "I", w) for w in words]  # the reader takes a capital I for an l
    if not 2 <= len(words) <= 4 or not all(WORD.match(w) for w in words):
        return ""
    long = [w for w in words if not w.endswith(".")]
    if len(long) < 2 or any(w.lower() in NOT_NAMES for w in words) or max(map(len, long)) > 16:
        return ""
    return " ".join(words)


def captions(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The names shown in the lower half of the screen."""
    out = []
    for r in rows:
        name = person_name(r["text"]) if r["box"][1] > 0.5 else ""
        if name:
            role = next((o["text"] for o in rows if o is not r and abs(o["start"] - r["start"]) < 2
                         and 0 < o["box"][1] - r["box"][1] < 0.15), "")
            out.append({"name": name, "role": role, "start": r["start"], "end": r["end"]})
    return out


def fill(scenes: list[dict[str, Any]], objects: list[Any], rows: list[dict[str, Any]]) -> None:
    """Add to each scene the objects that are visible the longest, and the text on screen."""
    for scene in scenes:
        own: Counter = Counter(name for t, boxes in objects if scene["start"] <= t < scene["end"] for name in {b[0] for b in boxes})
        scene["objects"] = [name for name, _ in own.most_common(12)]
        scene["text"] = list(dict.fromkeys(r["text"] for r in rows if r["start"] < scene["end"] and r["end"] > scene["start"]))[:20]


def keep_used(folder: Path, scenes: list[dict[str, Any]]) -> None:
    """Only the pictures the page shows. The others stay in the saved steps."""
    used = {p for s in scenes for p in s["pictures"]}
    for path in folder.glob("*.jpg"):
        if path.name not in used:
            path.unlink()


def compact(objects: list[Any]) -> dict[str, Any]:
    """The boxes as small whole numbers: a two-hour video has a hundred thousand of them."""
    labels = sorted({b[0] for _, boxes in objects for b in boxes})
    index = {name: i for i, name in enumerate(labels)}
    return {"labels": labels, "frames": [[t, [[index[b[0]], round(b[1] * 100), *(round(v * 1000) for v in b[2:])] for b in boxes]]
                                         for t, boxes in objects if boxes]}
