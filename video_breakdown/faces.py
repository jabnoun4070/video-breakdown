"""Find faces, follow them from frame to frame, and save crops."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import Settings
from .files import MODELS, download
from .media import VideoInfo
from .watch import Look, Watcher, unpack, watch  # noqa: F401

MAX_GAP = 1.0     # seconds a face may be missed before its track ends
MIN_HITS = 3      # shorter tracks are usually false detections

DNN_FILES = {
    "deploy.prototxt": (
        "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
        "dcd661dc48fc9de0a341db1f666a2164ea63a67265c7f779bc12d6b3f2fa67e9"),
    "res10_300x300_ssd_iter_140000.caffemodel": (
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/"
        "res10_300x300_ssd_iter_140000.caffemodel",
        "2a56a11a57a4a295956b0660b4a3d76bbdca2206c4961cea8efe7d95c7cb2f2d"),
}

Box = tuple[float, float, float, float, float]  # x, y, width, height, score


class YuNet:
    """Looks at a smaller picture than the crops are cut from: twice as fast, and it finds the same faces."""

    WIDTH = 640

    def __init__(self, settings: Settings):
        self.net = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), settings.face_score, 0.3)

    def __call__(self, frame: np.ndarray) -> list[Box]:
        scale = min(1.0, self.WIDTH / frame.shape[1])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.net.setInputSize((frame.shape[1], frame.shape[0]))
        found = self.net.detect(frame)[1]
        return [] if found is None else [(*(float(v) / scale for v in f[:4]), float(f[14])) for f in found]


class DNN:
    """OpenCV's older SSD detector."""

    def __init__(self, settings: Settings):
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            raise RuntimeError('The dnn detector needs OpenCV 4: pip install "opencv-python-headless<5"')
        self.net = cv2.dnn.readNetFromCaffe(*(str(download(n, *source)) for n, source in DNN_FILES.items()))
        # This network gives lower scores than the others, so its bar is lower.
        self.score = min(settings.face_score, 0.5)

    def __call__(self, frame: np.ndarray) -> list[Box]:
        h, w = frame.shape[:2]
        self.net.setInput(cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104, 177, 123)))
        boxes = []
        for _, _, score, x1, y1, x2, y2 in self.net.forward()[0, 0]:
            if score >= self.score:
                boxes.append((float(x1 * w), float(y1 * h), float((x2 - x1) * w), float((y2 - y1) * h), float(score)))
        return boxes


class MTCNN:
    def __init__(self, settings: Settings):
        try:
            from facenet_pytorch import MTCNN as Network
        except ImportError:
            raise RuntimeError("The mtcnn detector needs: pip install --no-deps facenet-pytorch") from None
        from .speech import pick_device

        self.net = Network(keep_all=True, min_face_size=settings.min_face, device=pick_device(settings.device))
        self.score = settings.face_score

    def __call__(self, frame: np.ndarray) -> list[Box]:
        boxes, scores = self.net.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if boxes is None:
            return []
        return [(float(a), float(b), float(c - a), float(d - b), float(s))
                for (a, b, c, d), s in zip(boxes, scores, strict=True) if s >= self.score]


def iou(a: Box | list, b: Box | list) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


class Detector:
    """One detector, or several whose duplicate boxes are merged."""

    def __init__(self, settings: Settings):
        kinds = {"yunet": YuNet, "dnn": DNN, "mtcnn": MTCNN}
        self.parts = [kinds[name](settings) for name in settings.detector.split("+")]
        self.min_face = settings.min_face

    def __call__(self, frame: np.ndarray) -> list[Box]:
        h, w = frame.shape[:2]
        kept: list[Box] = []
        for part in self.parts:
            new = []
            for x, y, bw, bh, score in part(frame):
                x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
                box = (x1, y1, x2 - x1, y2 - y1, score)
                if min(box[2], box[3]) >= self.min_face and all(iou(box, k) < 0.4 for k in kept):
                    new.append(box)
            kept += new
        return kept


def _crop(frame: np.ndarray, box: Box, margin: float = 0.2) -> np.ndarray:
    x, y, w, h, _ = box
    x1, y1 = max(0, int(x - w * margin)), max(0, int(y - h * margin))
    return frame[y1:int(y + h * (1 + margin)), x1:int(x + w * (1 + margin))]


def stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}h{ms // 60000 % 60:02d}m{ms // 1000 % 60:02d}s{ms % 1000:03d}"


class FaceWatcher(Watcher):
    """Detects the faces in every frame and keeps some of their pictures."""

    data = "boxes.json"

    def __init__(self, cache: Path, settings: Settings):
        super().__init__(cache)
        self.settings, self.fps = settings, settings.detect_fps
        self.detector: Detector | None = None
        self.crop_step = max(1, round(self.fps / settings.crop_fps)) if settings.crop_fps else 0

    def start(self, first: int, archive: zipfile.ZipFile) -> None:
        super().start(first, archive)
        self.detector = self.detector or Detector(self.settings)
        self.folder, self.frames = stamp(first / self.fps)[:6], []

    def see(self, index: int, time: float, frame: np.ndarray, cut: bool, seen: Look) -> None:
        h, w = frame.shape[:2]
        boxes = []
        for n, box in enumerate(self.detector(frame)):
            name = ""
            if self.crop_step and index % self.crop_step == 0:
                name = f"{self.folder}/{stamp(time)}_{n + 1}.jpg"
                self.add_image(name, _crop(frame, box))
            x, y, bw, bh, score = box
            boxes.append([round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4), round(score, 3), name])
        self.frames.append({"t": round(time, 3), "cut": cut, "boxes": boxes})

    def finish(self) -> list[dict[str, Any]]:
        return self.frames


def scan(video: Path, info: VideoInfo, settings: Settings, cache: Path, work: Path,
         progress: Callable[[float], None]) -> list[dict[str, Any]]:
    """Detect faces over the whole video."""
    watcher = FaceWatcher(cache, settings)
    watch(video, info, [watcher], settings.detect_fps, settings.detect_width, work, progress)
    return [frame for piece in watcher.pieces() for frame in piece]


def _likeness(a: list, b: list) -> float:
    """Overlap, with some credit for close boxes of the same size (fast movement)."""
    overlap = iou(a, b)
    if overlap > 0:
        return overlap
    size = max(a[2], b[2])
    far = max(abs(a[0] + a[2] / 2 - b[0] - b[2] / 2), abs(a[1] + a[3] / 2 - b[1] - b[3] / 2))
    same_size = 0.6 < a[2] / max(b[2], 1e-6) < 1.6
    return 0.05 if same_size and far < size * 1.2 else 0.0


def track(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Link detections into tracks. A track is one face in one shot, not one person."""
    done: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for frame in frames:
        t = frame["t"]
        if frame["cut"]:
            done, live = done + live, []
        done += [k for k in live if t - k["points"][-1][0] > MAX_GAP]
        live = [k for k in live if t - k["points"][-1][0] <= MAX_GAP]
        pairs = sorted(((_likeness(k["points"][-1][1:5], box), i, j)
                        for i, k in enumerate(live) for j, box in enumerate(frame["boxes"])), reverse=True)
        used_tracks, used_boxes = set(), set()
        for score, i, j in pairs:
            if score <= 0 or i in used_tracks or j in used_boxes:
                continue
            used_tracks.add(i)
            used_boxes.add(j)
            live[i]["points"].append([t, *frame["boxes"][j]])
        for j, box in enumerate(frame["boxes"]):
            if j not in used_boxes:
                live.append({"points": [[t, *box]]})
    done += live
    done = sorted((k for k in done if len(k["points"]) >= MIN_HITS), key=lambda k: k["points"][0][0])
    for number, item in enumerate(done, 1):
        points = item["points"]
        crops = [p for p in points if p[6]]
        item.update(
            id=number, start=points[0][0], end=points[-1][0],
            cover=max(crops, key=lambda p: p[5] * p[3] * p[4])[6] if crops else "",
            clear=round(max((p[5] * p[3] * p[4] for p in crops), default=0.0), 5))
    return done
