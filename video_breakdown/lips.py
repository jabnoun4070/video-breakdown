"""Who on screen is talking: compares the movement of each mouth with the sound.

Inference-only version of LR-ASD, https://github.com/Junhua-Liao/LR-ASD (MIT licence, see
models/LICENSE-lr-asd.txt). Layer names match its published weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from torch import nn

from .config import Settings
from .files import MODELS
from .media import SAMPLE_RATE, VideoInfo, read_frames

FPS, SIZE = 25, 112
WINDOWS = (2, 4, 6)   # seconds; the scores of the three are averaged
PIECE = 60            # seconds of video read at once
AROUND = 0.3          # seconds of silence kept around the speech
SHORTEST = 0.4        # seconds; a shorter look at a face says nothing


def _norm(kind: type[nn.Module], size: int) -> nn.Module:
    return kind(size, momentum=0.01, eps=0.001)


class SoundBlock(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()

        def conv(i: int, o: int, size: tuple[int, int]) -> nn.Module:
            return nn.Conv2d(i, o, size, padding=(size[0] // 2, size[1] // 2), bias=False)

        self.m_1, self.m_norm_1 = conv(a, b // 2, (5, 1)), _norm(nn.BatchNorm2d, b // 2)
        self.m_2, self.m_norm_2 = conv(b // 2, b, (3, 1)), _norm(nn.BatchNorm2d, b)
        self.t_1, self.t_norm_1 = conv(b, b, (1, 5)), _norm(nn.BatchNorm2d, b)
        self.t_2, self.t_norm_2 = conv(b, b, (1, 3)), _norm(nn.BatchNorm2d, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.m_norm_2(self.m_2(self.m_norm_1(self.m_1(x)).relu())).relu()
        return self.t_norm_2(self.t_2(self.t_norm_1(self.t_1(x)).relu())).relu()


class FaceBlock(nn.Module):
    def __init__(self, a: int, b: int, half: bool = False):
        super().__init__()

        def conv(i: int, o: int, size: tuple[int, int, int], step: int = 1) -> nn.Module:
            return nn.Conv3d(i, o, size, (1, step, step), tuple(s // 2 for s in size), bias=False)

        self.s_1, self.s_norm_1 = conv(a, b // 2, (1, 5, 5), 2 if half else 1), _norm(nn.BatchNorm3d, b // 2)
        self.s_2, self.s_norm_2 = conv(b // 2, b, (1, 3, 3)), _norm(nn.BatchNorm3d, b)
        self.t_1, self.t_norm_1 = conv(b, b, (5, 1, 1)), _norm(nn.BatchNorm3d, b)
        self.t_2, self.t_norm_2 = conv(b, b, (3, 1, 1)), _norm(nn.BatchNorm3d, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.s_norm_2(self.s_2(self.s_norm_1(self.s_1(x)).relu())).relu()
        return self.t_norm_2(self.t_2(self.t_norm_1(self.t_1(x)).relu())).relu()


class SoundEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1, self.block2, self.block3 = SoundBlock(1, 32), SoundBlock(32, 64), SoundBlock(64, 128)
        self.pool = nn.MaxPool3d((1, 1, 3), (1, 1, 2), (0, 0, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block3(self.pool(self.block2(self.pool(self.block1(x))))).mean(2).transpose(1, 2)


class FaceEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block1, self.block2, self.block3 = FaceBlock(1, 32, True), FaceBlock(32, 64), FaceBlock(64, 128)
        self.pool = nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block3(self.pool(self.block2(self.pool(self.block1(x))))).amax((3, 4)).transpose(1, 2)


class Fusion(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.attention, self.bn = nn.Conv1d(size, size, 1, bias=False), _norm(nn.BatchNorm1d, size)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat((a, b), 2).transpose(1, 2)
        return (x * self.bn(self.attention(x)).sigmoid()).transpose(1, 2)


class Memory(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru_forward = nn.GRU(256, 64, batch_first=True)
        self.gru_backward = nn.GRU(256, 64, batch_first=True)
        self.attention = Fusion(128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.gru_forward(x)[0], self.gru_backward(x.flip(1))[0].flip(1))


class Talking(nn.Module):
    """Above 0: this face makes the sound."""

    def __init__(self) -> None:
        super().__init__()
        self.visualEncoder, self.audioEncoder = FaceEncoder(), SoundEncoder()
        self.fusion, self.detector, self.last = Fusion(256), Memory(), nn.Linear(128, 2)

    def forward(self, sound: torch.Tensor, face: torch.Tensor) -> torch.Tensor:
        """(batch, 4 x frames, 13) and (batch, frames, 112, 112) to one score per frame."""
        a = self.audioEncoder(sound.unsqueeze(1).transpose(2, 3))
        v = self.visualEncoder((face.unsqueeze(1) / 255 - 0.4161) / 0.1688)
        return self.last(self.detector(self.fusion(a, v)))[..., 1]


def load(device: str) -> Talking:
    model = Talking()
    model.load_state_dict(torch.load(MODELS / "lr_asd_talkset.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def _mel_filters(count: int = 26, size: int = 512) -> np.ndarray:
    top = 2595 * np.log10(1 + SAMPLE_RATE / 2 / 700)
    bins = np.floor((size + 1) * 700 * (10 ** (np.linspace(0, top, count + 2) / 2595) - 1) / SAMPLE_RATE)
    bank = np.zeros((count, size // 2 + 1))
    for j in range(count):
        a, b, c = bins[j:j + 3].astype(int)
        bank[j, a:b] = (np.arange(a, b) - a) / (b - a)
        bank[j, b:c] = (c - np.arange(b, c)) / (c - b)
    return bank


def mfcc(audio: np.ndarray) -> np.ndarray:
    """13 coefficients every 10 ms, the same as python_speech_features with its default options."""
    signal = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float64)
    count = max(1, 1 + int(np.ceil((len(signal) - 400) / 160)))
    signal = np.append(signal, np.zeros(max(0, (count - 1) * 160 + 400 - len(signal))))
    frames = np.lib.stride_tricks.sliding_window_view(signal, 400)[::160][:count]
    power = np.abs(np.fft.rfft(frames, 512)) ** 2 / 512
    tiny = np.finfo(float).eps
    energy = np.maximum(power.sum(1), tiny)
    mel = np.log(np.maximum(power @ _mel_filters().T, tiny))
    n = np.arange(26)
    cosine = np.sqrt(2 / 26) * np.cos(np.pi * np.arange(13)[:, None] * (2 * n + 1) / 52)
    cosine[0] = np.sqrt(1 / 26)
    out = mel @ cosine.T * (1 + 11 * np.sin(np.pi * np.arange(13) / 22))
    out[:, 0] = np.log(energy)
    return out.astype(np.float32)


def _smooth(values: np.ndarray, size: int = 13) -> np.ndarray:
    half = size // 2
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(values, half, mode="edge"), size), axis=-1)


def _mouth(gray: np.ndarray, x: float, y: float, half: float) -> np.ndarray:
    """The part of the face the model was trained on: centred a little below the middle."""
    side = 1.4 * half
    scale = SIZE / side
    place = np.float32([[scale, 0, -(x - side / 2) * scale], [0, scale, -(y + 0.4 * half - side / 2) * scale]])
    return cv2.warpAffine(gray, place, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=110)


def _pieces(track: dict[str, Any], spoken: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for a, b in spoken:
        start, end = max(a, track["start"]), min(b, track["end"])
        if end - start >= SHORTEST:
            out.append((start, end))
    return out


def score_faces(video: Path, info: VideoInfo, tracks: list[dict[str, Any]], spans: list[list[float]], audio: np.ndarray,
                settings: Settings, progress: Callable[[float], None]) -> dict[str, list[list[float]]]:
    """Return {track id: [[time, score], ...]} five times per second, only where a face is visible and someone speaks."""
    from .speech import pick_device

    spoken: list[list[float]] = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - AROUND), b + AROUND
        if spoken and a <= spoken[-1][1]:
            spoken[-1][1] = max(spoken[-1][1], b)
        else:
            spoken.append([a, b])
    jobs = []  # one face, one stretch of speech: (first frame, last frame, track)
    for track in tracks:
        for a, b in _pieces(track, [tuple(s) for s in spoken]):
            while b - a > PIECE:
                jobs.append((round(a * FPS), round((a + PIECE) * FPS), track))
                a += PIECE
            jobs.append((round(a * FPS), round(b * FPS), track))
    jobs = sorted((j for j in jobs if j[1] - j[0] >= SHORTEST * FPS), key=lambda j: j[:2])
    if not jobs:
        return {}
    device = pick_device(settings.device)
    model = load(device)
    out: dict[str, list[list[float]]] = {}
    i = 0
    while i < len(jobs):  # read the video once for all the faces that are visible together
        first, last, j = jobs[i][0], jobs[i][1], i + 1
        while j < len(jobs) and jobs[j][0] <= last + FPS and max(last, jobs[j][1]) - first <= 2 * PIECE * FPS:
            last = max(last, jobs[j][1])
            j += 1
        group, i = jobs[i:j], j
        clips = [np.full((b - a, SIZE, SIZE), 110, np.uint8) for a, b, _ in group]
        paths = []
        seen = 0
        for a, b, track in group:
            t = np.arange(a, b) / FPS
            p = np.array([q[:5] for q in track["points"]], float)
            x, y, w, h = (np.interp(t, p[:, 0], p[:, c]) for c in range(1, 5))
            w, h = w * info.width, h * info.height
            paths.append([_smooth(v) for v in (x * info.width + w / 2, y * info.height + h / 2, np.maximum(w, h) / 2)])
        for k, frame in enumerate(read_frames(video, info, first / FPS, last - first, FPS, settings.detect_width)):
            seen = k + 1
            gray, scale = None, frame.shape[1] / info.width
            for (a, b, _), clip, (x, y, half) in zip(group, clips, paths, strict=True):
                n = first + k - a
                if 0 <= n < b - a:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray is None else gray
                    clip[n] = _mouth(gray, x[n] * scale, y[n] * scale, half[n] * scale)
        for (a, b, track), clip in zip(group, clips, strict=True):
            length = min(b - a, max(0, first + seen - a), (len(audio) - a * 640) // 640)
            if length < SHORTEST * FPS:
                continue
            sound = mfcc(audio[a * 640:(a + length) * 640] * 32768)
            sound = np.pad(sound, ((0, max(0, length * 4 - len(sound))), (0, 0)), mode="edge")[:length * 4]
            total, times = np.zeros(length), np.zeros(length)
            with torch.inference_mode():
                for window in WINDOWS:
                    size = window * FPS
                    for at in range(0, length, size):
                        at = max(0, min(at, length - 5))  # never less than 5 frames
                        s = torch.from_numpy(sound[at * 4:(at + size) * 4]).to(device)[None]
                        f = torch.from_numpy(clip[at:at + size]).to(device)[None].float()
                        total[at:at + size] += model(s, f)[0].float().cpu().numpy()
                        times[at:at + size] += 1
            total /= times
            for n in range(0, length - 4, 5):
                out.setdefault(str(track["id"]), []).append([round((a + n + 2.5) / FPS, 2), round(float(total[n:n + 5].mean()), 2)])
        progress(min(1.0, i / len(jobs)))
    return out
