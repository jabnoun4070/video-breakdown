"""Take the voice out of the music, with the Hybrid Demucs model that ships with torchaudio."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import Settings
from .media import SAMPLE_RATE, full_sound

RATE = 44100
PIECE, OVERLAP = 10, 1  # seconds
PAD = 1.0               # seconds added around each stretch of music
FADE = 0.1              # seconds to go from the original sound to the cleaned one


def stretches(settings: Settings, music: list[dict[str, Any]], duration: float) -> list[list[float]]:
    """Which parts of the recording to clean."""
    if settings.clean_voice == "off":
        return []
    if settings.clean_voice == "all":
        return [[0.0, duration]]
    joined: list[list[float]] = []
    for m in music:
        start, end = max(0.0, m["start"] - PAD), min(duration, m["end"] + PAD)
        if joined and start <= joined[-1][1]:
            joined[-1][1] = max(joined[-1][1], end)
        else:
            joined.append([start, end])
    return joined


def touches(part: list[float], spoken: list[list[float]], least: float = 0.3) -> bool:
    """Is there speech in this stretch of music? The second added at each end does not count."""
    start, end = part[0] + (PAD if part[0] else 0), part[1] - PAD
    return any(min(end, b) - max(start, a) > least for a, b in spoken)


def separate(model: Any, mix: Any, device: str, progress: Callable[[float], None]) -> np.ndarray:
    """Voice of a (2, samples) recording, piece by piece with crossfades."""
    import torch

    level, spread = mix.mean(), mix.std() + 1e-8
    size, step = PIECE * RATE, (PIECE - OVERLAP) * RATE
    total = mix.shape[1]
    out, weight = np.zeros(total, np.float32), np.zeros(total, np.float32)
    voice = model.sources.index("vocals")
    for start in range(0, max(1, total - OVERLAP * RATE), step):
        piece = mix[:, start:start + size]
        length = piece.shape[1]
        if length < size:
            piece = torch.nn.functional.pad(piece, (0, size - length))
        with torch.inference_mode():
            found = model(((piece - level) / spread)[None].to(device))[0, voice].mean(0).float().cpu().numpy()[:length]
        ramp = np.ones(length, np.float32)
        edge = min(OVERLAP * RATE, length)
        if start:
            ramp[:edge] = np.linspace(0, 1, edge, dtype=np.float32)
        if start + length < total:
            ramp[-edge:] *= np.linspace(1, 0, edge, dtype=np.float32)
        out[start:start + length] += found * ramp
        weight[start:start + length] += ramp
        progress(min(1, (start + length) / total))
    return out / np.maximum(weight, 1e-6) * float(spread)


def load_separator() -> Any:
    from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB_PLUS

    return HDEMUCS_HIGH_MUSDB_PLUS.get_model()


def clean_voice(video: Path, audio: np.ndarray, parts: list[list[float]], settings: Settings, work: Path,
                progress: Callable[[float], None]) -> np.ndarray:
    """A copy of `audio` in which only `parts` were replaced by the voice alone."""
    import torch
    import torchaudio

    from .speech import free_memory, pick_device

    device = pick_device(settings.device)
    model = load_separator().to(device)
    raw = work / "stereo.raw"
    sound = full_sound(video, raw, RATE)
    result = audio.copy()
    total, done = sum(b - a for a, b in parts), 0.0
    for start, end in parts:
        # Ten minutes at a time, so that cleaning a long film does not fill the memory.
        while start < end - 0.05:
            stop = min(end, start + 600)
            piece = sound[round(start * RATE):round(stop * RATE)]
            if len(piece) < RATE // 10:
                break
            mix = torch.from_numpy(piece.T.astype(np.float32) / 32768)
            if len(mix) == 1:
                mix = mix.repeat(2, 1)
            voice = separate(model, mix, device, lambda p: progress((done + p * (stop - start)) / total))
            voice = torchaudio.functional.resample(torch.from_numpy(voice), RATE, SAMPLE_RATE).numpy()
            at = round(start * SAMPLE_RATE)
            voice = voice[:len(result) - at]
            n = len(voice)
            fade = min(round(FADE * SAMPLE_RATE), n // 2)
            mask = np.ones(n, np.float32)
            if fade:
                mask[:fade], mask[-fade:] = np.linspace(0, 1, fade), np.linspace(1, 0, fade)
            result[at:at + n] = result[at:at + n] * (1 - mask) + voice * mask
            done += stop - start
            start = stop
    del model, sound
    raw.unlink()
    free_memory()
    return result
