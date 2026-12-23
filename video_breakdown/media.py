"""Everything that goes through ffmpeg."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16000


class MediaError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    pixel_format: str
    audio_codec: str | None
    container: str

    @property
    def has_audio(self) -> bool:
        return self.audio_codec is not None


def _run(command: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, capture_output=True, check=True)
    except FileNotFoundError:
        raise MediaError(f"{command[0]} is not installed. Install ffmpeg first.") from None
    except subprocess.CalledProcessError as error:
        lines = error.stderr.decode(errors="replace").strip().splitlines()
        raise MediaError(lines[-1] if lines else f"{command[0]} failed") from None


def _ratio(text: str) -> float:
    top, _, bottom = text.partition("/")
    try:
        return float(top) / float(bottom or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: Path) -> VideoInfo:
    out = _run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    data = json.loads(out.stdout)
    streams = data.get("streams", [])
    video = next(
        (s for s in streams if s["codec_type"] == "video"
         and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("This file has no video track")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    duration = float(data["format"].get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise MediaError("Could not read the length of this video")
    width, height = int(video["width"]), int(video["height"])
    # Non-square pixels: use the size the viewer will actually see.
    sar = _ratio(video.get("sample_aspect_ratio", "1:1").replace(":", "/")) or 1.0
    width = round(width * sar)
    turn = next((abs(int(d["rotation"])) for d in video.get("side_data_list", []) if "rotation" in d), 0)
    if turn % 180 == 90:
        width, height = height, width
    return VideoInfo(
        duration=duration, width=width, height=height,
        fps=_ratio(video.get("avg_frame_rate", "0/1")),
        video_codec=video.get("codec_name", ""), pixel_format=video.get("pix_fmt", ""),
        audio_codec=audio.get("codec_name") if audio else None,
        container=data["format"].get("format_name", ""),
    )


def extract_audio(video: Path, wav: Path) -> None:
    """First audio track as 16 kHz mono. Gaps are filled so times match the video."""
    part = wav.with_suffix(".part.wav")
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:a:0",
          "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(part)])
    part.replace(wav)


BLOCK = 10_000_000  # samples; long recordings are converted piece by piece to save memory


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as file:
        audio = np.empty(file.getnframes(), np.float32)
        at = 0
        while raw := file.readframes(BLOCK):
            piece = np.frombuffer(raw, np.int16)
            audio[at:at + len(piece)] = piece
            at += len(piece)
    audio /= 32768
    return audio[:at]


def full_sound(video: Path, raw: Path, rate: int) -> np.ndarray:
    """The first audio track as (samples, 1 or 2), kept in the file `raw` and not in memory. Delete `raw` afterwards."""
    out = _run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", str(video)])
    # Mono stays mono: ffmpeg makes it 3 dB quieter when it turns it into stereo.
    channels = 1 if out.stdout.strip().rstrip(b",") == b"1" else 2
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0",
          "-ac", str(channels), "-ar", str(rate), "-f", "s16le", str(raw)])
    return np.memmap(raw, np.int16, mode="r").reshape(-1, channels)


def save_wav(path: Path, audio: np.ndarray) -> None:
    part = path.with_suffix(".part")
    with wave.open(str(part), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        for i in range(0, len(audio), BLOCK):
            file.writeframes((np.clip(audio[i:i + BLOCK], -1, 1) * 32767).astype(np.int16).tobytes())
    part.replace(path)


def link_or_copy(source: Path, target: Path) -> None:
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:  # another disk, or a disk without links
        shutil.copyfile(source, target)


def browser_copy(video: Path, info: VideoInfo, folder: Path) -> tuple[str, bool]:
    """Put a copy that browsers can play in `folder`. Return its name, and whether it is the same file.

    A video that browsers cannot play is repackaged, or converted to H.264 as a last resort.
    """
    good_video = info.video_codec == "h264" and info.pixel_format in ("yuv420p", "yuvj420p")
    good_audio = info.audio_codec in (None, "aac", "mp3")
    if good_video and good_audio and "mp4" in info.container:
        link_or_copy(video, folder / "video.mp4")
        return "video.mp4", True
    if ("webm" in info.container and info.video_codec in ("vp8", "vp9")
            and info.audio_codec in (None, "opus", "vorbis")):
        link_or_copy(video, folder / "video.webm")
        return "video.webm", True
    target, part = folder / "video.mp4", folder / "video.part.mp4"
    resize = ["-vf", "scale='trunc(min(1280,iw)*sar/2)*2':'trunc(ow/dar/2)*2',setsar=1", "-pix_fmt", "yuv420p"]
    encoders = [["-c:v", "copy"]] if good_video else [
        [*resize, "-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "26", "-b:v", "0"],  # NVIDIA GPU
        [*resize, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]]
    sound = ["-c:a", "copy"] if good_audio else ["-c:a", "aac", "-b:a", "128k"]
    for encode in encoders:
        try:
            _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:v:0", "-map", "0:a:0?",
                  *encode, *sound, "-movflags", "+faststart", str(part)])
            break
        except MediaError:
            if encode is encoders[-1]:
                raise
    part.replace(target)
    return target.name, False


def smaller_copy(video: Path, folder: Path, height: int) -> Path:
    """An H.264 copy at most `height` pixels high, for a web page."""
    target = folder / "video.mp4"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-map", "0:v:0", "-map", "0:a:0?",
          "-vf", f"scale=-2:'min({height},ih)'", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "26",
          "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(target)])
    if target.stat().st_size > 95e6:
        raise MediaError("The video is still over 95 MB. Use a smaller height.")
    return target


def read_frames(video: Path, info: VideoInfo, start: float, count: int, fps: float,
                width: int) -> Iterator[np.ndarray]:
    """Yield up to `count` BGR frames, one every 1/fps seconds from `start`."""
    out_w = min(width, info.width) // 2 * 2
    out_h = max(2, round(info.height * out_w / info.width / 2) * 2)
    command = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(video), "-map", "0:v:0",
               "-vf", f"fps={fps}:start_time=0,scale={out_w}:{out_h}", "-frames:v", str(count),
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = out_w * out_h * 3
    try:
        for _ in range(count):
            raw = process.stdout.read(size)
            if len(raw) < size:
                return
            yield np.frombuffer(raw, np.uint8).reshape(out_h, out_w, 3)
    finally:
        process.stdout.close()
        process.kill()
        process.wait()
