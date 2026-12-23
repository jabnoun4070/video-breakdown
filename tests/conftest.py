import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage import data


def encode(path: Path, frames, fps: int, size, sound: bool = True, extra=()) -> Path:
    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
               "-r", str(fps), "-i", "-"]
    if sound:
        command += ["-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100", "-shortest"]
    process = subprocess.Popen([*command, *extra, str(path)], stdin=subprocess.PIPE)
    for frame in frames:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    assert process.wait() == 0
    return path


def photo() -> np.ndarray:
    """NASA portrait of Eileen Collins (public domain), shipped with scikit-image."""
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="session")
def moving_face(tmp_path_factory) -> Path:
    """6 s: the photo slides right at 80 px/s; at 4 s a cut to a bright shot with the photo elsewhere."""
    face = cv2.resize(photo(), (360, 360))

    def frames():
        for n in range(150):
            t = n / 25
            frame = np.full((480, 854, 3), 40 if t < 4 else 210, np.uint8)
            x = round(80 * t) if t < 4 else 450
            frame[60:420, x:x + 360] = face
            yield frame

    return encode(tmp_path_factory.mktemp("video") / "moving.mp4", frames(), 25, (854, 480),
                  extra=("-pix_fmt", "yuv420p", "-c:a", "aac"))
