"""Model files: the bundled ones, and the ones downloaded once and checked."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

MODELS = Path(__file__).parent / "models"
CACHE = Path.home() / ".cache" / "video-breakdown"


def download(name: str, url: str, sha256: str) -> Path:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        part, digest = path.with_suffix(".part"), hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as file:
            while piece := response.read(1 << 20):
                file.write(piece)
                digest.update(piece)
        if digest.hexdigest() != sha256:
            part.unlink()
            raise RuntimeError(f"{name} did not download correctly. Try again.")
        part.replace(path)
    return path
