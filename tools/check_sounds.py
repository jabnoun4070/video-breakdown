"""Measure the sound tags on ESC-50 recordings dropped between spoken sentences.

    pip install espeakng-loader cairocffi
    python tools/check_sounds.py esc50-folder

ESC-50 (https://github.com/karolpiczak/ESC-50, CC BY-NC) is downloaded into the folder. The first 16
recordings of each class were used to set the thresholds; this script uses the other 24.
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.request
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
from make_demo import Espeak  # noqa: E402

from video_breakdown import sounds  # noqa: E402
from video_breakdown.config import Settings  # noqa: E402

SOURCE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/"
WANTED = {"laughing": ["LAUGH"], "coughing": ["COUGH"], "sneezing": ["SNEEZE"], "snoring": ["SNORE"],
          "door_wood_knock": ["KNOCK"], "door_wood_creaks": ["CREAK", "DOOR"], "glass_breaking": ["GLASS", "CRASH"],
          "clapping": ["APPLAUSE"], "crying_baby": ["BABY CRYING"], "footsteps": ["FOOTSTEPS"], "dog": ["DOG"],
          "siren": ["SIREN"]}
USED = 16
VOICES = [("en-gb", 60), ("en-us", 40), ("en-gb-scotland", 75), ("en-us", 55)]
LINES = ["I looked at the results this morning.", "Nobody read the first page of the report.",
         "They said the train was late again.", "Can you send me the last number?"]


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as file:
        x = np.frombuffer(file.readframes(-1), np.int16).astype(np.float32) / 32768
        rate = file.getframerate()
    x = torchaudio.functional.resample(torch.from_numpy(x.copy()), rate, 16000).numpy()
    level = np.array([np.sqrt((x[i:i + 800] ** 2).mean()) for i in range(0, len(x) - 800, 800)])
    first = int(np.argmax(level > level.max() * .15)) * 800
    return x[first:first + 20000]


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SOURCE + "meta/esc50.csv") as answer:
        rows = list(csv.DictReader(io.StringIO(answer.read().decode())))
    seen, chosen = Counter(), []
    for row in rows:
        if row["category"] in WANTED:
            seen[row["category"]] += 1
            if seen[row["category"]] > USED:
                chosen.append((row["category"], folder / row["filename"]))

    def fetch(item: tuple[str, Path]) -> None:
        if not item[1].exists():
            with urllib.request.urlopen(SOURCE + "audio/" + item[1].name) as answer:
                item[1].write_bytes(answer.read())

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, chosen))
    speaker = Espeak()
    speech = [torchaudio.functional.resample(torch.from_numpy(speaker.say(t, v, p, 165).copy()), 22050, 16000).numpy()
              for t, (v, p) in zip(LINES, VOICES)]
    loud = np.sqrt((speech[0] ** 2).mean())
    parts, truth, at = [np.zeros(8000, np.float32)], [], 8000
    order = np.random.default_rng(1).permutation(len(chosen))
    for i in order:
        name, path = chosen[i]
        clip = load(path)
        clip = clip / (np.sqrt((clip ** 2).mean()) + 1e-9) * loud * .8
        for piece in (speech[i % 4], np.zeros(3200, np.float32), clip, np.zeros(3200, np.float32)):
            if piece is clip:
                truth.append((name, at / 16000, (at + len(clip)) / 16000))
            parts.append(piece.astype(np.float32))
            at += len(piece)
    audio = np.concatenate(parts)
    events = sounds.find_events(sounds.listen(audio, Settings(), lambda p: None))
    print(f"{len(truth)} sounds in {len(audio) / 960000:.0f} minutes")
    matched = set()
    for name, wanted in WANTED.items():
        own = [t for t in truth if t[0] == name]
        hits, extra, late = 0, Counter(), []
        for _, start, end in own:
            near = [k for k, e in enumerate(events) if e["start"] < end + .3 and e["end"] > start - .3]
            matched.update(near)
            right = [events[k] for k in near if events[k]["tag"] in wanted]
            hits += bool(right)
            late += [abs(min(e["start"] for e in right) - start)] if right else []
            extra.update(events[k]["tag"] for k in near if events[k]["tag"] not in wanted)
        middle = f"{np.median(late):.2f} s" if late else "-"
        print(f"{name:18}found {hits:2}/{len(own)}  start error {middle}  also tagged {dict(extra)}")
    alone = [e["tag"] for k, e in enumerate(events) if k not in matched]
    print("tags during speech only:", dict(Counter(alone)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
