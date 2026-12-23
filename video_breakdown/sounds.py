"""Sounds that are not words: who laughed, when a door closed, where there is music."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .config import Settings
from .files import MODELS, download
from .media import SAMPLE_RATE

FRAME = 0.04          # seconds
WINDOW, STEP = 10, 8  # seconds; each window gives its middle, where the model sees both sides
MAX_MERGE = 0.4       # the same sound after a shorter gap is one event

# Tag in the transcript: (score needed, AudioSet names it covers). The scores of the sounds in ESC-50 were
# set on part of its recordings and checked on the others (tools/check_sounds.py). The rest are careful guesses.
PEOPLE = {
    "LAUGH": (0.3, ["Laughter", "Giggle", "Belly laugh", "Chuckle, chortle", "Snicker"]),
    "COUGH": (0.3, ["Cough"]),
    "THROAT CLEARING": (0.2, ["Throat clearing"]),
    "SNEEZE": (0.1, ["Sneeze"]),
    "SIGH": (0.2, ["Sigh"]),
    "GASP": (0.2, ["Gasp"]),
    "SCREAM": (0.3, ["Screaming"]),
    "SHOUT": (0.4, ["Shout", "Yell"]),
    "CRY": (0.25, ["Crying, sobbing", "Whimper"]),
    "GROAN": (0.25, ["Groan"]),
    "SNIFF": (0.25, ["Sniff"]),
    "YAWN": (0.2, ["Yawn"]),
    "HICCUP": (0.2, ["Hiccup"]),
    "BURP": (0.25, ["Burping, eructation"]),
    "SNORE": (0.15, ["Snoring"]),
    "WHISTLE": (0.3, ["Whistling", "Wolf-whistling"]),
}
OTHERS = {
    "DOOR": (0.2, ["Door", "Sliding door"]),
    "DOOR SLAM": (0.25, ["Slam"]),
    "CREAK": (0.15, ["Creak", "Squeak"]),
    "KNOCK": (0.25, ["Knock"]),
    "DOORBELL": (0.25, ["Doorbell"]),
    "PHONE": (0.3, ["Telephone", "Telephone bell ringing", "Ringtone", "Cellphone buzz, vibrating alert"]),
    "GLASS": (0.3, ["Glass shatter", "Glass chink, clink", "Glass"]),
    "CRASH": (0.3, ["Smash, crash", "Breaking", "Crockery breaking and smashing"]),
    "FOOTSTEPS": (0.15, ["Walk, footsteps"]),
    "TYPING": (0.3, ["Typing", "Computer keyboard"]),
    "APPLAUSE": (0.25, ["Applause", "Clapping"]),
    "CHEERING": (0.3, ["Cheering"]),
    "BABY CRYING": (0.15, ["Baby cry, infant cry"]),
    "DOG": (0.3, ["Bark", "Dog"]),
    "SIREN": (0.15, ["Siren", "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)",
                     "Civil defense siren"]),
    "CAR HORN": (0.3, ["Vehicle horn, car horn, honking, toot"]),
    "ALARM": (0.3, ["Alarm", "Alarm clock", "Fire alarm", "Smoke detector, smoke alarm", "Car alarm"]),
    "GUNSHOT": (0.3, ["Gunshot, gunfire", "Machine gun"]),
    "EXPLOSION": (0.3, ["Explosion"]),
}
MUSIC = (0.4, ["Music"])
TAGS = {**PEOPLE, **OTHERS, "MUSIC": MUSIC}

# When two tags hear the same moment, the first explains the second if its score is at least
# this share of the other's. Sneezes score low and are often heard as coughs too.
COVERS = {
    "SNEEZE": (0.3, ["COUGH", "THROAT CLEARING", "GASP"]), "COUGH": (0.7, ["THROAT CLEARING"]),
    "LAUGH": (0.5, ["GASP"]), "SCREAM": (0.7, ["SHOUT"]), "DOOR SLAM": (0.7, ["DOOR"]), "KNOCK": (0.7, ["DOOR", "FOOTSTEPS", "DOOR SLAM"]),
    "DOORBELL": (0.7, ["PHONE"]), "GLASS": (0.7, ["CRASH"]), "BABY CRYING": (0.7, ["CRY"]),
}

URL = "https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/ATST-F_strong_1.pt"
SHA = "fbf2577958e3648d55ee8cea7e0e5260c4505fb0c13964e1ec81bc367cee5eda"


def class_names() -> list[str]:
    return (MODELS / "sound_classes.txt").read_text(encoding="utf-8").splitlines()


def group_scores(scores: np.ndarray) -> dict[str, np.ndarray]:
    """(frames, classes) to one curve per tag: the highest of the names it covers."""
    index = {name: i for i, name in enumerate(class_names())}
    return {tag: scores[:, [index[n] for n in names]].max(axis=1) for tag, (_, names) in TAGS.items()}


def listen(audio: np.ndarray, settings: Settings, progress: Callable[[float], None]) -> dict[str, np.ndarray]:
    """Score the whole recording, frame by frame."""
    import torch

    from .atst import SoundModel
    from .speech import free_memory, pick_device

    device = pick_device(settings.device)
    weights = torch.load(download("ATST-F_strong_1.pt", URL, SHA), map_location="cpu", weights_only=True)
    model = SoundModel().load(weights).to(device)
    del weights
    size, step, edge = WINDOW * SAMPLE_RATE, STEP * SAMPLE_RATE, (WINDOW - STEP) // 2
    frames = int(np.ceil(len(audio) / SAMPLE_RATE / FRAME))
    starts = list(range(0, max(1, len(audio)), step))

    def window(start: int) -> np.ndarray:
        """Ten seconds around a stretch, with silence before the beginning and after the end."""
        first = start - edge * SAMPLE_RATE
        out = np.zeros(size, np.float32)
        piece = audio[max(0, first):max(0, first + size)]
        out[max(0, -first):max(0, -first) + len(piece)] = piece
        return out

    skip, keep = round(edge / FRAME), round(STEP / FRAME)
    batch = 16 if device == "cuda" else 2
    parts: list[dict[str, np.ndarray]] = []
    for i in range(0, len(starts), batch):
        block = np.stack([window(s) for s in starts[i:i + batch]])
        with torch.inference_mode():
            scores = model(torch.from_numpy(block).to(device)).float().cpu().numpy()
        parts.append(group_scores(scores[:, skip:skip + keep].reshape(-1, scores.shape[2])))
        progress(min(1, (i + batch) / len(starts)))
    del model
    free_memory()
    return {tag: np.concatenate([p[tag] for p in parts])[:frames] for tag in parts[0]}


def find_spans(curve: np.ndarray, high: float, gap: float, shortest: float) -> list[tuple[float, float, float]]:
    """Stretches that reach `high`, extended while they stay above half of it: (start, end, best score)."""
    above = np.concatenate([[False], curve >= high / 2, [False]])
    edges = np.flatnonzero(above[1:] != above[:-1])
    spans: list[list[float]] = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        best = float(curve[a:b].max())
        if best < high:
            continue
        if spans and a * FRAME - spans[-1][1] <= gap:
            spans[-1][1], spans[-1][2] = b * FRAME, max(spans[-1][2], best)
        else:
            spans.append([a * FRAME, b * FRAME, best])
    return [(round(float(a), 2), round(float(b), 2), round(s, 3)) for a, b, s in spans if b - a >= shortest]


def find_events(curves: dict[str, np.ndarray], strictness: float = 1.0) -> list[dict[str, Any]]:
    events = []
    for tag, curve in curves.items():
        if tag != "MUSIC":
            for start, end, score in find_spans(curve, min(0.95, TAGS[tag][0] * strictness), MAX_MERGE, 0.08):
                events.append({"tag": tag, "start": start, "end": end, "score": score, "person": tag in PEOPLE})

    def explained(event: dict[str, Any]) -> bool:
        for other in events:
            share, covered = COVERS.get(other["tag"], (0, ()))
            if (event["tag"] in covered and other["start"] < event["end"] and other["end"] > event["start"]
                    and other["score"] >= event["score"] * share):
                return True
        return False

    return sorted((e for e in events if not explained(e)), key=lambda e: (e["start"], e["tag"]))


def find_music(curves: dict[str, np.ndarray], strictness: float = 1.0) -> list[dict[str, float]]:
    return [{"start": a, "end": b, "score": s}
            for a, b, s in find_spans(curves["MUSIC"], min(0.95, MUSIC[0] * strictness), 2.0, 1.5)]


def place(sentences: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
    """Attach each sound to the sentence it interrupts, and to the word it comes after.

    A sound gets a likely speaker only if it is a human sound within one person's sentence,
    or in a short pause between two sentences of the same person. It is a guess: somebody else
    may be laughing.
    """
    for sentence in sentences:
        sentence["sounds"] = []
    for event in events:
        middle = (event["start"] + event["end"]) / 2
        event.update(sentence=None, after_word=None, speaker="")
        inside = [s for s in sentences if s["start"] <= middle <= s["end"]]
        if inside:
            owner = min(inside, key=lambda s: s["end"] - s["start"])
            after = sum((w[1] + w[2]) / 2 < middle for w in owner["words"])
            event.update(sentence=owner["id"], after_word=after)
            if event["person"] and len({s["speaker"] for s in inside}) == 1:
                event["speaker"] = owner["speaker"]
            owner["sounds"].append({"tag": event["tag"], "after": after, "start": event["start"],
                                    "end": event["end"], "score": event["score"]})
        elif event["person"]:
            before = max((s for s in sentences if s["end"] < middle), key=lambda s: s["end"], default=None)
            later = min((s for s in sentences if s["start"] > middle), key=lambda s: s["start"], default=None)
            if (before and later and before["speaker"] == later["speaker"]
                    and event["start"] - before["end"] < 1 and later["start"] - event["end"] < 1):
                event["speaker"] = before["speaker"]
    for sentence in sentences:
        sentence["tagged"] = tagged_text(sentence)


def tagged_text(sentence: dict[str, Any]) -> str:
    """The sentence with its sounds: "I said [COUGH] stop." """
    parts = [w[0] for w in sentence["words"]]
    for sound in sorted(sentence.get("sounds", []), key=lambda s: (s["after"], s["start"]), reverse=True):
        parts.insert(sound["after"], f"[{sound['tag']}]")
    return " ".join(parts)
