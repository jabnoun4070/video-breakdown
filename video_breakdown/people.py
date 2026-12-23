"""From face tracks to people, and from people to voices.

A track ends at each camera cut. Here the tracks of one person are joined by comparing the faces, and each
person gets the voice that is heard while their lips move. That link then corrects the speaker of some sentences.
"""

from __future__ import annotations

import re
import zipfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import Settings
from .files import download

FACENET = ("20180402-114759-vggface2.pt",
           "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
           "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b")
BEST = 5            # pictures compared per track
SAME = 0.68         # mean cosine distance under which two groups of tracks are one person
TALKS = 0.5         # score above which a mouth makes the sound
ENOUGH = 0.45       # share of the sentence during which the mouth must do so
SHORT = 1.0         # seconds
LINK = 0.6          # share of a voice's time that must belong to one face

Sentence = dict[str, Any]


def _embed(tracks: list[dict[str, Any]], pieces: Path, settings: Settings,
           progress: Callable[[float], None]) -> dict[int, np.ndarray]:
    """One vector per track: the mean of its clearest pictures."""
    try:
        from facenet_pytorch import InceptionResnetV1
    except ImportError:
        raise RuntimeError("Recognising people needs: pip install --no-deps facenet-pytorch") from None
    import torch

    from .speech import free_memory, pick_device

    device = pick_device(settings.device)
    net = InceptionResnetV1(classify=False)
    weights = torch.load(download(*FACENET), map_location="cpu", weights_only=True)
    net.load_state_dict({k: v for k, v in weights.items() if not k.startswith("logits")})
    net = net.to(device).eval()
    archives = [zipfile.ZipFile(p) for p in sorted(pieces.glob("*.zip"))]
    where = {name: a for a in archives for name in a.namelist()}
    out = {}
    for i, track in enumerate(tracks):
        chosen = sorted((p for p in track["points"] if p[6] in where), key=lambda p: -p[5] * p[3] * p[4])[:BEST]
        batch = []
        for p in chosen:
            image = cv2.imdecode(np.frombuffer(where[p[6]].read(p[6]), np.uint8), cv2.IMREAD_COLOR)
            image = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32)
            batch.append((image - 127.5) / 128)
        if batch:
            with torch.inference_mode():
                v = net(torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).to(device)).float().cpu().numpy()
            mean = v.mean(0)
            out[track["id"]] = mean / (np.linalg.norm(mean) or 1)
        progress((i + 1) / len(tracks))
    for a in archives:
        a.close()
    del net
    free_memory()
    return out


def group(tracks: list[dict[str, Any]], vectors: dict[int, np.ndarray]) -> dict[str, int]:
    """Return {track id: person number}. Two faces on screen together are never the same person."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    known = [k for k in tracks if k["id"] in vectors]
    if not known:
        return {}
    if len(known) == 1:
        return {str(known[0]["id"]): 1}
    x = np.stack([vectors[k["id"]] for k in known])
    far = np.clip(1 - x @ x.T, 0, 2)
    start, end = np.array([k["start"] for k in known]), np.array([k["end"] for k in known])
    together = np.minimum(end[:, None], end) - np.maximum(start[:, None], start) > 0.3
    far[together] = 10  # large enough to keep them apart when groups are averaged
    np.fill_diagonal(far, 0)
    numbers = fcluster(linkage(squareform(far, checks=False), "average"), SAME, "distance")
    seconds: Counter = Counter()
    for k, n in zip(known, numbers, strict=True):
        seconds[int(n)] += k["end"] - k["start"]
    order = {n: i for i, (n, _) in enumerate(seconds.most_common(), 1)}  # Person 1 is on screen the longest
    return {str(k["id"]): order[int(n)] for k, n in zip(known, numbers, strict=True)}


def recognise(tracks: list[dict[str, Any]], pieces: Path, settings: Settings,
              progress: Callable[[float], None]) -> dict[str, int]:
    return group(tracks, _embed(tracks, pieces, settings, progress)) if tracks else {}


class Mouths:
    """Who talks on screen, at any time."""

    def __init__(self, tracks: list[dict[str, Any]], talk: dict[str, list[list[float]]]):
        self.rows = sorted((t, score, k["person"]) for k in tracks if k.get("person")
                           for t, score in talk.get(str(k["id"]), []))
        self.times = np.array([r[0] for r in self.rows])

    def shares(self, start: float, end: float) -> dict[int, float]:
        """Share of this time during which each person's lips make the sound."""
        a, b = np.searchsorted(self.times, [start, end])
        own: Counter = Counter()
        for _, score, person in self.rows[a:b]:
            own[person] += score > TALKS
        return {p: n / 5 / max(end - start, 0.2) for p, n in own.items()}

    def talker(self, start: float, end: float) -> int | None:
        """The person whose lips clearly make the sound. Nobody for a very short sentence: the model looks at
        two seconds or more, so a short answer takes the score of the sentences around it."""
        if end - start < SHORT:
            return None
        ranked = Counter(self.shares(start, end)).most_common(2)
        if not ranked or ranked[0][1] < ENOUGH:
            return None
        return ranked[0][0] if len(ranked) < 2 or ranked[1][1] <= ranked[0][1] / 3 else None


def match(sentences: list[Sentence], mouths: Mouths) -> dict[str, int]:
    """Return {speaker: person} for the voices that clearly belong to a face."""
    seconds: dict[str, Counter] = defaultdict(Counter)
    for s in sentences:
        person = mouths.talker(s["start"], s["end"])
        if person:
            seconds[s["speaker"]][person] += s["end"] - s["start"]
    links = {}
    for speaker, own in seconds.items():
        person, time = own.most_common(1)[0]
        total_person = sum(other[person] for other in seconds.values())
        if time >= 1.5 and time >= LINK * sum(own.values()) and time >= LINK * total_person:
            links[speaker] = person
    return links


def correct(sentences: list[Sentence], mouths: Mouths, links: dict[str, int]) -> int:
    """Give a sentence to the voice of the person whose lips say it. Return how many changed."""
    voice = {person: speaker for speaker, person in links.items()}
    changed = 0
    for s in sentences:
        person = mouths.talker(s["start"], s["end"])
        s["person"] = person
        s["seen"] = person is not None  # the speaker is on screen
        if person is None:
            s["person"] = links.get(s["speaker"])
        elif person in voice and voice[person] != s["speaker"]:
            s["speaker_by_voice"], s["speaker"] = s["speaker"], voice[person]
            changed += 1
    return changed


INTRODUCES = re.compile(r"\b(?:I'm|I’m|I am|my name is|My name is|This is)\s+(?:Dr\.?\s+|Professor\s+)?"
                        r"((?:[A-Z][a-z'’\-]+\s+)(?:[A-Z]\.\s+)?[A-Z][a-z'’\-]+)\b")


def name_people(captions: list[dict[str, Any]], tracks: list[dict[str, Any]], sentences: list[Sentence],
                links: dict[str, int]) -> dict[int, dict[str, str]]:
    """Names from captions, when one face is on screen or clearly the largest, and from "I'm ..." in the speech."""
    from .scenes import NOT_NAMES

    votes: dict[int, Counter] = defaultdict(Counter)
    source: dict[tuple[int, str], dict[str, str]] = {}
    for c in captions:
        size: Counter = Counter()
        for k in tracks:
            points = [p for p in k["points"] if c["start"] - 0.5 <= p[0] <= c["end"] + 0.5]
            if k.get("person") and points:
                size[k["person"]] += sum(p[3] * p[4] for p in points)
        ranked = size.most_common(2)
        if ranked and (len(ranked) == 1 or ranked[0][1] > 3 * ranked[1][1]):
            person = ranked[0][0]
            votes[person][c["name"]] += 2
            source[person, c["name"]] = {"name": c["name"], "role": c["role"], "from": "a caption on screen"}
    for s in sentences:
        person = s.get("person") or links.get(s["speaker"])
        for found in INTRODUCES.finditer(s["text"]):
            name = found[1]
            if person and not any(w.lower() in NOT_NAMES for w in name.split()):
                votes[person][name] += 1
                source.setdefault((person, name), {"name": name, "role": "", "from": "what they say"})
    out, taken = {}, set()
    for person, own in sorted(votes.items(), key=lambda v: -max(v[1].values())):
        name = own.most_common(1)[0][0]
        if name not in taken:
            taken.add(name)
            out[person] = source[person, name]
    return out


def names_by_voice(sentences: list[Sentence]) -> dict[str, str]:
    """Names from "I'm ..." alone, for a video where the speakers are not on screen."""
    from .scenes import NOT_NAMES

    out: dict[str, str] = {}
    for s in sentences:
        found = INTRODUCES.search(s["text"])
        if found and not any(w.lower() in NOT_NAMES for w in found[1].split()) and found[1] not in out.values():
            out.setdefault(s["speaker"], found[1])
    return out


def fix_spelling(sentences: list[Sentence], names: list[str]) -> dict[str, str]:
    """Write a name as the screen shows it: "Michael Yadomarco" next to the caption "Michael F. Iademarco"."""
    fixes: dict[str, str] = {}

    def bare(word: str) -> str:
        return re.sub(r"^\W+|\W+$|['’]s\W*$", "", word)

    for name in names:
        parts = [w for w in name.split() if not w.endswith(".")]
        if len(parts) < 2:
            continue
        first, last = parts[0], parts[-1]
        for s in sentences:
            words = [bare(w[0]) for w in s["words"]]
            for i, word in enumerate(words):
                near = words[max(0, i - 2):i]
                if (word != last and len(word) >= 5 and word[:1].isupper() and first in near
                        and SequenceMatcher(None, word.lower(), last.lower()).ratio() >= 0.7):
                    fixes[word] = last
    for s in sentences:
        for w in s["words"]:
            word = bare(w[0])
            if word in fixes:
                w[0] = w[0].replace(word, fixes[word])
        s["text"] = " ".join(w[0] for w in s["words"])
    return fixes


def table(tracks: list[dict[str, Any]], links: dict[str, int], names: dict[int, dict[str, str]]) -> list[dict[str, Any]]:
    voice = {person: speaker for speaker, person in links.items()}
    out = []
    for person in sorted({k["person"] for k in tracks if k.get("person")}):
        own = [k for k in tracks if k.get("person") == person]
        cover = max((k for k in own if k["cover"]), key=lambda k: k["clear"], default=None)
        out.append({"id": person, "name": names.get(person, {}).get("name", ""), "role": names.get(person, {}).get("role", ""),
                    "name_from": names.get(person, {}).get("from", ""), "speaker": voice.get(person, ""),
                    "seconds": round(sum(k["end"] - k["start"] for k in own), 2), "tracks": [k["id"] for k in own],
                    "cover": cover["cover"] if cover else ""})
    return out
