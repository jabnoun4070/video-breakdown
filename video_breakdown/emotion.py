"""Emotion from the words, the voice and the face, and all together."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import EMOTIONS, UNCERTAIN, Settings
from .media import SAMPLE_RATE
from .models import OWN_CODE

ALIASES = {
    "neutral": "Neutral", "neu": "Neutral", "calm": "Neutral",
    "happiness": "Happiness", "happy": "Happiness", "hap": "Happiness", "joy": "Happiness",
    "surprise": "Surprise", "surprised": "Surprise", "sur": "Surprise",
    "sadness": "Sadness", "sad": "Sadness",
    "fear": "Fear", "fearful": "Fear", "fea": "Fear",
    "disgust": "Disgust", "disgusted": "Disgust", "dis": "Disgust",
    "anger": "Anger", "angry": "Anger", "ang": "Anger",
}
MIN_SPEECH = 0.6    # seconds; shorter clips get no voice emotion
MAX_WINDOW = 10.0   # seconds; longer sentences are averaged over windows

Scores = dict[str, float]


def label_map(id2label: dict[Any, str], model: str) -> dict[int, str]:
    """Match a model's own label names to the seven emotions used here."""
    found = {int(i): ALIASES[str(name).lower()] for i, name in id2label.items() if str(name).lower() in ALIASES}
    if len(set(found.values())) < 2:
        raise ValueError(f"{model} does not name its emotions in a way this tool knows: "
                         f"{', '.join(map(str, id2label.values()))}")
    return found


def to_scores(probabilities: np.ndarray, labels: dict[int, str]) -> Scores:
    scores = dict.fromkeys(EMOTIONS, 0.0)
    for index, name in labels.items():
        scores[name] += float(probabilities[index])
    total = sum(scores.values()) or 1.0
    return {name: round(value / total, 4) for name, value in scores.items()}


class TextEmotion:
    def __init__(self, model: str, device: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(device).eval()
        self.labels = label_map(self.model.config.id2label, model)

    def __call__(self, texts: list[str]) -> list[Scores]:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            p = self.model(**batch).logits.softmax(-1).float().cpu().numpy()
        return [to_scores(row, self.labels) for row in p]


class AudioEmotion:
    def __init__(self, model: str, device: str):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.torch, self.device = torch, device
        own = {"trust_remote_code": True, "revision": OWN_CODE[model]} if model in OWN_CODE else {}
        self.model = AutoModelForAudioClassification.from_pretrained(model, **own).to(device).eval()
        self.extractor = None if own else AutoFeatureExtractor.from_pretrained(model)
        self.labels = label_map(self.model.config.id2label, model)

    def _logits(self, piece: np.ndarray) -> Any:
        if self.extractor:
            inputs = self.extractor(piece, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(self.device)
            return self.model(**inputs).logits
        config = self.model.config
        x = self.torch.from_numpy((piece - config.mean) / (config.std + 1e-6)).float()[None].to(self.device)
        out = self.model(x, self.torch.ones_like(x))
        return getattr(out, "logits", out)

    def __call__(self, clip: np.ndarray) -> Scores | None:
        if len(clip) < MIN_SPEECH * SAMPLE_RATE or np.abs(clip).max() < 1e-4:
            return None
        # One clip at a time: padding a batch would change the scores of the short ones.
        pieces = np.array_split(clip, int(np.ceil(len(clip) / (MAX_WINDOW * SAMPLE_RATE))))
        with self.torch.inference_mode():
            rows = [self._logits(p).softmax(-1)[0].float().cpu().numpy() for p in pieces]
        return to_scores(np.mean(rows, axis=0), self.labels)


class FaceEmotion:
    def __init__(self, model: str, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch, self.device = torch, device
        self.prepare = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForImageClassification.from_pretrained(model).to(device).eval()
        self.labels = label_map(self.model.config.id2label, model)

    def __call__(self, images: list[np.ndarray]) -> list[Scores]:
        """RGB pictures of faces."""
        inputs = self.prepare(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            p = self.model(**inputs).logits.softmax(-1).float().cpu().numpy()
        return [to_scores(row, self.labels) for row in p]


def top(scores: Scores | None) -> tuple[str, float]:
    if not scores:
        return "", 0.0
    name = max(scores, key=scores.get)
    return name, scores[name]


def combine(text: Scores | None, audio: Scores | None, settings: Settings, face: Scores | None = None) -> dict[str, Any]:
    """Weighted average of what is known, answered with "Uncertain" when no emotion clearly wins."""
    known = [(scores, weight) for scores, weight in (
        (text, settings.text_weight), (audio, settings.voice_weight), (face, settings.face_weight)) if scores]
    total = sum(weight for _, weight in known)
    scores = {e: round(sum(s[e] * w for s, w in known) / total, 4) for e in EMOTIONS} if total else None
    if not scores:
        return {"text": text, "audio": audio, "face": face, "scores": None, "best": "", "final": UNCERTAIN, "confidence": 0.0}
    best, confidence = top(scores)
    second = sorted(scores.values())[-2]
    sure = confidence >= settings.uncertain_below and confidence - second >= settings.uncertain_margin
    return {"text": text, "audio": audio, "face": face, "scores": scores, "best": best,
            "final": best if sure else UNCERTAIN, "confidence": round(confidence, 4)}


SHORT = 2  # words; too few to read an emotion from


def with_context(sentences: list[dict[str, Any]]) -> list[str]:
    """What the text model reads. "Terrific." alone looks like fear, so it is read with its neighbour in the turn."""
    texts = []
    for i, s in enumerate(sentences):
        text = s["text"]
        if len(s["words"]) <= SHORT:
            after = sentences[i + 1] if i + 1 < len(sentences) else None
            before = sentences[i - 1] if i else None
            if after and after["turn"] == s["turn"]:
                text = f"{text} {after['text']}"
            elif before and before["turn"] == s["turn"]:
                text = f"{before['text']} {text}"
        texts.append(text)
    return texts


def too_little(sentence: dict[str, Any], read: str, voice: Scores | None) -> bool:
    """One or two words, no neighbour and no voice score: not enough to claim an emotion."""
    return len(sentence["words"]) <= SHORT and read == sentence["text"] and voice is None


def read_texts(name: str, texts: list[str], settings: Settings, progress: Callable[[float], None]) -> list[Scores]:
    from .speech import free_memory, pick_device

    model = TextEmotion(name, pick_device(settings.device))
    scores: list[Scores] = []
    for i in range(0, len(texts), 32):
        scores += model(texts[i:i + 32])
        progress(min(1, (i + 32) / len(texts)))
    del model
    free_memory()
    return scores


def read_voices(name: str, spans: list[list[float]], audio: np.ndarray, settings: Settings,
                progress: Callable[[float], None]) -> list[Scores | None]:
    from .speech import free_memory, pick_device

    model = AudioEmotion(name, pick_device(settings.device))
    scores = []
    for i, (start, end) in enumerate(spans):
        scores.append(model(audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]))
        progress((i + 1) / len(spans))
    del model
    free_memory()
    return scores


def read_faces(name: str, pieces: Path, settings: Settings, progress: Callable[[float], None]) -> dict[str, list[float]]:
    """The scores of every saved face picture, in the order of EMOTIONS."""
    from .speech import free_memory, pick_device

    model = FaceEmotion(name, pick_device(settings.device))
    out: dict[str, list[float]] = {}
    paths = sorted(pieces.glob("*.zip"))
    for n, path in enumerate(paths):
        with zipfile.ZipFile(path) as archive:
            names = [x for x in archive.namelist() if x.endswith(".jpg")]
            for i in range(0, len(names), 32):
                images = [cv2.imdecode(np.frombuffer(archive.read(x), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
                          for x in names[i:i + 32]]
                for x, scores in zip(names[i:i + 32], model(images), strict=True):
                    out[x] = [round(scores[e], 3) for e in EMOTIONS]
                progress((n + min(1, (i + 32) / len(names))) / len(paths))
    del model
    free_memory()
    return out


def face_of_sentences(sentences: list[dict[str, Any]], tracks: list[dict[str, Any]],
                      pictures: dict[str, list[float]]) -> list[Scores | None]:
    """Mean scores of the speaker's own face during each sentence, when the speaker is known and visible."""
    own: dict[int, list[tuple[float, list[float]]]] = {}
    for k in tracks:
        if k.get("person"):
            own.setdefault(k["person"], []).extend((p[0], pictures[p[6]]) for p in k["points"] if p[6] in pictures)
    for rows in own.values():
        rows.sort(key=lambda r: r[0])
    times = {person: np.array([r[0] for r in rows]) for person, rows in own.items()}
    out: list[Scores | None] = []
    for s in sentences:
        person = s.get("person")
        rows = []
        if person in own:
            a, b = np.searchsorted(times[person], [s["start"] - 0.5, s["end"] + 0.5])
            rows = [r[1] for r in own[person][a:b]]
        out.append(dict(zip(EMOTIONS, np.mean(rows, 0).round(4).tolist(), strict=True)) if rows else None)
    return out
