"""Estimated age and gender of each speaker, from the voice alone."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .config import Settings
from .media import SAMPLE_RATE

GENDERS = ("female", "male", "child")  # order of the model's outputs
MIN_CLIP, MAX_CLIP = 1.5, 10.0  # seconds
MIN_TOTAL = 5.0                 # seconds of speech needed to say anything
MAX_CLIPS = 12
AGE_ERROR = 10                  # years; the authors report a mean error of 7 to 11
CLEAR = 0.7                     # a gender score below this is "unclear"


def make_model(name: str) -> tuple[Any, Any]:
    """The published weights need this head: transformers has no ready-made class for it."""
    import torch
    from torch import nn
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class Head(nn.Module):
        def __init__(self, config: Any, outputs: int):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, outputs)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

    class AgeGender(Wav2Vec2PreTrainedModel):
        def __init__(self, config: Any):
            super().__init__(config)
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age, self.gender = Head(config, 1), Head(config, 3)
            self.post_init()

        def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pooled = self.wav2vec2(values)[0].mean(dim=1)
            return self.age(pooled), self.gender(pooled).softmax(dim=1)

    model, report = AgeGender.from_pretrained(name, output_loading_info=True)
    if any(k.startswith(("age.", "gender.")) for k in report["missing_keys"]):
        raise RuntimeError(f"{name} is not an age and gender model of the expected kind")
    return Wav2Vec2FeatureExtractor.from_pretrained(name), model.eval()


def choose_clips(sentences: list[dict[str, Any]]) -> list[tuple[float, float]]:
    """The longest sentences where nobody else speaks."""
    alone = [s for s in sentences if s["overlap"] < 0.1 and s["end"] - s["start"] >= MIN_CLIP]
    alone.sort(key=lambda s: s["end"] - s["start"], reverse=True)
    return [(s["start"], min(s["end"], s["start"] + MAX_CLIP)) for s in alone[:MAX_CLIPS]]


def summarise(rows: list[tuple[float, float, list[float]]]) -> dict[str, Any]:
    """Join (seconds, age, gender scores) of several clips."""
    seconds = np.array([r[0] for r in rows]) if rows else np.zeros(0)
    if seconds.sum() < MIN_TOTAL:
        return {"age": None, "age_range": None, "gender": "", "gender_score": None}
    order = np.argsort([r[1] for r in rows])
    half = int(np.searchsorted(np.cumsum(seconds[order]), seconds.sum() / 2))
    age = round(min(100.0, max(0.0, rows[order[half]][1])))
    chances = np.average([r[2] for r in rows], axis=0, weights=seconds)
    best = int(chances.argmax())
    return {"age": age, "age_range": [max(0, age - AGE_ERROR), age + AGE_ERROR],
            "gender": GENDERS[best] if chances[best] >= CLEAR else "unclear",
            "gender_score": round(float(chances[best]), 3)}


def describe(sentences: list[dict[str, Any]], audio: np.ndarray, settings: Settings,
             progress: Callable[[float], None]) -> dict[str, dict[str, Any]]:
    import torch

    from .speech import free_memory, pick_device

    groups: dict[str, list[dict[str, Any]]] = {}
    for s in sentences:
        groups.setdefault(s["speaker"], []).append(s)
    device = pick_device(settings.device)
    extractor, model = make_model(settings.profile_model)
    model.to(device)
    out = {}
    for i, (name, own) in enumerate(groups.items()):
        rows = []
        for start, end in choose_clips(own):
            clip = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)]
            values = extractor(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
            with torch.inference_mode():
                age, gender = model(values)
            rows.append((len(clip) / SAMPLE_RATE, float(age[0, 0]) * 100, gender[0].float().cpu().tolist()))
        out[name] = summarise(rows)
        progress((i + 1) / len(groups))
    del model
    free_memory()
    return out
