"""Second opinion on who says the short sentences.

Speaker detection is good on long turns and weak on short ones, such as "Thank you.". Here each speaker's own
long sentences make a small model of that voice, for this video only, and the short sentences are compared with
all the models. A sentence changes speaker only when another voice fits clearly better.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .media import SAMPLE_RATE

LONG = 3.0          # seconds; longer sentences are trusted, shorter ones are checked
ENOUGH = 8.0        # seconds of long sentences needed from every speaker
MOST = 90.0         # seconds used per speaker at most
CLEARLY = 0.7       # how much better another voice must fit (difference of mean log-likelihood per frame)
RELIABLE = 0.9      # share of the long sentences the models must recognise when they have not heard them
STEP = 0.01         # seconds per frame

Row = dict[str, Any]  # needs start, end, speaker, overlap


def features(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    """The timbre of a voice, every 10 ms, without the silences and without the loudness."""
    import torch
    from torchaudio.transforms import MFCC

    clip = audio[max(0, int(start * SAMPLE_RATE)):int(end * SAMPLE_RATE)]
    if len(clip) < 0.1 * SAMPLE_RATE:
        return np.zeros((0, 19), np.float32)
    hop = int(STEP * SAMPLE_RATE)
    timbre = MFCC(SAMPLE_RATE, n_mfcc=20, melkwargs=dict(n_fft=512, hop_length=hop, n_mels=40, f_min=60, f_max=7600))
    frames = timbre(torch.from_numpy(clip.copy())).T.numpy()
    power = np.convolve(clip ** 2, np.ones(400) / 400, "same")[::hop]
    size = min(len(frames), len(power))
    return frames[:size][power[:size] > np.percentile(power, 95) * 0.01][:, 1:]


def _learn(groups: dict[str, list[np.ndarray]]) -> Any:
    from sklearn.mixture import GaussianMixture

    data = {name: np.concatenate(parts) for name, parts in groups.items()}
    everything = np.concatenate(list(data.values()))
    middle, spread = everything.mean(0), everything.std(0) + 1e-6
    models = {name: GaussianMixture(16, covariance_type="diag", reg_covar=1e-2, random_state=0).fit((x - middle) / spread)
              for name, x in data.items()}
    return lambda x: {name: float(m.score_samples((x - middle) / spread).mean()) for name, m in models.items()}


def check(rows: list[Row], audio: np.ndarray) -> dict[int, str]:
    """Return {row number: better speaker}. Empty when the voices cannot be told apart reliably."""
    names = sorted({r["speaker"] for r in rows})
    if len(names) < 2:
        return {}
    chosen: dict[str, list[int]] = {n: [] for n in names}
    seconds = dict.fromkeys(names, 0.0)
    for i in sorted(range(len(rows)), key=lambda i: rows[i]["start"] - rows[i]["end"]):  # longest first
        row = rows[i]
        length = row["end"] - row["start"]
        if length >= LONG and row["overlap"] < 0.1 and seconds[row["speaker"]] < MOST:
            chosen[row["speaker"]].append(i)
            seconds[row["speaker"]] += length
    if any(seconds[n] < ENOUGH or len(chosen[n]) < 2 for n in names):
        return {}
    heard = {i: features(audio, rows[i]["start"], rows[i]["end"]) for own in chosen.values() for i in own}

    # Can models made from one half recognise the other half? If not, their opinion is worth nothing.
    right = total = 0
    for half in (0, 1):
        score = _learn({n: [heard[i] for i in own[half::2]] for n, own in chosen.items()})
        for name, own in chosen.items():
            for i in own[1 - half::2]:
                scores = score(heard[i])
                right += max(scores, key=scores.get) == name
                total += 1
    if right / total < RELIABLE:
        return {}

    score = _learn({n: [heard[i] for i in own] for n, own in chosen.items()})
    changes = {}
    for i, row in enumerate(rows):
        if row["end"] - row["start"] >= LONG:
            continue
        x = features(audio, row["start"], row["end"])
        if len(x) < 10:
            continue
        scores = score(x)
        best = max(scores, key=scores.get)
        if best != row["speaker"] and scores[best] - scores[row["speaker"]] > CLEARLY:
            changes[i] = best
    return changes
