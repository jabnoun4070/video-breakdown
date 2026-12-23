import numpy as np
import pytest

from video_breakdown import clean, voices

pytest.importorskip("sklearn")
pytest.importorskip("torchaudio")
RATE = 16000


def talk(kind, seconds, seed):
    """Noise shaped like a low or a high voice, in syllables."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    pitch, peaks = {"low": (110, (500, 1500)), "high": (220, (900, 2600))}[kind]
    sound = sum(np.sin(2 * np.pi * pitch * k * t + rng.uniform(0, 6)) * sum(
        np.exp(-((pitch * k - p * (1 + .1 * np.sin(2 * np.pi * 3 * t))) / 250) ** 2) for p in peaks) for k in range(1, 25))
    return (sound * (.6 + .4 * np.sin(2 * np.pi * 4 * t)) + rng.normal(0, .02, len(t))).astype(np.float32) * .1


def recording(plan):
    rows, parts, at = [], [], 0.0
    for i, (kind, given, seconds) in enumerate(plan):
        parts += [talk(kind, seconds, i), np.zeros(RATE // 5, np.float32)]
        rows.append({"start": at, "end": at + seconds, "speaker": given, "overlap": 0})
        at += seconds + .2
    return rows, np.concatenate(parts)


LONG = [("low", "A", 5), ("high", "B", 5), ("low", "A", 4), ("high", "B", 4), ("low", "A", 4), ("high", "B", 4)]


def test_short_sentences_go_to_the_right_voice():
    rows, audio = recording([*LONG, ("high", "A", 1), ("low", "A", 1), ("low", "B", .5)])
    assert voices.check(rows, audio) == {6: "B", 8: "A"}


def test_no_opinion_without_enough_speech_or_when_the_voices_are_alike():
    rows, audio = recording([("low", "A", 5), ("high", "B", 5), ("high", "A", 1)])
    assert voices.check(rows, audio) == {}
    rows, audio = recording([("low", g, s) for _, g, s in LONG] + [("high", "A", 1)])
    assert voices.check(rows, audio) == {}
    assert voices.check([{**r, "speaker": "A"} for r in rows], audio) == {}


def test_music_is_removed_only_under_speech():
    assert not clean.touches([0, 6.2], [[6.0, 11.0]])   # opening music, then speech
    assert clean.touches([0, 6.2], [[3.0, 11.0]])
    assert not clean.touches([50, 60], [[20, 50.5], [59.5, 70]])
