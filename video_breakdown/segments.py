"""From timed words and speaker intervals to sentences, turns and conversations."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter
from typing import Any, Callable

from .config import Settings

ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "vs.", "etc.", "e.g.", "i.e.",
                 "a.m.", "p.m.", "no.", "jr.", "sr.", "ph.d.", "inc.", "ltd.", "gen.", "sen.", "gov.", "capt.",
                 "lt.", "col.", "sgt.", "rev.", "hon.", "mt.", "approx."}
END = re.compile(r"[.!?…]+[\"'”’)\]]*$")
INITIALS = re.compile(r"^([^\W\d_]\.)+$")          # F.  U.S.  M.D.
TRAILING = re.compile(r"(\.{2,}|…)[\"'”’)\]]*$")   # I said...


LONG_WORD = 1.0    # seconds; a longer word usually has a silence or music inside it
LONGEST_WORD = 1.5  # what is left of it at most
SAME_BREATH = 0.3  # seconds; a sentence that goes on this fast is still the same person


class Intervals:
    """Speaker intervals with fast lookup, also when they overlap."""

    def __init__(self, rows: list[dict[str, Any]]):
        self.rows = sorted(rows, key=lambda r: r["start"])
        self.starts = [r["start"] for r in self.rows]
        self.longest = max((r["end"] - r["start"] for r in self.rows), default=0.0)

    def near(self, start: float, end: float) -> list[dict[str, Any]]:
        low = bisect_left(self.starts, start - self.longest)
        high = bisect_left(self.starts, end)
        return [r for r in self.rows[low:high] if r["end"] > start]

    def speaker(self, start: float, end: float) -> str | None:
        shares: Counter = Counter()
        for r in self.near(start, end):
            shares[r["speaker"]] += min(end, r["end"]) - max(start, r["start"])
        return shares.most_common(1)[0][0] if shares else None

    def overlap(self, start: float, end: float) -> float:
        """Share of [start, end] during which at least two people speak."""
        events = []
        for r in self.near(start, end):
            events += [(max(start, r["start"]), 1, r["speaker"]), (min(end, r["end"]), -1, r["speaker"])]
        active: Counter = Counter()
        total, last = 0.0, start
        for time, step, who in sorted(events, key=lambda e: (e[0], e[1])):
            if sum(1 for n in active.values() if n > 0) > 1:
                total += time - last
            active[who] += step
            last = time
        return total / (end - start) if end > start else 0.0


def flatten_words(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One list of words, all with times. Untimed words ("2014.") share the gap around them."""
    words: list[dict[str, Any]] = []
    for segment in segments:
        items = [dict(w) for w in segment.get("words") or []]
        if not items:
            items = [{"word": w} for w in segment["text"].split()]
        i = 0
        while i < len(items):
            if "start" in items[i] and "end" in items[i]:
                i += 1
                continue
            j = i
            while j < len(items) and not ("start" in items[j] and "end" in items[j]):
                j += 1
            left = items[i - 1]["end"] if i else segment["start"]
            right = items[j]["start"] if j < len(items) else max(segment["end"], left)
            right = max(right, left)
            step = (right - left) / (j - i)
            for k in range(i, j):
                items[k]["start"] = left + (k - i) * step
                items[k]["end"] = left + (k - i + 1) * step
            i = j
        words += items
    words.sort(key=lambda w: w["start"])
    return words


def _trim(words: list[dict[str, Any]], intervals: Intervals) -> None:
    """Shorten the words that were stretched over a silence: keep the part where somebody speaks."""
    for i, word in enumerate(words):
        start, end = word["start"], word["end"]
        if end - start <= LONG_WORD:
            continue
        before = start - words[i - 1]["end"] if i else float("inf")
        after = words[i + 1]["start"] - end if i + 1 < len(words) else float("inf")
        spoken: list[list[float]] = []
        for r in intervals.near(start, end):
            a, b = max(start, r["start"]), min(end, r["end"])
            if spoken and a - spoken[-1][1] < 0.1:
                spoken[-1][1] = max(spoken[-1][1], b)
            else:
                spoken.append([a, b])
        spoken = [s for s in spoken if s[1] - s[0] >= 0.1]
        if spoken:
            if abs(before - after) < SAME_BREATH or before == after:
                start, end = max(spoken, key=lambda s: s[1] - s[0])
            else:  # the part beside the closest word
                start, end = spoken[0] if before < after else spoken[-1]
        if end - start > LONGEST_WORD:
            start, end = (start, start + LONGEST_WORD) if before <= after else (end - LONGEST_WORD, end)
        word["start"], word["end"] = start, end


def _whole(words: list[dict[str, Any]], intervals: Intervals, settings: Settings) -> None:
    """Give a sentence cut between two people to one of them: nobody ends another's sentence in the same breath.

    Every word votes for each person heard during half of it, so people who talk at once share the vote.
    """
    groups = _group(words, settings)
    i = 0
    while i < len(groups):
        j = i
        while (j + 1 < len(groups) and groups[j + 1][0]["speaker"] != groups[j][-1]["speaker"]
               and not _is_end(groups[j][-1]["word"], groups[j + 1][0]["word"])
               and groups[j + 1][0]["start"] - groups[j][-1]["end"] < SAME_BREATH):
            j += 1
        joined = [w for g in groups[i:j + 1] for w in g]
        if j > i and joined[-1]["end"] - joined[0]["start"] <= settings.max_sentence:
            votes: Counter = Counter()
            for word in joined:
                half = max(word["end"] - word["start"], 0.02) / 2
                heard: Counter = Counter()
                for r in intervals.near(word["start"], word["end"]):
                    heard[r["speaker"]] += min(word["end"], r["end"]) - max(word["start"], r["start"])
                for who in {word["speaker"], *(s for s, time in heard.items() if time >= half)}:
                    votes[who] += 1
            best = votes.most_common(1)[0][0]
            for word in joined:
                word["speaker"] = best
        i = j + 1


def _smooth(words: list[dict[str, Any]]) -> None:
    """Undo one-word speaker flips in the middle of someone's sentence."""
    for before, word, after in zip(words, words[1:], words[2:], strict=False):
        if (before["speaker"] == after["speaker"] != word["speaker"]
                and not END.search(before["word"]) and not END.search(word["word"])
                and word["start"] - before["end"] < 0.5 and after["start"] - word["end"] < 0.5):
            word["speaker"] = before["speaker"]


def _is_end(word: str, following: str) -> bool:
    """Does a sentence end after `word`? "Michael F. Iademarco" and "I said... stop." go on."""
    if not END.search(word) or word.lower() in ABBREVIATIONS:
        return False
    if INITIALS.match(word) and word != "I.":
        return False
    return not (TRAILING.search(word) and following[:1].islower())


def _split_long(words: list[dict[str, Any]], limit: float) -> list[list[dict[str, Any]]]:
    if len(words) < 2 or words[-1]["end"] - words[0]["start"] <= limit:
        return [words]
    # Cut at the longest pause, away from the ends when possible.
    edge = len(words) // 5
    choices = range(max(1, edge), max(2, len(words) - edge))
    cut = max(choices, key=lambda i: (words[i]["start"] - words[i - 1]["end"],
                                      words[i - 1]["word"].endswith((",", ";", ":")),
                                      -abs(i - len(words) / 2)))
    return _split_long(words[:cut], limit) + _split_long(words[cut:], limit)


def _group(words: list[dict[str, Any]], settings: Settings) -> list[list[dict[str, Any]]]:
    """Words of one sentence and one speaker."""
    groups: list[list[dict[str, Any]]] = [[]]
    for word in words:
        current = groups[-1]
        if current and (word["speaker"] != current[-1]["speaker"] or _is_end(current[-1]["word"], word["word"])
                        or word["start"] - current[-1]["end"] > settings.turn_gap):
            groups.append([])
        groups[-1].append(word)
    return [part for g in groups for part in _split_long(g, settings.max_sentence)]


def build_sentences(segments: list[dict[str, Any]], speakers: list[dict[str, Any]], settings: Settings,
                    check: Callable[[list[dict[str, Any]]], dict[int, str]] | None = None) -> list[dict[str, Any]]:
    """`check` may correct the speaker of some sentences: see voices.py."""
    words = flatten_words(segments)
    if not words:
        return []
    intervals = Intervals(speakers)
    _trim(words, intervals)
    for word in words:
        word["speaker"] = intervals.speaker(word["start"], max(word["end"], word["start"] + 0.01))
    known = None
    for word in words:  # words outside every interval keep the previous speaker
        known = word["speaker"] = word["speaker"] or known
    first = next((w["speaker"] for w in words if w["speaker"]), "SPEAKER_00")
    for word in words:
        word["speaker"] = word["speaker"] or first
    _smooth(words)
    _whole(words, intervals, settings)

    groups = _group(words, settings)
    if check:
        changes = check([{"start": g[0]["start"], "end": g[-1]["end"], "speaker": g[0]["speaker"],
                          "overlap": intervals.overlap(g[0]["start"], g[-1]["end"])} for g in groups])
        for i, better in changes.items():
            for word in groups[i]:
                word["speaker"] = better
        groups = _group(words, settings)  # a sentence cut between two speakers may be whole again

    names: dict[str, str] = {}
    sentences: list[dict[str, Any]] = []
    for i, group in enumerate(groups):
        speaker = names.setdefault(group[0]["speaker"], f"Speaker {len(names) + 1}")
        start, end = group[0]["start"], max(w["end"] for w in group)
        sentences.append({
            "id": i + 1, "turn": 1, "conversation": 1, "speaker": speaker,
            "start": round(start, 3), "end": round(end, 3),
            "text": " ".join(w["word"].strip() for w in group),
            "words": [[w["word"].strip(), round(w["start"], 2), round(w["end"], 2)] for w in group],
            "overlap": round(intervals.overlap(start, end), 3),
        })
    number(sentences, settings)
    return sentences


def number(sentences: list[dict[str, Any]], settings: Settings) -> None:
    """Number the turns and the conversations. Again after a speaker was corrected."""
    turn = conversation = 1
    for previous, s in zip([None, *sentences], sentences, strict=False):
        if previous:
            gap = s["start"] - previous["end"]
            conversation += gap > settings.conversation_gap
            turn += s["speaker"] != previous["speaker"] or gap > settings.turn_gap
        s["turn"], s["conversation"] = turn, conversation
