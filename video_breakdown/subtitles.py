"""Subtitle files (SRT, WebVTT) and an ELAN file, for other players and for annotation tools."""

from __future__ import annotations

import textwrap
from typing import Any
from xml.sax.saxutils import escape, quoteattr

LINE, LINES = 42, 2      # characters per line, lines on screen
LONGEST = 6.0            # seconds

Cue = tuple[float, float, str, str]  # start, end, speaker, text


def _pieces(count: int, weights: list[int], seconds: float) -> list[tuple[int, int]]:
    """Cut a sentence into parts that fit on screen, at even lengths."""
    total = sum(weights)
    parts = max(1, -(-total // (LINE * LINES - 10)), round(seconds / LONGEST + 0.3) if seconds > LONGEST else 1)
    parts = min(parts, count)
    edges, done, n = [0], 0, 1
    for i, w in enumerate(weights):
        done += w
        if n < parts and done >= total * n / parts and i + 1 < count:
            edges.append(i + 1)
            n += 1
    return list(zip(edges, [*edges[1:], count], strict=True))


def cues(sentences: list[dict[str, Any]], translated: list[str] | None = None) -> list[Cue]:
    out: list[Cue] = []
    for i, s in enumerate(sentences):
        who = s.get("name") or s["speaker"]
        if translated is None:
            words = [(w[0], w[1], w[2]) for w in s["words"]]
        else:
            text = translated[i].split() or [s["text"]] if " " in translated[i] else list(translated[i]) or s["text"].split()
            step = (s["end"] - s["start"]) / len(text)
            words = [(w, s["start"] + k * step, s["start"] + (k + 1) * step) for k, w in enumerate(text)]
        glue = "" if translated is not None and " " not in translated[i] and translated[i] else " "
        for a, b in _pieces(len(words), [len(w[0]) + len(glue) for w in words], s["end"] - s["start"]):
            start, end = words[a][1], max(words[b - 1][2], words[a][1] + 0.3)
            out.append((start, end, who, glue.join(w[0] for w in words[a:b])))
    for k in range(len(out) - 1):  # leave a short text on screen a little longer when nobody else speaks
        start, end, who, text = out[k]
        out[k] = (start, max(min(end + 0.6, out[k + 1][0] - 0.05), end), who, text)
    return out


def _time(seconds: float, mark: str) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{mark}{ms % 1000:03d}"


def srt(rows: list[Cue]) -> str:
    return "\n".join(f"{n}\n{_time(a, ',')} --> {_time(b, ',')}\n" + "\n".join(textwrap.wrap(text, LINE) or [text]) + "\n"
                     for n, (a, b, _, text) in enumerate(rows, 1))


def vtt(rows: list[Cue]) -> str:
    return "WEBVTT\n\n" + "\n".join(
        f"{_time(a, '.')} --> {_time(b, '.')}\n<v {escape(who)}>" + "\n".join(escape(x) for x in textwrap.wrap(text, LINE) or [text]) + "\n"
        for a, b, who, text in rows)


def eaf(result: dict[str, Any]) -> str:
    """One tier of text and one of emotions for each speaker, then sounds, scenes and chapters. For ELAN 5 and later."""
    tiers: list[tuple[str, list[tuple[float, float, str]]]] = []
    for who in dict.fromkeys(s["speaker"] for s in result["sentences"]):
        own = [s for s in result["sentences"] if s["speaker"] == who]
        name = next((s["name"] for s in own if s.get("name")), "") or who
        tiers.append((name, [(s["start"], s["end"], s["text"]) for s in own]))
        if any(s.get("emotion") for s in own):
            tiers.append((f"{name} emotion", [(s["start"], s["end"], s["emotion"]["final"]) for s in own if s.get("emotion")]))
    tiers.append(("Sounds", [(x["start"], x["end"], x["tag"]) for x in result["sounds"]]))
    tiers.append(("Scenes", [(x["start"], x["end"], x.get("description") or ", ".join(x["objects"][:6])) for x in result["scenes"]]))
    for language, texts in result["translations"].items():
        tiers.append((language, [(s["start"], s["end"], t) for s, t in zip(result["sentences"], texts, strict=True)]))
    slots, body, number = [], [], 0
    for name, rows in tiers:
        if not rows:
            continue
        body.append(f'<TIER LINGUISTIC_TYPE_REF="default-lt" TIER_ID={quoteattr(name)}>')
        last = 0
        for start, end, text in sorted(rows):
            a, b = max(last, round(start * 1000)), round(end * 1000)  # annotations of one tier may not overlap
            if b <= a:
                continue
            last, number = b, number + 1
            slots += [f'<TIME_SLOT TIME_SLOT_ID="ts{number * 2 - 1}" TIME_VALUE="{a}"/>', f'<TIME_SLOT TIME_SLOT_ID="ts{number * 2}" TIME_VALUE="{b}"/>']
            body.append(f'<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a{number}" TIME_SLOT_REF1="ts{number * 2 - 1}" '
                        f'TIME_SLOT_REF2="ts{number * 2}"><ANNOTATION_VALUE>{escape(text)}</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>')
        body.append("</TIER>")
    kind = "video/webm" if result["video"]["file"].endswith("webm") else "video/mp4"
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<ANNOTATION_DOCUMENT AUTHOR="" DATE="2026-01-01T00:00:00+00:00" FORMAT="3.0" VERSION="3.0" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://www.mpi.nl/tools/elan/EAFv3.0.xsd">',
        '<HEADER MEDIA_FILE="" TIME_UNITS="milliseconds">',
        f'<MEDIA_DESCRIPTOR MEDIA_URL={quoteattr("./" + result["video"]["file"])} MIME_TYPE="{kind}" '
        f'RELATIVE_MEDIA_URL={quoteattr("./" + result["video"]["file"])}/>',
        "</HEADER>", "<TIME_ORDER>", *slots, "</TIME_ORDER>", *body,
        '<LINGUISTIC_TYPE GRAPHIC_REFERENCES="false" LINGUISTIC_TYPE_ID="default-lt" TIME_ALIGNABLE="true"/>', "</ANNOTATION_DOCUMENT>", ""])
