"""Write the CSV files, the JSON file and the results page."""

from __future__ import annotations

import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import __version__, subtitles
from .config import EMOTIONS, UNCERTAIN
from .emotion import top
from .models import nice

WEB = Path(__file__).parent / "web"


def _write(path: Path, header: list[str], rows: Iterable[list[Any]]) -> None:
    # utf-8-sig lets Excel read accents; pandas reads it as usual.
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def _per_minute(words: int, seconds: float) -> float | str:
    return round(words * 60 / seconds, 1) if seconds > 0 else ""


def speakers_table(sentences: list[dict[str, Any]], people: dict[str, Any],
                   sounds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sentences:
        groups[s["speaker"]].append(s)
    total = sum(s["end"] - s["start"] for s in sentences) or 1
    table = []
    for name, own in groups.items():
        seconds = sum(s["end"] - s["start"] for s in own)
        shares: dict[str, float] = defaultdict(float)
        for s in own:
            if s.get("emotion"):
                shares[s["emotion"]["final"]] += s["end"] - s["start"]
        made: dict[str, int] = defaultdict(int)
        for sound in sounds:
            if sound["speaker"] == name:
                made[sound["tag"]] += 1
        table.append({
            **{k: people.get(name, {}).get(k) for k in ("age", "age_range", "gender", "gender_score")}, "sounds": dict(made),
            "speaker": name, "seconds": round(seconds, 2), "share": round(seconds / total, 4),
            "turns": len({s["turn"] for s in own}), "sentences": len(own),
            "words_per_minute": _per_minute(sum(len(s["words"]) for s in own), seconds),
            "emotions": {e: round(shares[e] / seconds, 4) if seconds else 0 for e in [*EMOTIONS, UNCERTAIN]},
        })
    return table


NEW = {"faces_of": [], "names": {}, "models": {"text": [], "audio": [], "face": []}, "scenes": [], "summary": "", "chapters": [],
       "moments": [], "cuts": [], "translations": {}, "text": [], "objects": {"labels": [], "frames": []}, "object_table": []}


def write_all(folder: Path, result: dict[str, Any]) -> None:
    for key, empty in NEW.items():  # results of older versions do not have these
        result.setdefault(key, empty)
    sentences, tracks = result["sentences"], result["tracks"]
    extra = [(kind, name) for kind, names in result["models"].items() if len(names) > 1 for name in names]
    rows = []
    for i, s in enumerate(sentences):
        e = s.get("emotion") or {}
        text, audio, face = top(e.get("text")), top(e.get("audio")), top(e.get("face"))
        visible = [k["id"] for k in tracks if k["start"] < s["end"] and k["end"] > s["start"]]
        s["faces"] = visible
        seconds = s["end"] - s["start"]
        others = []
        for kind, name in extra:
            scores = (e.get("models", {}).get(kind) or [None] * 9)[result["models"][kind].index(name)]
            others.append(EMOTIONS[max(range(7), key=lambda n: scores[n])] if scores else "")
        rows.append([
            s["conversation"], s["turn"], s["id"], s["speaker"], s.get("name", ""), s["start"], s["end"], round(seconds, 3), s["text"],
            s["tagged"], text[0], text[1] if text[0] else "", audio[0], audio[1] if audio[0] else "",
            face[0], face[1] if face[0] else "", e.get("best", ""), e.get("final", ""), e["confidence"] if e else "",
            " ".join(map(str, visible)), s.get("person") or "", "yes" if s.get("seen") else "", s["overlap"], len(s["words"]),
            _per_minute(len(s["words"]), seconds), *others, *(lines[i] for lines in result["translations"].values())])
    _write(folder / "sentences.csv", [
        "conversation_id", "turn_id", "sentence_id", "speaker", "speaker_name", "start", "end", "duration", "text", "text_with_sounds",
        "emotion_text", "score_text", "emotion_audio", "score_audio", "emotion_face", "score_face", "emotion_best", "emotion_final",
        "confidence", "face_tracks_visible", "person", "speaker_on_screen", "overlap", "words", "words_per_minute",
        *(f"emotion_{kind}: {name}" for kind, name in extra), *(f"text_{language.lower()}" for language in result["translations"])], rows)

    result["speakers"] = speakers_table(sentences, result["people"], result["sounds"])
    for p in result["speakers"]:
        p["name"] = result["names"].get(p["speaker"], "")
    _write(folder / "speakers.csv", [
        "speaker", "name", "speaking_seconds", "speaking_share", "turns", "sentences", "words_per_minute",
        "estimated_age", "age_from", "age_to", "estimated_gender", "gender_score", "sounds",
        *(f"share_{e.lower()}" for e in [*EMOTIONS, UNCERTAIN])],
        [[p["speaker"], p["name"], p["seconds"], p["share"], p["turns"], p["sentences"], p["words_per_minute"],
          "" if p["age"] is None else p["age"], *(p["age_range"] or ["", ""]), p["gender"] or "", p["gender_score"] or "",
          " ".join(f"{k}:{n}" for k, n in p["sounds"].items()), *p["emotions"].values()] for p in result["speakers"]])
    if result["faces_of"]:
        _write(folder / "people.csv", ["person", "name", "name_from", "role", "speaker", "seconds_on_screen", "face_tracks", "picture"],
               [[p["id"], p["name"], p["name_from"], p["role"], p["speaker"], p["seconds"], " ".join(map(str, p["tracks"])),
                 f"faces/{p['cover']}" if p["cover"] else ""] for p in result["faces_of"]])
    if result["scenes"]:
        _write(folder / "scenes.csv", ["scene", "start", "end", "shots", "title", "description", "place", "action", "mood", "objects",
                                       "text_on_screen", "pictures"],
               [[s["id"], s["start"], s["end"], s["shots"], *(s.get(k, "") for k in ("title", "description", "place", "action", "mood")),
                 ", ".join(s["objects"]), " | ".join(s["text"]), " ".join(f"scenes/{p}" for p in s["pictures"])] for s in result["scenes"]])
    if result["object_table"]:
        _write(folder / "objects.csv", ["object", "start", "end", "most_at_once"],
               [[o["name"], a, b, o["most"]] for o in result["object_table"] for a, b in o["ranges"]])
    if result["text"]:
        _write(folder / "text_on_screen.csv", ["start", "end", "text", "score"],
               [[r["start"], r["end"], r["text"], r["score"]] for r in result["text"]])
    if sentences:
        subs = folder / "subtitles"
        subs.mkdir(exist_ok=True)
        for old in subs.iterdir():
            old.unlink()
        for name, lines in {"original": None, **result["translations"]}.items():
            cues = subtitles.cues(sentences, lines)
            (subs / f"{name.lower()}.srt").write_text(subtitles.srt(cues), encoding="utf-8")
            (subs / f"{name.lower()}.vtt").write_text(subtitles.vtt(cues), encoding="utf-8")
        (folder / "elan.eaf").write_text(subtitles.eaf(result), encoding="utf-8")
    _write(folder / "sounds.csv", ["start", "end", "sound", "score", "sentence_id", "after_word", "likely_speaker"], sorted(
        [[e["start"], e["end"], e["tag"], e["score"], e["sentence"] or "",
          "" if e["after_word"] is None else e["after_word"], e["speaker"]] for e in result["sounds"]]
        + [[m["start"], m["end"], "MUSIC", m["score"], "", "", ""] for m in result["music"]],
        key=lambda row: (row[0], row[2])))

    width, height = result["video"]["width"], result["video"]["height"]
    _write(folder / "faces.csv", ["face_track", "time", "x", "y", "width", "height", "score", "crop"], (
        [k["id"], p[0], round(p[1] * width), round(p[2] * height), round(p[3] * width), round(p[4] * height),
         p[5], f"faces/{p[6]}" if p[6] else ""] for k in tracks for p in k["points"]))

    result["version"] = __version__
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    write_page(folder, result)


def pack(folder: Path, target: Path) -> Path:
    """Everything a person needs in one zip: the page, the video, the CSV files and the face images."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as archive:  # video and images are already compressed
        for path in sorted(folder.rglob("*")):
            inside = path.relative_to(folder)
            if path.is_file() and inside.parts[0] not in ("cache", "work"):
                archive.write(path, inside)
    part.replace(target)
    return target


def write_page(folder: Path, result: dict[str, Any]) -> None:
    """One HTML file that works from disk, next to the video and the face crops."""
    light = {**{k: v for k, v in result.items() if k != "settings"}, "tracks": [
        {**{key: k.get(key) for key in ("id", "start", "end", "cover", "person", "talk", "moods")},
         "points": [p[:5] for p in k["points"]]} for k in result["tracks"]]}
    light["weights"] = {k: result["settings"].get(k, d) for k, d in (
        ("text_weight", .85), ("voice_weight", .15), ("face_weight", 0), ("uncertain_below", .5), ("uncertain_margin", .1))}
    light["nice"] = {name: nice(name) for names in result["models"].values() for name in names}
    data = json.dumps(light, ensure_ascii=False, separators=(",", ":"))
    # Transcripts and file names are untrusted: keep them from closing the script tag.
    data = data.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    page = (WEB / "results.html").read_text(encoding="utf-8")
    for mark, name in (("/*THEME*/", "theme.css"), ("/*PLAYER_CSS*/", "player.css"), ("/*PLAYER_JS*/", "player.js")):
        page = page.replace(mark, (WEB / name).read_text(encoding="utf-8"))
    (folder / "timeline.html").write_text(page.replace("__DATA__", data), encoding="utf-8")
