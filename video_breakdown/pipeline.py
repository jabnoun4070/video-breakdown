"""Run every step. Finished steps are kept, so a stopped run can go on.

The pictures are read in one pass, beside the steps that listen, because it mostly uses the processor
while they use the graphics card. The steps after that need both.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cache as once
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import brain, clean, emotion, export, faces, media, people, profile, scenes, sounds, speech, voices, watch
from .config import EMOTIONS, UNCERTAIN, Settings
from .models import CODES, nice, split
from .segments import build_sentences, number

Report = Callable[[str, float], None]

STEPS = {
    "prepare": "Preparing the video",
    "watch": "Watching the pictures",
    "sounds": "Listening for sounds and music",
    "clean": "Separating voices from music",
    "transcribe": "Writing the transcript",
    "speakers": "Finding the speakers",
    "people": "Recognising people and reading lips",
    "emotions": "Reading emotions",
    "profile": "Estimating age and gender",
    "describe": "Describing the scenes",
    "translate": "Translating the subtitles",
    "export": "Making the results",
}
FACE_KEYS = ("detector", "detect_fps", "crop_fps", "min_face", "face_score", "detect_width")


def planned_steps(settings: Settings) -> list[str]:
    skip = set()
    if not settings.speech:
        skip |= {"clean", "transcribe", "speakers", "profile", "translate"}
    if not settings.diarize:
        skip.add("speakers")
    if not settings.emotions or not (settings.speech or settings.faces):
        skip.add("emotions")
    if not settings.profile:
        skip.add("profile")
    if settings.clean_voice == "off" or not (settings.emotions or settings.profile or settings.transcribe_cleaned):
        skip.add("clean")
    # Cleaning only the music needs to know where the music is.
    if not settings.sounds and ("clean" in skip or settings.clean_voice == "all"):
        skip.add("sounds")
    if not (settings.faces or settings.objects or settings.read_text or settings.describe):
        skip.add("watch")
    if not (settings.faces and settings.people and settings.crop_fps):
        skip.add("people")
    if not settings.describe:
        skip.add("describe")
    if not settings.translate_to:
        skip.add("translate")
    return [s for s in STEPS if s not in skip]


def fingerprint(path: Path) -> str:
    """Identify a file by its size and its two ends, without reading 2 GB."""
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as file:
        digest.update(file.read(1 << 20))
        file.seek(max(0, size - (1 << 20)))
        digest.update(file.read())
    return digest.hexdigest()[:16]


class Cache:
    """Small files with the result of each step. The name says which settings made it."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name: str, *parts: Any) -> Path:
        return self.folder / f"{name}_{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]}"

    def get(self, name: str, make: Callable[[], Any], *parts: Any) -> Any:
        path = self.path(name, *parts).with_suffix(".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        value = make()
        part = path.with_suffix(".part")
        part.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        part.replace(path)
        return value


class Progress:
    """Passes on the progress of both threads, times the steps, and stops one thread when the other fails."""

    def __init__(self, report: Report):
        self.report, self.lock = report, threading.Lock()
        self.stopped = threading.Event()
        self.started: dict[str, float] = {}
        self.seconds: dict[str, float] = {}
        self.other: Any = None  # the future of the thread that watches the pictures

    def __call__(self, step: str, fraction: float) -> None:
        if self.stopped.is_set():
            raise InterruptedError
        if step != "watch" and self.other is not None and self.other.done():
            self.other.result()  # raises here if the pictures failed, instead of at the very end
        with self.lock:
            now = time.monotonic()
            self.seconds[step] = round(now - self.started.setdefault(step, now), 1)
            self.report(step, min(1.0, fraction))


def run(video: Path, folder: Path, settings: Settings, report: Report | None = None,
        title: str | None = None, cache: Path | None = None) -> Path:
    """Analyse `video` into `folder` and return the path of the results page.

    `report(step, fraction)` is called often, one call at a time. It may raise to stop the run.
    `cache` can be on a slow or remote disk such as Google Drive: it only gets a few files. Several videos
    can share it.
    """
    video, folder = Path(video), Path(folder)
    if not video.is_file():
        raise FileNotFoundError(f"No such video: {video}")
    folder.mkdir(parents=True, exist_ok=True)
    store = Cache((Path(cache) if cache else folder / "cache") / fingerprint(video))
    progress = Progress(report or (lambda step, fraction: None))
    pool = ThreadPoolExecutor(1)
    try:
        page = _run(video, folder, folder / "work", settings, progress, title or video.stem, store, pool)
    finally:
        progress.stopped.set()
        pool.shutdown(wait=True)
    shutil.rmtree(folder / "work", ignore_errors=True)
    return page


def _watchers(settings: Settings, store: Cache, duration: float, notes: list[str]) -> tuple[Any, Any, Settings]:
    """What looks at the pictures. Objects or text that cannot be loaded are left out, with a note."""
    looks_at_faces = None
    if settings.faces:
        # "4" is the version of the detection code: change it when old pieces are no longer valid.
        looks_at_faces = faces.FaceWatcher(store.path("faces", 4, *(getattr(settings, k) for k in FACE_KEYS)), settings)
    if not (settings.objects or settings.read_text or settings.describe):
        return looks_at_faces, None, settings
    while True:
        folder = store.path("pictures", 1, settings.detect_fps, settings.detect_width,
                            [settings.object_model, settings.objects_fps, settings.object_score] if settings.objects else None,
                            settings.text_every if settings.read_text else None)
        pictures = scenes.PictureWatcher(folder, settings)
        pieces = math.ceil(max(1, int(duration * settings.detect_fps)) / max(1, round(watch.CHUNK_SECONDS * settings.detect_fps)))
        if all(pictures.saved(i).exists() for i in range(pieces)):
            return looks_at_faces, pictures, settings
        try:
            if settings.objects:
                pictures.objects = scenes.Objects(settings)
        except Exception as error:
            notes.append(_left_out("Objects were", error))
            settings = replace(settings, objects=False)
            continue
        try:
            if settings.read_text:
                pictures.reader = scenes.Reader()
        except Exception as error:
            notes.append(_left_out("Text on screen was", error))
            settings = replace(settings, read_text=False)
            continue
        return looks_at_faces, pictures, settings


def _left_out(what: str, error: Exception) -> str:
    traceback.print_exc()
    reason = (str(error).strip().splitlines() or [type(error).__name__])[0]
    return f"{what} left out: {reason[:200]}"


def _run(video: Path, folder: Path, work: Path, settings: Settings, progress: Progress, title: str,
         store: Cache, pool: ThreadPoolExecutor) -> Path:
    progress("prepare", 0)
    work.mkdir(exist_ok=True)
    info = media.probe(video)
    notes: list[str] = []
    steps = planned_steps(settings)
    use_speech = settings.speech and info.has_audio
    use_sounds = "sounds" in steps and info.has_audio
    if (settings.speech or settings.sounds) and not info.has_audio:
        notes.append("This video has no sound, so there is no transcript.")
        if "watch" not in steps:
            raise media.MediaError("This video has no sound, and every part that looks at the picture is off")
    if use_speech or use_sounds:
        speech.check_ready(settings)
    own = CODES.get(settings.language)
    if own in split(settings.translate_to):
        notes.append(f"The video is already in {own}, so it was not translated into it.")
        settings = replace(settings, translate_to=", ".join(x for x in split(settings.translate_to) if x != own))
    writes = ""  # why the language model cannot run, if it cannot
    if settings.describe or settings.translate_to:
        writes = brain.missing(settings)
        if writes:
            notes.append(writes)
    playable, same = media.browser_copy(video, info, folder)
    if same:  # from now on read the local copy: the original may be on a slow disk
        video = folder / playable
    looks_at_faces, pictures, settings = _watchers(settings, store, info.duration, notes)
    progress("prepare", 1)

    if "watch" in steps:
        progress("watch", 0)
        active = [w for w in (looks_at_faces, pictures) if w]
        progress.other = pool.submit(
            lambda: watch.watch(video, info, active, settings.detect_fps, settings.detect_width, work,
                                lambda p: progress("watch", p)))

    @once
    def audio() -> np.ndarray:
        wav = work / "audio.wav"
        if not wav.exists():
            media.extract_audio(video, wav)
        return media.load_wav(wav)

    def several(kind: str, models: str, make: Callable[[str, Callable[[float], None]], Any], *key: Any,
                span: tuple[float, float]) -> dict[str, Any]:
        """Run each model of the list. One that does not work is left out with a note, not the whole run."""
        done: dict[str, Any] = {}
        names = split(models)
        size = (span[1] - span[0]) / len(names)
        for i, name in enumerate(names):
            at = span[0] + i * size
            try:
                done[name] = store.get(kind, lambda: make(name, lambda p: progress("emotions", at + p * size)), name, *key)  # noqa: B023
            except InterruptedError:
                raise
            except Exception as error:
                notes.append(_left_out(f"The emotion model {nice(name)} was", error))
                speech.free_memory()
        return done

    events: list[dict[str, Any]] = []
    music: list[dict[str, Any]] = []
    if use_sounds:
        progress("sounds", 0)
        saved = store.path("sounds").with_suffix(".npz")
        if not saved.exists():
            curves = sounds.listen(audio(), settings, lambda p: progress("sounds", p))
            part = saved.with_suffix(".part.npz")
            np.savez_compressed(part, **{k: v.astype(np.float16) for k, v in curves.items()})
            part.replace(saved)
        with np.load(saved) as data:
            curves = {k: data[k].astype(np.float32) for k in data.files}
        music = sounds.find_music(curves, settings.sound_strictness)
        if settings.sounds:
            events = sounds.find_events(curves, settings.sound_strictness)
        progress("sounds", 1)

    sentences: list[dict[str, Any]] = []
    profiles: dict[str, dict[str, Any]] = {}
    parts: list[list[float]] = []
    spoken: list[list[float]] = []  # when people speak, as soon as it is known

    @once
    def voice() -> np.ndarray:
        """The recording with the music taken out. Made only if a step really needs it."""
        needed = [p for p in parts if not spoken or settings.clean_voice == "all" or clean.touches(p, spoken)]
        if not needed:
            return audio()
        progress("clean", 0)
        wav = work / f"{store.path('voice', needed).name}.wav"
        if not wav.exists():
            media.save_wav(wav, clean.clean_voice(video, audio(), needed, settings, work, lambda p: progress("clean", p)))
        progress("clean", 1)
        return media.load_wav(wav)

    if use_speech:
        parts = clean.stretches(settings, music, info.duration) if "clean" in steps else []
        heard, source = (voice, parts) if settings.transcribe_cleaned else (audio, [])
        progress("transcribe", 0)
        key = [settings.language, settings.asr_model, source, *([settings.names] if settings.names else [])]
        segments = store.get("transcript", lambda: speech.transcribe(
            heard(), settings, lambda p: progress("transcribe", p * 0.6)), *key)
        segments = store.get("words", lambda: speech.time_words(
            segments, heard(), settings, lambda p: progress("transcribe", 0.6 + p * 0.4)), *key)
        progress("transcribe", 1)
        intervals: list[dict[str, Any]] = []
        if settings.diarize and segments:
            progress("speakers", 0)
            intervals = store.get(
                "speakers", lambda: speech.find_speakers(heard(), settings, lambda p: progress("speakers", p)),
                settings.num_speakers, settings.min_speakers, settings.max_speakers, source)
            progress("speakers", 1)
        sentences = build_sentences(
            segments, intervals, settings,
            (lambda rows: {int(i): s for i, s in store.get(
                "voices", lambda: voices.check(rows, audio()), 1, rows).items()}) if intervals else None)
        if not sentences:
            notes.append("No speech was found.")
        if not settings.transcribe_cleaned:
            spoken = [[s["start"], s["end"]] for s in sentences]
            voice.cache_clear()

    # From here on, the steps need the pictures as well as the sound.
    tracks: list[dict[str, Any]] = []
    seen = {"cuts": [], "pictures": [], "objects": [], "text": []}
    if "watch" in steps:
        progress.other.result()
        progress("watch", 1)
        if looks_at_faces:
            tracks = faces.track([frame for piece in looks_at_faces.pieces() for frame in piece])
            if not tracks:
                notes.append("No faces were found.")
        if pictures:
            seen = scenes.join(pictures.pieces())
            pictures.objects = pictures.reader = None  # leaves the graphics memory to the next steps
            speech.free_memory()
    text = scenes.text_on_screen(seen["text"], settings.text_every)
    spans = [[s["start"], s["end"]] for s in sentences]

    faces_of: list[dict[str, Any]] = []
    links: dict[str, int] = {}
    named: dict[int, dict[str, str]] = {}
    if "people" in steps and tracks:
        progress("people", 0)
        pieces = looks_at_faces.cache
        try:
            groups = store.get("people", lambda: people.recognise(
                tracks, pieces, settings, lambda p: progress("people", p * 0.3)), 1, pieces.name)
            for k in tracks:
                k["person"] = groups.get(str(k["id"]))
            if sentences:
                from . import lips

                talk = store.get("talk", lambda: lips.score_faces(
                    video, info, tracks, spans, audio(), settings, lambda p: progress("people", 0.3 + p * 0.7)), 1, pieces.name, spans)
                for k in tracks:
                    k["talk"] = talk.get(str(k["id"]), [])
                mouths = people.Mouths(tracks, talk)
                links = people.match(sentences, mouths)
                people.correct(sentences, mouths, links)
                number(sentences, settings)
            named = people.name_people(scenes.captions(text), tracks, sentences, links)
            faces_of = people.table(tracks, links, named)
        except InterruptedError:
            raise
        except Exception as error:
            notes.append(_left_out("People were", error))
        progress("people", 1)
    if settings.read_text and sentences:
        people.fix_spelling(sentences, list(dict.fromkeys(c["name"] for c in scenes.captions(text))))
    voice_names = {speaker: named[person]["name"] for speaker, person in links.items() if person in named}
    if not links:  # nobody's face is known, but people can still say their name
        voice_names = people.names_by_voice(sentences)
    for s in sentences:
        s["name"] = voice_names.get(s["speaker"], "")

    used: dict[str, list[str]] = {"text": [], "audio": [], "face": []}
    if "emotions" in steps:
        progress("emotions", 0)
        found: dict[str, dict[str, Any]] = {"text": {}, "audio": {}, "face": {}}
        texts = emotion.with_context(sentences)
        if sentences:
            found["text"] = several("text_emotions", settings.text_model,
                                    lambda name, p: emotion.read_texts(name, texts, settings, p), texts, span=(0, 0.25))
            found["audio"] = several("voice_emotions", settings.audio_model,
                                     lambda name, p: emotion.read_voices(name, spans, voice(), settings, p), parts, spans, span=(0.25, 0.7))
        if tracks and settings.crop_fps:
            pieces = looks_at_faces.cache
            pictured = several("face_emotions", settings.face_model,
                               lambda name, p: emotion.read_faces(name, pieces, settings, p), pieces.name, span=(0.7, 1))
            for k in tracks:
                k["moods"] = {name: [[p[0], int(np.argmax(rows[p[6]])), max(rows[p[6]])] for p in k["points"] if p[6] in rows]
                              for name, rows in pictured.items()}
            found["face"] = {name: emotion.face_of_sentences(sentences, tracks, rows) for name, rows in pictured.items()}
        used = {kind: list(own) for kind, own in found.items()}
        first = {kind: next(iter(own.values()), [None] * len(sentences)) for kind, own in found.items()}
        for i, sentence in enumerate(sentences):
            a, b, c = first["text"][i], first["audio"][i], first["face"][i]
            result = sentence["emotion"] = emotion.combine(a, b, settings, c)
            result["thin"] = emotion.too_little(sentence, texts[i], b) and c is None
            if result["best"] != "Neutral" and result["thin"]:
                result["final"] = UNCERTAIN
            result["models"] = {kind: [own[name][i] and [own[name][i][e] for e in EMOTIONS] for name in own]
                                for kind, own in found.items() if len(own) > 1}
        progress("emotions", 1)
    if settings.profile and sentences:
        progress("profile", 0)
        profiles = store.get("profile", lambda: profile.describe(
            sentences, voice(), settings, lambda p: progress("profile", p)), settings.profile_model, parts, spans,
            [[s["speaker"], s["overlap"]] for s in sentences])
        progress("profile", 1)
    voice.cache_clear()
    if "clean" in steps and use_speech:
        progress("clean", 1)  # also when there was no music to remove
    audio.cache_clear()
    sounds.place(sentences, events)

    # What happens in the picture
    parts_of: list[dict[str, Any]] = []
    if pictures:
        parts_of = scenes.find_scenes(scenes.find_shots(seen, info.duration), settings.scene_seconds)
        scenes.fill(parts_of, seen["objects"], text)
        watch.unpack(pictures.cache, folder / "scenes")
        scenes.keep_used(folder / "scenes", parts_of)
    story: dict[str, Any] = {"summary": "", "chapters": [], "moments": []}
    translations: dict[str, list[str]] = {}
    if not writes and (("describe" in steps and parts_of) or (settings.translate_to and sentences)):
        try:
            _write(settings, store, progress, parts_of if "describe" in steps else [], sentences, folder / "scenes", info.duration,
                   story, translations, profiles)
        except InterruptedError:
            raise
        except Exception as error:
            notes.append(_left_out("Some descriptions or translations were", error))
        speech.free_memory()
    for step in ("describe", "translate"):
        if step in steps:
            progress(step, 1)

    progress("export", 0)
    if looks_at_faces:
        watch.unpack(looks_at_faces.cache, folder / "faces")
    else:
        shutil.rmtree(folder / "faces", ignore_errors=True)
    export.write_all(folder, {
        "title": title,
        "video": {"file": playable, "duration": round(info.duration, 3), "width": info.width, "height": info.height},
        "settings": settings.to_dict(), "seconds": progress.seconds, "notes": notes, "sentences": sentences,
        "sounds": events, "music": music, "people": profiles, "tracks": tracks, "faces_of": faces_of, "names": voice_names,
        "models": used, "scenes": parts_of, **story, "translations": translations, "text": text,
        "objects": scenes.compact(seen["objects"]), "cuts": seen["cuts"], "object_table": scenes.object_table(seen["objects"], _step(settings))})
    progress("export", 1)
    return folder / "timeline.html"


def _step(settings: Settings) -> float:
    """Seconds between two looks for objects."""
    return max(1, round(settings.detect_fps / settings.objects_fps)) / settings.detect_fps


def _write(settings: Settings, store: Cache, progress: Progress, parts_of: list[dict[str, Any]], sentences: list[dict[str, Any]],
           pictures: Path, duration: float, story: dict[str, Any], translations: dict[str, list[str]], profiles: dict[str, dict[str, Any]]) -> None:
    """The steps of the language model. It is loaded once, and only if something is not already saved."""
    writer = once(lambda: brain.Brain(settings))
    model = settings.language_model
    lines = [[s["speaker"], s["name"], s["tagged"]] for s in sentences]
    if parts_of:
        progress("describe", 0)
        size = 40  # saved every 40 scenes, so that a stopped run loses little
        for i in range(0, len(parts_of), size):
            some = parts_of[i:i + size]
            told = store.get("described", lambda: brain.describe(
                writer(), some, sentences, pictures,  # noqa: B023
                lambda p: progress("describe", (i + p * len(some)) / len(parts_of) * 0.8)), 3, model, some, lines)  # noqa: B023  2: version of the questions asked
            for scene, words in zip(some, told, strict=True):
                scene.update(words)
        story.update(store.get("story", lambda: brain.tell(
            writer(), parts_of, sentences, duration, lambda p: progress("describe", 0.8 + p * 0.2)), 3, model, parts_of, lines))
        progress("describe", 1)
    languages = split(settings.translate_to) if sentences else []
    texts = [s["text"] for s in sentences]
    kinds = {"male": "a man", "female": "a woman"}
    who = [kinds.get((profiles.get(s["speaker"]) or {}).get("gender", ""), "") for s in sentences]
    for i, language in enumerate(languages):
        progress("translate", i / len(languages))
        translations[language] = store.get("translated", lambda: brain.translate(
            writer(), texts, language, lambda p: progress("translate", (i + p) / len(languages)), who), 2, model, language, texts, who)  # noqa: B023
