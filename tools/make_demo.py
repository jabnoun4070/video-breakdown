"""Make a small cartoon with synthetic voices, in results/cartoon/, to work on the player without any model.

The people, voices, transcript, emotions and face boxes are all written by hand here.
No model runs, so the page needs no GPU and shows nobody's real face. It uses the same
export code as real results.

    pip install cairocffi espeakng-loader
    python tools/make_demo.py
"""

from __future__ import annotations

import ctypes
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import cairocffi as cairo
import cv2
import espeakng_loader
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from video_breakdown import export, faces, sounds  # noqa: E402
from video_breakdown.config import EMOTIONS, Settings  # noqa: E402
from video_breakdown.emotion import combine  # noqa: E402
from video_breakdown.segments import build_sentences  # noqa: E402

W, H, FPS, RATE = 1280, 720, 24, 22050
PEOPLE = {
    "Mona": dict(voice="en-gb", pitch=68, speed=165, skin=(.93, .72, .56), hair=(.24, .13, .12), top=(.16, .45, .55), long=True),
    "Karim": dict(voice="en-us", pitch=38, speed=165, skin=(.76, .53, .38), hair=(.1, .1, .13), top=(.72, .42, .2), long=False),
    "Ines": dict(voice="en-gb-scotland", pitch=82, speed=172, skin=(.98, .82, .7), hair=(.68, .36, .16), top=(.42, .32, .6), long=True),
}
# speaker, words, emotion from the text, emotion from the voice, how sure, pause before (negative: overlap)
LINES = [
    ("Mona", "Good morning. The telescope opens tonight at nine.", "Neutral", "Neutral", .84, .6),
    ("Karim", "And the sky is clear for the first time in two weeks!", "Happiness", "Happiness", .9, .4),
    ("Ines", "I have some bad news, I'm afraid.", "Sadness", "Fear", .58, .7),
    ("Ines", "The main mirror is cracked.", "Sadness", "Sadness", .66, .4),
    ("Karim", "What? Since when?", "Surprise", "Surprise", .88, .25),
    ("Ines", "Since yesterday. I found it when I cleaned the dome.", "Sadness", "Neutral", .47, .4),
    ("Mona", "You knew yesterday, and you said nothing?", "Anger", "Anger", .81, .5),
    ("Ines", "I was scared you would | cancel the whole evening.", "Fear", "Fear", .79, .5),
    ("Karim", "Forty children are coming, Mona.", "Neutral", "Sadness", .43, .6),
    ("Mona", "I know. I'm not going to cancel.", "Neutral", "Anger", .52, .4),
    ("Karim", "Wait, we still have the old one in the basement!", "Surprise", "Happiness", .71, .8),
    ("Mona", "The one covered in spider webs? That is disgusting.", "Disgust", "Disgust", .74, .3),
    ("Ines", "I can clean it before lunch!", "Happiness", "Happiness", .86, -.35),
    ("Karim", "Then we are saved. Tonight they will see Saturn.", "Happiness", "Neutral", .77, .4),
    ("Mona", "Fine. Get the ladder, and no more secrets.", "Neutral", "Happiness", .5, .5),
]


# Sounds made below: line they come before (or after the last one), tag, seconds of silence around them.
EFFECTS = {2: ("KNOCK", .35), 14: ("LAUGH", .3), 15: ("DOOR SLAM", .4)}
AGES = {"Mona": (52, "female", .97), "Karim": (38, "male", .98), "Ines": (27, "female", .95)}


def burst(seconds: float, fall: float, low: int, seed: int) -> np.ndarray:
    """Noise that dies out, softened by averaging `low` samples."""
    noise = np.random.default_rng(seed).normal(0, 1, int(seconds * RATE))
    noise = np.convolve(noise, np.ones(low) / low ** .5, "same")
    return (noise * np.exp(-np.arange(len(noise)) / RATE / fall) * .16).astype(np.float32)


def effect(tag: str, speak: "Espeak") -> np.ndarray:
    if tag == "KNOCK":
        one = np.concatenate([burst(.12, .02, 30, 1), np.zeros(int(.1 * RATE), np.float32)])
        return np.concatenate([one, one, one]) * 1.6
    if tag == "COUGH":
        return np.concatenate([burst(.2, .06, 5, 2), np.zeros(int(.06 * RATE), np.float32), burst(.25, .08, 6, 3)]) * 1.4
    if tag == "DOOR SLAM":
        return burst(.6, .09, 60, 4) * 2
    return speak.say("ha ha ha ha!", "en-us", 45, 230)


def tune(seconds: float) -> np.ndarray:
    """A soft opening melody that fades out."""
    t = np.arange(int(seconds * RATE)) / RATE
    out = np.zeros_like(t)
    for i, chord in enumerate([(220, 277, 330), (196, 247, 294), (175, 220, 262), (196, 247, 294)] * 3):
        near = np.clip(t - i * 1.1, 0, None)
        for note in chord:
            out += np.where(t >= i * 1.1, np.sin(2 * np.pi * note * near) * np.exp(-near / .7), 0) * .035
    return (out * np.clip((seconds - t) / 2, 0, 1)).astype(np.float32)


class Espeak:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL(espeakng_loader.get_library_path())
        data = str(Path(espeakng_loader.get_data_path()).parent).encode()
        assert self.lib.espeak_Initialize(1, 0, data, 0) == RATE
        self.pieces: list[bytes] = []
        kind = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)

        def collect(samples, count, events):
            if samples and count:
                self.pieces.append(ctypes.string_at(samples, count * 2))
            return 0

        self.callback = kind(collect)
        self.lib.espeak_SetSynthCallback(self.callback)

    def say(self, text: str, voice: str, pitch: int, speed: int) -> np.ndarray:
        self.pieces = []
        self.lib.espeak_SetVoiceByName(voice.encode())
        self.lib.espeak_SetParameter(1, speed, 0)
        self.lib.espeak_SetParameter(3, pitch, 0)
        raw = text.encode()
        self.lib.espeak_Synth(raw, len(raw) + 1, 0, 1, 0, 1, None, None)
        self.lib.espeak_Synchronize()
        sound = np.frombuffer(b"".join(self.pieces), np.int16).astype(np.float32) / 32768
        loud = np.flatnonzero(np.abs(sound) > .01)
        return sound[loud[0]:loud[-1] + 1]


def scores(name: str, sure: float) -> dict[str, float]:
    second = {"Sadness": "Fear", "Fear": "Sadness", "Anger": "Disgust", "Disgust": "Anger",
              "Happiness": "Surprise", "Surprise": "Happiness", "Neutral": "Sadness"}[name]
    left = 1 - sure
    out = dict.fromkeys(EMOTIONS, round(left * .4 / 5, 4))
    out[name], out[second] = round(sure, 4), round(left * .6, 4)
    return out


def person(g, name: str, x: float, y: float, r: float, mood: str, mouth: float, t: float, look: float) -> None:
    """Draw one person; r is half the height of the face."""
    p = PEOPLE[name]
    phase = sum(map(ord, name))
    g.save()
    g.translate(x, y + math.sin(t * 1.3 + phase) * r * .02)
    g.scale(r, r)
    g.set_source_rgb(*p["top"])
    g.move_to(-1.75, 4)
    g.curve_to(-1.75, 1.7, -1.2, 1.45, -.35, 1.3)
    g.line_to(.35, 1.3)
    g.curve_to(1.2, 1.45, 1.75, 1.7, 1.75, 4)
    g.fill()
    g.set_source_rgb(*p["hair"])
    if p["long"]:
        g.move_to(-1, 1.35)
        g.curve_to(-1.3, -.5, -1, -1.3, 0, -1.3)
        g.curve_to(1, -1.3, 1.3, -.5, 1, 1.35)
        g.fill()
    g.set_source_rgb(*(c * .88 for c in p["skin"]))
    g.rectangle(-.3, .7, .6, .8)
    g.fill()
    g.set_source_rgb(*p["skin"])
    g.save(); g.scale(.8, 1); g.arc(0, 0, 1, 0, 7); g.restore(); g.fill()
    g.set_source_rgb(*p["hair"])
    g.move_to(-.84, .05)
    g.curve_to(-1, -1.4, 1, -1.4, .84, .05)
    g.curve_to(.7, -.55, .2, -.62, -.1, -.6)
    g.curve_to(-.5, -.58, -.74, -.35, -.84, .05)
    g.fill()
    wide = 1.25 if mood in ("Surprise", "Fear") else 1
    blink = .12 if (t + phase * .37) % 3.7 < .12 else 1
    for side in (-1, 1):
        g.set_source_rgb(1, 1, 1)
        g.save(); g.translate(side * .32, -.02); g.scale(.15, .11 * wide * blink); g.arc(0, 0, 1, 0, 7); g.restore(); g.fill()
        g.set_source_rgb(.12, .12, .18)
        g.save(); g.translate(side * .32 + look * .05, -.02); g.scale(.075, .085 * blink); g.arc(0, 0, 1, 0, 7); g.restore(); g.fill()
        inner, outer = {"Anger": (.09, -.05), "Disgust": (.06, -.02), "Sadness": (-.08, .05), "Fear": (-.12, 0),
                        "Surprise": (-.12, -.12), "Happiness": (-.05, -.03)}.get(mood, (0, 0))
        g.set_source_rgb(*(c * .8 for c in p["hair"]))
        g.set_line_width(.06); g.set_line_cap(cairo.LINE_CAP_ROUND)
        g.move_to(side * .17, -.25 + inner); g.line_to(side * .47, -.25 + outer); g.stroke()
    g.set_source_rgb(*(c * .8 for c in p["skin"]))
    g.set_line_width(.045)
    g.move_to(.02, .05); g.line_to(.07, .24); g.line_to(-.03, .26); g.stroke()
    curve = {"Happiness": .16, "Sadness": -.12, "Anger": -.09, "Disgust": -.12, "Fear": -.06}.get(mood, .02)
    g.set_source_rgb(.45, .13, .15)
    if mouth > .08:
        g.save(); g.translate(0, .52); g.scale(.2, .04 + .15 * mouth); g.arc(0, 0, 1, 0, 7); g.restore(); g.fill()
    else:
        g.set_line_width(.05)
        g.move_to(-.21, .52 - curve / 2); g.curve_to(-.1, .52 + curve / 2, .1, .52 + curve / 2, .21, .52 - curve / 2); g.stroke()
    g.restore()


def backdrop(g, shot: str) -> None:
    g.set_source_rgb(.15, .19, .32); g.paint()
    zoom = 1 if shot == "all" else 1.5
    shift = {"all": 0, "Mona": 60, "Karim": -260, "Ines": -560}[shot]
    g.save(); g.translate(shift, 0); g.scale(zoom, zoom)
    g.set_source_rgb(.09, .11, .22); g.rectangle(430, -10, 420, 330); g.fill()
    random = np.random.default_rng(4)
    for _ in range(45):
        g.set_source_rgba(1, 1, .92, random.uniform(.4, 1))
        g.arc(random.uniform(440, 840), random.uniform(0, 310), random.uniform(.7, 2.2), 0, 7); g.fill()
    g.set_source_rgb(.25, .3, .46); g.set_line_width(12); g.rectangle(430, -10, 420, 330); g.stroke()
    g.set_source_rgb(.55, .6, .72)
    g.save(); g.translate(1060, 250); g.rotate(-.6); g.rectangle(-110, -26, 220, 52); g.fill(); g.rectangle(100, -36, 30, 72); g.fill(); g.restore()
    g.set_source_rgb(.36, .4, .54); g.set_line_width(10); g.move_to(1060, 260); g.line_to(1010, 560); g.move_to(1060, 260); g.line_to(1120, 560); g.stroke()
    g.restore()


def main() -> None:
    out = ROOT / "results/cartoon"
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.*"), out / "faces"]:
        if old.name != "screenshot.png":
            shutil.rmtree(old) if old.is_dir() else old.unlink(missing_ok=True)
    (out / "faces").mkdir(parents=True)
    speak = Espeak()
    clock, clips, segments, intervals, events = 0.0, [], [], [], []

    def add(tag: str, start: float) -> float:
        sound = effect(tag, speak)
        clips.append((start, sound))
        end = start + len(sound) / RATE
        events.append({"tag": tag, "start": round(start, 2), "end": round(end, 2), "score": .9, "person": tag in sounds.PEOPLE})
        return end

    for number, (who, text, *_, pause) in enumerate(LINES):
        if number in EFFECTS:
            tag, space = EFFECTS[number]
            clock = add(tag, clock + space) + space - pause
        p = PEOPLE[who]
        start = clock + pause
        timed, at = [], start
        for k, part in enumerate(text.split(" | ")):  # a cough goes where the bar is
            if k:
                at = add("COUGH", at + .1) + .12
            sound = speak.say(part, p["voice"], p["pitch"], p["speed"])
            words = part.split()
            size = [len(w) + 1.5 + 3 * w.endswith((".", "?", "!", ",")) for w in words]
            edges = at + np.concatenate([[0], np.cumsum(size)]) / sum(size) * (len(sound) / RATE)
            timed += [{"word": w, "start": float(a), "end": float(b)} for w, a, b in zip(words, edges, edges[1:])]
            clips.append((at, sound))
            at += len(sound) / RATE
        segments.append({"start": start, "end": at, "text": text.replace("| ", ""), "words": timed})
        intervals.append({"start": start, "end": at, "speaker": who})
        clock = at
    clock = add(EFFECTS[len(LINES)][0], clock + EFFECTS[len(LINES)][1])
    opening = 5.5
    clips.append((0, tune(opening)))
    duration = math.ceil((clock + 1) * FPS) / FPS
    mix = np.zeros(int(duration * RATE) + RATE, np.float32)
    for start, sound in clips:
        i = int(start * RATE)
        mix[i:i + len(sound)] += sound * .7
    mix = mix[:int(duration * RATE)]
    wav = out / "voice.wav"
    with wave.open(str(wav), "wb") as file:
        file.setnchannels(1); file.setsampwidth(2); file.setframerate(RATE)
        file.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())

    # Shots: everybody, or one person. Deliberately, some show a listener.
    def edge(line: int) -> float:
        return intervals[line]["start"] - .2
    shots = [(0, "all"), (edge(2), "Ines"), (edge(4), "Karim"), (edge(5), "all"), (edge(6), "Mona"), (edge(7), "Ines"),
             (edge(8), "Mona"), (edge(10), "Karim"), (edge(11), "all"), (edge(13), "Karim"), (edge(14), "all")]
    places = {"Mona": (270, 395, 95), "Karim": (640, 375, 95), "Ines": (1010, 405, 95)}
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(wav), "-c:v", "libx264", "-crf", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "80k",
         "-movflags", "+faststart", str(out / "video.mp4")], stdin=subprocess.PIPE)
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
    g = cairo.Context(surface)
    sets = {}
    for shot in ("all", *PEOPLE):
        sets[shot] = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
        backdrop(cairo.Context(sets[shot]), shot)
    frames, last_shot, next_look = [], "all", 0
    for n in range(round(duration * FPS)):
        t = n / FPS
        shot = [s for a, s in shots if a <= t][-1]
        g.set_source_surface(sets[shot]); g.paint()
        boxes = []
        speaking = {i["speaker"]: k for k, i in enumerate(intervals) if i["start"] <= t <= i["end"]}
        for name in (PEOPLE if shot == "all" else [shot]):
            x, y, r = places[name] if shot == "all" else (640 + 30 * math.sin(t * .5), 340, 190)
            past = [k for k, i in enumerate(intervals) if i["speaker"] == name and i["start"] <= t]
            mood = LINES[past[-1]][2] if past and t < intervals[past[-1]]["end"] + 1.2 else "Neutral"
            mouth = 0.0
            if name in speaking:
                a = int(t * RATE)
                mouth = min(1, float(np.abs(mix[a:a + RATE // FPS]).mean()) * 9)
            person(g, name, x, y, r, mood, mouth, t, 0 if shot != "all" else (640 - x) / 370)
            boxes.append([(x - .84 * r) / W, (y - .95 * r) / H, 1.68 * r / W, 2 * r / H])
        surface.flush()
        encoder.stdin.write(bytes(surface.get_data()))
        if t + 1e-6 >= next_look / 5:
            row, saved = [], next_look % 5 == 0
            for k, box in enumerate(boxes):
                name = ""
                if saved:
                    name = f"{faces.stamp(next_look / 5)}_{k + 1}.jpg"
                    image = np.frombuffer(surface.get_data(), np.uint8).reshape(H, W, 4)[:, :, :3].copy()
                    crop = faces._crop(image, (box[0] * W, box[1] * H, box[2] * W, box[3] * H, 1))
                    cv2.imwrite(str(out / "faces" / name), cv2.resize(crop, (120, 143), interpolation=cv2.INTER_AREA))
                row.append([*(round(v, 4) for v in box), .95, name])
            frames.append({"t": next_look / 5, "cut": shot != last_shot, "boxes": row})
            last_shot = shot
            next_look += 1
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed")
    wav.unlink()

    settings = Settings()
    sentences = build_sentences(segments, intervals, settings)
    for s in sentences:
        who = list(PEOPLE)[int(s["speaker"].split()[1]) - 1]  # they first speak in this order
        k = next(i for i, v in enumerate(intervals) if v["speaker"] == who and v["start"] - .01 <= s["start"] < v["end"])
        _, _, text, voice, sure, _ = LINES[k]
        s["emotion"] = combine(scores(text, sure), scores(voice, max(.3, sure - .1)), settings)
    sounds.place(sentences, events)
    export.write_all(out, {
        "title": "Demo: the broken telescope", "sounds": events, "music": [{"start": 0.0, "end": opening, "score": .9}],
        "people": {f"Speaker {i + 1}": {"age": a, "age_range": [a - 10, a + 10], "gender": g, "gender_score": s}
                   for i, (a, g, s) in enumerate(AGES[n] for n in PEOPLE)},
        "video": {"file": "video.mp4", "duration": round(duration, 3), "width": W, "height": H},
        "settings": settings.to_dict(), "sentences": sentences, "tracks": faces.track(frames),
        "notes": ["This is a demo with a cartoon and synthetic voices. Its transcript, emotions, ages, sounds and face boxes were "
                  "written by hand to show the interface. They are not model results."]})
    (out / "timeline.html").rename(out / "index.html")
    (out / ".nojekyll").touch()
    print(f"{duration:.1f} s, {len(sentences)} sentences")


if __name__ == "__main__":
    main()
