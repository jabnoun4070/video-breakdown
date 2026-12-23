import csv
import inspect
import io
import json
import os
import subprocess
import sys
import time
import types
import zipfile

import numpy as np
import pandas as pd
import pytest
from test_emotion import tiny_models  # noqa: F401
from test_sounds import tiny_profile  # noqa: F401

from video_breakdown import clean, emotion, media, pipeline, sounds, speech, watch
from video_breakdown.config import Settings

CALLS = []
PLAIN = {"objects": False, "read_text": False, "describe": False, "people": False}  # parts that need large models


@pytest.fixture
def fake_whisperx(monkeypatch):
    """Stands in for WhisperX, whose models are large. Its calls are checked against the real one below."""
    CALLS.clear()
    root, diarize = types.ModuleType("whisperx"), types.ModuleType("whisperx.diarize")

    class Model:
        def transcribe(self, audio, **kw):
            CALLS.append(("transcribe", kw))
            kw["progress_callback"](100.0)
            return {"segments": [{"start": 0.5, "end": 5, "text": "Hello there. </script><b>Hi!"}], "language": "en"}

    def load_model(*a, **kw):
        CALLS.append(("load_model", a, kw))
        return Model()

    def load_align_model(*a):
        return None, None

    def align(segments, model, metadata, audio, device, progress_callback=None):
        progress_callback(100.0)
        return {"segments": [
            {"start": .5, "end": 2, "text": "Hello there.", "words": [
                {"word": "Hello", "start": .5, "end": 1.0, "score": 1}, {"word": "there.", "start": 1.1, "end": 2.0, "score": 1}]},
            {"start": 3, "end": 5, "text": "</script><b>Hi!", "words": [{"word": "</script><b>Hi!", "start": 3.0, "end": 5.0}]}]}

    class DiarizationPipeline:
        def __init__(self, model, token=None, device=None):
            assert token == "x"

        def __call__(self, audio, **kw):
            kw["progress_callback"](100.0)
            return pd.DataFrame([{"start": 0.0, "end": 2.5, "speaker": "SPEAKER_01"}, {"start": 2.8, "end": 5.0, "speaker": "SPEAKER_00"}])

    root.load_model, root.load_align_model, root.align = load_model, load_align_model, align
    diarize.DiarizationPipeline = DiarizationPipeline
    monkeypatch.setitem(sys.modules, "whisperx", root)
    monkeypatch.setitem(sys.modules, "whisperx.diarize", diarize)
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(speech, "check_access", lambda: None)


def test_calls_match_the_real_whisperx():
    pytest.importorskip("whisperx")
    from whisperx import alignment, asr, diarize

    inspect.signature(asr.load_model).bind("m", "cpu", language="en", compute_type="int8", asr_options={"hotwords": "x"})
    inspect.signature(asr.FasterWhisperPipeline.transcribe).bind(
        None, None, batch_size=1, language="en", progress_callback=print)
    inspect.signature(alignment.load_align_model).bind("en", "cpu")
    inspect.signature(alignment.align).bind([], None, {}, None, "cpu", progress_callback=print)
    inspect.signature(diarize.DiarizationPipeline.__init__).bind(None, "m", token="x", device="cpu")
    inspect.signature(diarize.DiarizationPipeline.__call__).bind(
        None, None, num_speakers=None, min_speakers=None, max_speakers=None, progress_callback=print)


def fake_listen(audio, settings, progress):
    curves = {tag: np.zeros(150, np.float32) for tag in sounds.TAGS}
    curves["COUGH"][26:27] = .9   # 1.04 s, between "Hello" and "there."
    curves["COUGH"][25:28] += .2
    curves["DOOR"][60:70] = .8    # 2.4 s, after the first sentence
    curves["MUSIC"][100:] = .9    # from 4 s
    progress(1)
    return curves


@pytest.fixture
def fake_sound_models(monkeypatch, tmp_path_factory):
    torch = pytest.importorskip("torch")

    class Halver(torch.nn.Module):
        sources = ["drums", "bass", "other", "vocals"]

        def forward(self, mix):
            return torch.stack([mix * 0, mix * 0, mix * .5, mix * .5], 1)

    monkeypatch.setattr(sounds, "listen", fake_listen)
    monkeypatch.setattr(clean, "load_separator", Halver)


def test_whole_run(moving_face, tmp_path, fake_whisperx, tiny_models, tiny_profile, fake_sound_models, monkeypatch):  # noqa: F811
    settings = Settings(profile_model=tiny_profile, text_model=tiny_models[0], audio_model=f"{tiny_models[1]}, {tmp_path}/no-such-model",
                        face_model=tiny_models[2], device="cpu", **PLAIN)
    steps = []
    page = pipeline.run(moving_face, tmp_path, settings, lambda s, p: steps.append((s, p)), title="A <b> title")
    assert {s for s, _ in steps} == set(pipeline.STEPS) - {"people", "describe", "translate"}
    assert steps[-1] == ("export", 1) and not (tmp_path / "work").exists()
    assert all(0 <= p <= 1.0001 for _, p in steps)
    with (tmp_path / "sentences.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert [(r["speaker"], r["text"], r["start"]) for r in rows] == [
        ("Speaker 1", "Hello there.", "0.5"), ("Speaker 2", "</script><b>Hi!", "3.0")]
    assert rows[0]["text_with_sounds"] == "Hello [COUGH] there."
    with (tmp_path / "sounds.csv").open(encoding="utf-8-sig") as file:
        heard = [(r["sound"], r["likely_speaker"]) for r in csv.DictReader(file)]
    assert heard == [("COUGH", "Speaker 1"), ("DOOR", ""), ("MUSIC", "")]
    assert rows[1]["face_tracks_visible"] == "1 2" and rows[0]["emotion_final"]
    html = page.read_text(encoding="utf-8")
    assert "</script><b>Hi!" not in html and "__DATA__" not in html and "/*THEME*/" not in html
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["video"]["file"] == "video.mp4" and (tmp_path / "video.mp4").exists()
    assert result["models"]["audio"] == [tiny_models[1]] and "no-such-model" in result["notes"][0]  # left out, not fatal
    assert result["tracks"][0]["moods"][tiny_models[2]]
    assert (tmp_path / "subtitles/original.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,500 --> ")

    # A second run reuses the transcript; a new detector setting replaces the crops only.
    CALLS.clear()
    settings.crop_fps = 0
    pipeline.run(moving_face, tmp_path, settings)
    assert not CALLS and not list((tmp_path / "faces").rglob("*.jpg"))
    settings.crop_fps = 1.0
    pipeline.run(moving_face, tmp_path, settings)
    assert len(list((tmp_path / "faces").rglob("*.jpg"))) == 6

    # Changing how sure an emotion must be is a new decision, not a new run of the models.
    monkeypatch.setattr(emotion, "read_texts", None)
    monkeypatch.setattr(emotion, "read_voices", None)
    monkeypatch.setattr(media, "extract_audio", None)
    settings.uncertain_below = 0.99
    pipeline.run(moving_face, tmp_path, settings)
    with (tmp_path / "sentences.csv").open(encoding="utf-8-sig") as file:
        assert {r["emotion_final"] for r in csv.DictReader(file)} == {"Uncertain"}


def test_missing_token_is_reported_first(moving_face, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        pipeline.run(moving_face, tmp_path, Settings())


def test_audio_keeps_its_place(moving_face, tmp_path):
    media.extract_audio(moving_face, tmp_path / "a.wav")
    audio = media.load_wav(tmp_path / "a.wav")
    assert audio.dtype == np.float32 and abs(len(audio) / 16000 - 6) < .1


@pytest.mark.parametrize("name,codec", [("a.avi", "mpeg4"), ("a.mkv", "libx264"), ("a.webm", "libvpx-vp9")])
def test_every_format_becomes_playable(moving_face, tmp_path, name, codec):
    source = tmp_path / name
    media._run(["ffmpeg", "-y", "-v", "error", "-t", "1", "-i", str(moving_face), "-c:v", codec, str(source)])
    playable = media.probe(tmp_path / media.browser_copy(source, media.probe(source), tmp_path)[0])
    assert playable.video_codec in ("h264", "vp9") and abs(playable.duration - 1) < .15


def test_a_failure_in_one_thread_stops_the_other(moving_face, tmp_path, monkeypatch):
    settings = Settings(speech=False, **PLAIN)
    monkeypatch.setattr(speech, "check_ready", lambda s: None)

    def broken(*a):
        raise RuntimeError("the sounds failed")

    monkeypatch.setattr(sounds, "listen", broken)
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="the sounds failed"):
        pipeline.run(moving_face, tmp_path, settings)

    def slow(audio, s, progress):
        while True:
            time.sleep(.02)
            progress(.5)

    monkeypatch.setattr(sounds, "listen", slow)
    monkeypatch.setattr(watch, "watch", broken)
    with pytest.raises(RuntimeError, match="the sounds failed"):
        pipeline.run(moving_face, tmp_path, settings)
    assert time.monotonic() - began < 20


def test_the_language_of_the_video_is_not_translated(moving_face, tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "check_ready", lambda s: None)
    settings = Settings(speech=False, sounds=False, emotions=False, translate_to="English", **PLAIN)
    pipeline.run(moving_face, tmp_path, settings)
    assert json.loads((tmp_path / "result.json").read_text())["notes"][0].startswith("The video is already in English")


def test_the_language_model_steps(moving_face, tmp_path, fake_whisperx, fake_sound_models, monkeypatch):
    from video_breakdown import brain

    loaded = []

    class Writer:
        def __init__(self, settings):
            loaded.append(1)

        def __call__(self, messages, longest=200):
            return ["1. Bonjour.\n2. Salut !" if "Translate" in text else '{"title": "A scene", "description": "Someone."}' for text, _ in messages]

    monkeypatch.setattr(brain, "Brain", Writer)
    monkeypatch.setattr(brain, "missing", lambda s: "")
    settings = Settings(emotions=False, profile=False, translate_to="French, English", device="cpu", **{**PLAIN, "describe": True})
    for _ in range(2):
        pipeline.run(moving_face, tmp_path, settings)
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert loaded == [1]  # the second run used what was saved
    assert result["scenes"][0]["title"] == "A scene" and result["translations"] == {"French": ["Bonjour.", "Salut !"]}
    assert (tmp_path / "subtitles/french.srt").exists() and result["notes"][0].startswith("The video is already in English")


def test_shared_cache_serves_the_same_video_again(moving_face, tmp_path):
    settings = Settings(speech=False, sounds=False, emotions=False, **PLAIN)
    pipeline.run(moving_face, tmp_path / "one", settings, cache=tmp_path / "cache")
    copy = tmp_path / "other name.mp4"
    copy.write_bytes(moving_face.read_bytes())
    steps = []
    pipeline.run(copy, tmp_path / "two", settings, lambda *a: steps.append(a), cache=tmp_path / "cache")
    assert [p for s, p in steps if s == "watch"] == [0, 1, 1]  # one jump: nothing was detected again
    assert (tmp_path / "one/faces.csv").read_text() == (tmp_path / "two/faces.csv").read_text()
    assert len(list((tmp_path / "two/faces").rglob("*.jpg"))) == 6


def test_a_killed_analysis_is_reported_and_can_go_on(moving_face, tmp_path):
    from video_breakdown.worker import Worker

    settings = Settings(speech=False, sounds=False, emotions=False, **PLAIN).to_dict()
    for wanted in ("failed", "stopped"):
        worker = Worker(moving_face, tmp_path / "r", settings, "t", tmp_path / "cache")
        if wanted == "stopped":
            time.sleep(.5)
            worker.stop()
        else:
            worker.process.kill()  # what the system does when memory runs out
        state, message = worker.follow(lambda s, f: None)
        assert state == wanted and ("memory" in message) == (wanted == "failed")
    assert Worker(moving_face, tmp_path / "r", settings, "t", tmp_path / "cache").follow(lambda s, f: None) == ("done", "")


def test_settings():
    assert Settings.from_dict({"num_speakers": "3", "detect_fps": 2}).num_speakers == 3
    for bad in ({"nope": 1}, {"detect_fps": 0}, {"detector": "magic"}, {"detector": ""}, {"crop_fps": 9},
                {"speech": False, "sounds": False, "faces": False, "objects": False, "read_text": False, "describe": False},
                {"translate_to": "Klingon"}, {"audio_model": " , "}, {"clean_voice": "maybe"}, {"faces": "yes"}, {"text_weight": float("nan")}):
        with pytest.raises(ValueError):
            Settings.from_dict(bad)


def test_server(moving_face, tmp_path):
    from fastapi.testclient import TestClient

    from video_breakdown.server import create_app

    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "here.mp4").write_bytes(moving_face.read_bytes())
    client = TestClient(create_app(tmp_path / "data", videos, copies=tmp_path / "copies"))
    assert "Video breakdown" in client.get("/").text
    assert client.get("/api/info").json()["videos"] == ["here.mp4"]
    blob = moving_face.read_bytes()
    assert client.post("/api/uploads", json={"name": "x.exe", "size": 1}).status_code == 400
    upload = client.post("/api/uploads", json={"name": "my film.mp4", "size": len(blob)}).json()["id"]
    half = len(blob) // 2
    url = f"/api/uploads/{upload}"
    assert client.put(f"{url}?offset=5", content=b"x").status_code == 409
    assert client.put(f"{url}?offset=0", content=blob[:half]).json() == {"received": half}
    body = {"upload": upload, "name": "my film.mp4", "size": len(blob), "settings": {"speech": False, "sounds": False, "emotions": False, **PLAIN}}
    assert client.post("/api/jobs", json=body).status_code == 409
    client.put(f"{url}?offset={half}", content=blob[half:half + 100])  # sent twice, as after a lost connection
    client.put(f"{url}?offset={half}", content=blob[half:])
    assert client.post("/api/jobs", json=body).status_code == 200
    for bad in ("../here.mp4", "/etc/passwd", "none.mp4", ""):
        assert client.post("/api/jobs", json={"video": bad}).status_code == 404
    for _ in range(200):
        job = client.get("/api/jobs").json()[0]
        if job["state"] not in ("waiting", "running"):
            break
        time.sleep(.1)
    assert job["state"] == "done", job
    base = f"/files/{upload}/result"
    assert "my film" in client.get(f"{base}/timeline.html").text
    for _ in range(100):  # the copy is made right after the end
        if client.get("/api/jobs").json()[0]["message"].startswith("Also saved"):
            break
        time.sleep(.05)
    assert "timeline.html" in zipfile.ZipFile(tmp_path / "copies/my film breakdown.zip").namelist()
    assert "English" not in client.get("/api/info").json()["languages"]
    corrections = f"/api/jobs/{upload}/corrections"
    assert client.get(corrections).json() == {} and client.put(corrections, json=[1]).status_code == 400
    assert client.put(corrections, json={"lines": {"1": {"emotion": "Fear"}}}).json() == {"saved": True}
    assert (tmp_path / "copies/my film corrections.json").exists()
    assert client.get(corrections).json()["lines"]["1"]["emotion"] == "Fear"
    asked = client.post(f"/api/jobs/{upload}/ask", json={"question": "Who is it?"})
    assert asked.status_code == 409 and "graphics card" in asked.json()["detail"]
    part = client.get(f"{base}/video.mp4", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == blob[10:20]
    names = zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{upload}/zip").content)).namelist()
    assert {"timeline.html", "video.mp4", "faces.csv"} <= set(names) and not any("cache" in n for n in names)
    again = client.post(f"/api/jobs/{upload}/continue", json={"settings": {"speech": False, "sounds": False, "emotions": False, **PLAIN, "detect_fps": 2, "crop_fps": 0}})
    assert again.json()["settings"]["detect_fps"] == 2
    for _ in range(200):
        if client.get("/api/jobs").json()[0]["state"] == "done":
            break
        time.sleep(.1)
    assert len(client.get(f"{base}/faces.csv").text.splitlines()) < 16
    assert list((tmp_path / "data/cache").iterdir())
    assert client.delete(f"/api/jobs/{upload}").json() == {"deleted": True}
    assert not list((tmp_path / "data/cache").iterdir())
    assert not (tmp_path / "data" / upload).exists()


def test_starts_from_a_notebook():
    """Colab passes on a drawing plugin that our own environment does not have."""
    pytest.importorskip("matplotlib")
    env = {**os.environ, "MPLBACKEND": "module://matplotlib_inline.not_here"}
    code = "import video_breakdown, matplotlib.pyplot; print(matplotlib.get_backend())"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip().lower() == "agg", done.stderr
