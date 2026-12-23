import cv2
import numpy as np
import pytest
from conftest import encode, photo

from video_breakdown import faces, media, watch
from video_breakdown.config import Settings


def detector_or_skip(name):
    try:
        return faces.Detector(Settings(detector=name, device="cpu"))
    except RuntimeError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("name", ["yunet", "mtcnn", "dnn", "mtcnn+dnn", "yunet+mtcnn"])
def test_detectors_find_one_face(name):
    detector = detector_or_skip(name)
    found = detector(photo())
    assert len(found) == 1
    x, y, w, h, _ = found[0]
    assert abs(x + w / 2 - 222) < 25 and abs(y + h / 2 - 115) < 35  # the face is at about (222, 115)
    assert detector(np.zeros((300, 400, 3), np.uint8)) == []


def test_track_follows_the_face_in_time_and_stops_at_the_cut(moving_face, tmp_path):
    info = media.probe(moving_face)
    calls = []
    frames = faces.scan(moving_face, info, Settings(), tmp_path / "pieces", tmp_path / "work", calls.append)
    faces.unpack(tmp_path / "pieces", tmp_path / "faces")
    assert len(frames) == 30 and calls[-1] == 1
    assert [f["t"] for f in frames if f["cut"]] == [4.0]
    tracks = faces.track(frames)
    assert len(tracks) == 2 and tracks[0]["end"] == 3.8 and tracks[1]["start"] == 4.0
    for t, x, y, w, h, *_ in tracks[0]["points"]:
        centre = (x + w / 2) * 854
        assert abs(centre - (80 * t + 222 * 360 / 512)) < 12  # box and time agree
    assert len(list((tmp_path / "faces").rglob("*.jpg"))) == 6
    assert (tmp_path / "faces" / tracks[0]["cover"]).exists()


def test_scan_goes_on_after_an_interruption(moving_face, tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "CHUNK_SECONDS", 2)
    info = media.probe(moving_face)

    def stop(p):
        if p > .5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        faces.scan(moving_face, info, Settings(), tmp_path / "pieces", tmp_path / "work", stop)
    assert (tmp_path / "pieces" / "0000.zip").exists()
    frames = faces.scan(moving_face, info, Settings(), tmp_path / "pieces", tmp_path / "work", lambda p: None)
    assert [f["t"] for f in frames if f["cut"]] == [4.0]  # the cut falls exactly between two pieces
    assert [f["t"] for f in frames] == [round(i / 5, 3) for i in range(30)]


def test_brief_miss_keeps_the_track_and_flicker_is_dropped():
    box = [.4, .4, .1, .2, .9, ""]
    frames = [{"t": i / 5, "cut": False, "boxes": [] if i in (4, 5) else [box]} for i in range(10)]
    frames[7]["boxes"] = [box, [.8, .1, .05, .1, .8, ""]]
    assert len(faces.track(frames)) == 1


def test_two_faces_do_not_swap():
    frames = [{"t": i / 5, "cut": False, "boxes": [[.6 - i * .01, .4, .1, .2, .9, ""], [.1 + i * .01, .4, .1, .2, .9, ""]]}
              for i in range(12)]
    tracks = faces.track(frames)
    assert len(tracks) == 2
    for k in tracks:
        x = [p[1] for p in k["points"]]
        assert max(abs(a - b) for a, b in zip(x, x[1:])) < .02


def test_rotated_phone_video(tmp_path):
    flat = encode(tmp_path / "flat.mp4", [cv2.rotate(cv2.resize(photo(), (640, 480)), cv2.ROTATE_90_CLOCKWISE)] * 20,
                  10, (480, 640), sound=False, extra=("-pix_fmt", "yuv420p"))
    turned = tmp_path / "turned.mp4"
    media._run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(flat), "-c", "copy", str(turned)])
    info = media.probe(turned)
    assert (info.width, info.height) == (640, 480) and not info.has_audio
    frame = next(media.read_frames(turned, info, 0, 1, 5, 960))
    assert frame.shape == (480, 640, 3)
    assert len(faces.Detector(Settings())(frame)) == 1


def test_cut_between_two_dark_shots():
    """Dark scenes change little at a cut, but their colours do. A moving picture is not a cut."""
    noise = np.random.default_rng(0).integers(0, 30, (360, 640, 3), np.uint8)
    red, blue = noise.copy(), noise.copy()
    red[:, :, 2] += 35
    blue[:, :, 0] += 35
    assert watch.is_cut(watch.look(red), watch.look(blue))
    scene = cv2.resize(photo(), (640, 360))
    assert not watch.is_cut(watch.look(scene), watch.look(np.roll(scene, 25, axis=1)))
