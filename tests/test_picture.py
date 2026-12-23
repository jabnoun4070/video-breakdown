"""Scenes, objects, text on screen, people, lips, the language model and the subtitle files."""

import xml.dom.minidom
from pathlib import Path

import numpy as np
import pytest

from video_breakdown import brain, people, scenes, subtitles
from video_breakdown.config import Settings


def test_text_gets_its_spaces_back():
    assert scenes.spaced("CentersforDisease") == "Centers for Disease"
    assert scenes.spaced("MichaelF.lademarco,MD,MPH") == "Michael F. lademarco, MD, MPH"
    assert scenes.spaced("CDCDeputyDirector") == "CDC Deputy Director"
    assert scenes.spaced("Control and Prevention") == "Control and Prevention"


@pytest.mark.parametrize("line,name", [
    ("Michael F. lademarco, MD, MPH", "Michael F. Iademarco"), ("JOHN SMITH", "John Smith"), ("Dr. Jihed Jabnoun, PhD", "Jihed Jabnoun"),
    ("Breaking News", ""), ("CDC Deputy Director", ""), ("New York City", ""), ("Subscribe", ""), ("John", "")])
def test_which_captions_are_names(line, name):
    assert scenes.person_name(line) == name


def test_text_stays_one_row_while_it_is_on_screen():
    line = ["Hello World", .95, .1, .8, .3, .05]
    rows = scenes.text_on_screen([[1, [line]], [4, [["HelloWorld", .97, .1, .8, .3, .05]]], [7, []], [20, [line]]], 3)
    assert [(r["start"], r["end"], r["text"]) for r in rows] == [(1, 4.5, "HelloWorld"), (20, 20.5, "Hello World")]


def picture(t, colour):
    colours = np.zeros(432, int)
    colours[colour] = 255
    return {"t": t, "name": f"{t}.jpg", "colours": colours.tolist()}


def test_a_dialogue_is_one_scene_and_a_lecture_is_cut():
    seen = {"cuts": [5, 10, 15, 20, 25], "objects": [], "text": [], "pictures": [picture(t + .6, c) for t, c in (
        (0, 1), (5, 2), (10, 1), (15, 200), (20, 201), (25, 200))]}
    found = scenes.find_scenes(scenes.find_shots(seen, 30), 15)
    assert found[0]["start"] == 0 and found[-1]["end"] == 30 and any(s["end"] == 15 for s in found)
    assert all(a["end"] == b["start"] for a, b in zip(found, found[1:], strict=False))
    talk = {"cuts": [], "objects": [], "text": [], "pictures": [picture(t, 1) for t in range(0, 600, 10)]}
    lecture = scenes.find_scenes(scenes.find_shots(talk, 600), 30)
    assert 8 <= len(lecture) <= 20 and all(1 <= len(s["pictures"]) <= 4 for s in lecture)


def test_objects_are_counted_once_and_joined_over_a_short_miss():
    objects = [[t, [["Car", .9, .1, .1, .2, .2]] if t not in (3, 20) else []] for t in range(0, 30)]
    table = scenes.object_table(objects, 1)
    assert table[0]["ranges"] == [[0, 30]] and table[0]["seconds"] == 28
    small = scenes.compact(objects[:1])
    assert small == {"labels": ["Car"], "frames": [[0, [[0, 90, 100, 100, 200, 200]]]]}


def track(number, start, end, person=None, cover="a.jpg"):
    return {"id": number, "start": start, "end": end, "person": person, "cover": cover, "clear": .1,
            "points": [[t, .4, .2, .2, .3, .9, cover] for t in np.arange(start, end, .2)]}


def test_faces_of_one_person_are_joined_but_never_two_at_once():
    pytest.importorskip("scipy")
    a, b = np.eye(4)[0], np.eye(4)[1]
    tracks = [track(1, 0, 5), track(2, 6, 9), track(3, 6, 9), track(4, 10, 11)]
    groups = people.group(tracks, {1: a, 2: a, 3: a, 4: b})
    assert groups["2"] != groups["3"] and groups["1"] in (groups["2"], groups["3"]) and groups["4"] not in (groups["1"], groups["2"])
    assert people.group(tracks[:1], {1: a}) == {"1": 1} and people.group([], {}) == {}


def line(start, end, speaker, text="Some words here."):
    return {"start": start, "end": end, "speaker": speaker, "text": text, "words": [[w, start, end] for w in text.split()]}


def test_lips_correct_the_speaker():
    tracks = [track(1, 0, 40, 1), track(2, 0, 40, 2)]
    talk = {"1": [[t, 3 if t < 10 or t >= 24 else -1] for t in np.arange(0, 40, .2)],
            "2": [[t, 3 if 10 <= t < 24 else -1] for t in np.arange(0, 40, .2)]}
    said = [line(0, 9, "A"), line(10, 18, "B"), line(20, 23, "A"), line(23.1, 23.6, "A"), line(25, 30, "A")]
    mouths = people.Mouths(tracks, talk)
    links = people.match(said, mouths)
    assert links == {"A": 1, "B": 2}
    assert people.correct(said, mouths, links) == 1
    assert [s["speaker"] for s in said] == ["A", "B", "B", "A", "A"]  # the very short one is left as it was
    assert said[2]["speaker_by_voice"] == "A" and said[2]["seen"] and not said[3]["seen"]


def test_names_come_from_captions_and_introductions():
    tracks = [track(1, 0, 5, 1), track(2, 6, 9, 2)]
    said = [line(0, 4, "A", "Hello, I'm Ada Lovelace."), line(6, 8, "B", "I am Very Happy to be here."), line(8, 9, "B", "Yes.")]
    for s, p in zip(said, (1, 2, 2), strict=True):
        s["person"] = p
    names = people.name_people([{"name": "Alan Turing", "role": "Mathematician", "start": 6.5, "end": 8}], tracks, said, {"A": 1, "B": 2})
    assert names[1]["name"] == "Ada Lovelace" and names[2] == {"name": "Alan Turing", "role": "Mathematician", "from": "a caption on screen"}
    table = people.table(tracks, {"A": 1, "B": 2}, names)
    assert [(p["id"], p["name"], p["speaker"], p["seconds"]) for p in table] == [(1, "Ada Lovelace", "A", 5), (2, "Alan Turing", "B", 3)]


def test_a_misheard_name_is_spelled_as_on_screen():
    said = [line(0, 4, "A", "This is Michael Yadomarco, a doctor."), line(5, 6, "A", "Yadomarco's work and Richard here.")]
    assert people.fix_spelling(said, ["Michael F. Iademarco"]) == {"Yadomarco": "Iademarco"}
    assert said[0]["text"] == "This is Michael Iademarco, a doctor." and said[1]["text"] == "Iademarco's work and Richard here."


def test_lip_network_and_its_sound_features():
    torch = pytest.importorskip("torch")
    from video_breakdown import lips

    model = lips.load("cpu")
    with torch.inference_mode():
        out = model(torch.zeros(1, 40, 13), torch.zeros(1, 10, 112, 112))
    assert out.shape == (1, 10)
    assert lips.mfcc(np.random.default_rng(0).normal(0, 1000, 16000).astype(np.float32)).shape == (99, 13)


class Writer:
    """Answers like a language model, with its usual faults."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, messages, longest=200):
        self.asked += messages
        return [self.answers.pop(0) for _ in messages]


def test_answers_in_json_are_read_even_when_cut():
    assert brain.read_json('Sure!\n```json\n{"title": "A"}\n```') == {"title": "A"}
    assert brain.read_json('[{"scene": 1, "title": "A"}, {"scene": 2, "ti')[0] == {"scene": 1, "title": "A"}
    assert brain.read_json("no json here") is None


def test_story_keeps_only_scenes_that_exist():
    found = [{"id": i, "start": i * 10.0 - 10, "end": i * 10.0, "title": f"S{i}", "description": "d", "objects": [], "text": []} for i in range(1, 7)]
    writer = Writer("A summary.", '[{"scene": 1, "title": "One"}, {"scene": 9, "title": "Not there"}, {"scene": 4, "title": "Two"}, {"scene": 2, "title": "Back"}]',
                    '[{"scene": 3, "why": "x"}, {"scene": 3, "why": "again"}, "junk"]')
    story = brain.tell(writer, found, [], 60, lambda p: None)
    assert [(c["start"], c["title"]) for c in story["chapters"]] == [(0, "One"), (30, "Two")]
    assert [m["scene"] for m in story["moments"]] == [3] and story["summary"] == "A summary."


def test_a_skipped_translation_is_asked_again():
    writer = Writer("1. Bonjour.\n3) Merci.", "Au revoir.")
    assert brain.translate(writer, ["Hello.", "Goodbye.", "Thanks."], "French", lambda p: None) == ["Bonjour.", "Au revoir.", "Merci."]


def test_translation_knows_who_speaks():
    writer = Writer("1. (une femme) Je suis désolée.\n2. Je suis désolé.")
    assert brain.translate(writer, ["I'm sorry.", "I'm sorry."], "French", lambda p: None, ["a woman", "a man"]) == ["Je suis désolée.", "Je suis désolé."]
    assert "1. (a woman) I'm sorry.\n2. (a man) I'm sorry." in writer.asked[0][0]


def test_long_answers_are_kept_tidy():
    assert brain.whole('One. "Two." And a man with a') == 'One. "Two."' and brain.whole("Done.") == "Done." and brain.whole("no end") == "no end"
    chapters = [{"start": s, "title": str(s)} for s in (0, 2, 50, 55, 100)]
    assert [c["start"] for c in brain.fewer(chapters, 3, 160)] == [0, 55, 100]


def test_a_question_gets_the_right_lines(tmp_path):
    result = {"title": "T", "summary": "", "chapters": [], "scenes": [], "sentences": [
        {"start": i * 5.0, "speaker": "A", "text": "nothing much" if i != 70 else "the telescope broke", "tagged": "nothing much" if i != 70 else "the telescope broke"}
        for i in range(100)]}
    writer = Writer("It broke at [5:50].")
    assert brain.answer(writer, "When did the telescopes break?", result, tmp_path, None) == "It broke at [5:50]."
    assert "[5:50] A: the telescope broke" in writer.asked[0][0] and len(writer.asked[0][0]) < 8000


def test_the_language_model_needs_a_graphics_card():
    assert "graphics card" in brain.missing(Settings(device="cpu"))


def test_subtitle_files():
    s = [{"start": 0.0, "end": 9.0, "speaker": "Speaker 1", "name": "Ada <L>", "text": " ".join(["word"] * 30), "words": [["word", i * .3, i * .3 + .25] for i in range(30)],
          "emotion": {"final": "Neutral"}}, {"start": 9.5, "end": 10, "speaker": "Speaker 2", "text": "Yes & no.", "words": [["Yes", 9.5, 9.6], ["&", 9.6, 9.7], ["no.", 9.7, 10]]}]
    cues = subtitles.cues(s)
    assert len(cues) == 4 and all(b > a for a, b, *_ in cues) and cues[1][1] <= cues[2][0]
    assert all(len(block.split("\n")) <= 4 for block in subtitles.srt(cues).strip().split("\n\n"))
    assert "<v Ada &lt;L&gt;>" in subtitles.vtt(cues)
    chinese = subtitles.cues(s, ["你好世界", ""])
    assert chinese[0][3].replace(" ", "") == "你好世界"[:len(chinese[0][3])] and chinese[-1][3] == "Yes & no."
    result = {"sentences": s, "sounds": [], "scenes": [{"start": 0, "end": 10, "objects": ["Car"]}], "translations": {"French": ["a", "b"]}, "video": {"file": "video.mp4"}}
    tree = xml.dom.minidom.parseString(subtitles.eaf(result))
    assert [t.getAttribute("TIER_ID") for t in tree.getElementsByTagName("TIER")] == ["Ada <L>", "Ada <L> emotion", "Speaker 2", "Scenes", "French"]
    slots = {x.getAttribute("TIME_SLOT_ID") for x in tree.getElementsByTagName("TIME_SLOT")}
    assert {a.getAttribute("TIME_SLOT_REF2") for a in tree.getElementsByTagName("ALIGNABLE_ANNOTATION")} <= slots


def test_the_page_has_every_part():
    web = Path(brain.__file__).parent / "web"
    page, code = (web / "results.html").read_text(), (web / "player.js").read_text()
    import re

    for name in set(re.findall(r"\$\('(\w+)'\)", code)):
        assert f'id="{name}"' in page, name
