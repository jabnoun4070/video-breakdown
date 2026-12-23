from video_breakdown.config import Settings
from video_breakdown.segments import Intervals, build_sentences, flatten_words


def words(text, start=0.0, step=0.4, gap=0.05):
    out = []
    for i, w in enumerate(text.split()):
        out.append({"word": w, "start": start + i * step, "end": start + (i + 1) * step - gap})
    return out


def segment(items):
    return {"start": items[0]["start"], "end": items[-1]["end"], "text": " ".join(w["word"] for w in items), "words": items}


def test_splits_at_sentence_ends_but_not_abbreviations():
    s = build_sentences([segment(words("Hello Dr. Smith. How are you? Fine"))], [], Settings())
    assert [x["text"] for x in s] == ["Hello Dr. Smith.", "How are you?", "Fine"]
    assert {x["speaker"] for x in s} == {"Speaker 1"} and {x["turn"] for x in s} == {1}


def test_speaker_change_inside_a_segment_starts_a_new_sentence_and_turn():
    s = build_sentences([segment(words("are you coming? yes I am"))],
                        [{"start": 0, "end": 1.18, "speaker": "B"}, {"start": 1.18, "end": 3, "speaker": "A"}], Settings())
    assert [(x["speaker"], x["text"], x["turn"]) for x in s] == [
        ("Speaker 1", "are you coming?", 1), ("Speaker 2", "yes I am", 2)]


def test_one_word_flip_is_undone():
    s = build_sentences([segment(words("I really think so"))], [
        {"start": 0, "end": .4, "speaker": "A"}, {"start": .4, "end": .8, "speaker": "B"},
        {"start": .8, "end": 2, "speaker": "A"}], Settings())
    assert len(s) == 1


def test_untimed_words_get_times():
    items = [{"word": "in", "start": 1.0, "end": 1.2}, {"word": "2014."}, {"word": "Then", "start": 2.0, "end": 2.2}]
    timed = flatten_words([{"start": 1.0, "end": 2.2, "text": "", "words": items}])
    assert timed[1]["start"] == 1.2 and timed[1]["end"] == 2.0
    lost = flatten_words([{"start": 5, "end": 6, "text": "no times here", "words": []}])
    assert [round(w["end"], 2) for w in lost] == [5.33, 5.67, 6.0]


def test_long_pause_starts_a_conversation():
    s = build_sentences([segment(words("One.")), segment(words("Two.", 10)), segment(words("Three.", 60))], [], Settings())
    assert [(x["turn"], x["conversation"]) for x in s] == [(1, 1), (2, 1), (3, 2)]


def test_long_sentence_is_cut_and_loses_no_word():
    text = " ".join(f"w{i}" for i in range(200))
    s = build_sentences([segment(words(text))], [], Settings())
    assert " ".join(x["text"] for x in s) == text
    assert max(x["end"] - x["start"] for x in s) <= 20


def test_overlap_counts_people_not_intervals():
    i = Intervals([{"start": 0, "end": 10, "speaker": "A"}, {"start": 5, "end": 7, "speaker": "B"},
                   {"start": 8, "end": 9, "speaker": "A"}])
    assert abs(i.overlap(0, 10) - 0.2) < 1e-9
    assert i.speaker(20, 21) is None


def test_a_stretched_word_keeps_only_its_spoken_part():
    # "Listen... And [long music] action": "And" was timed over the whole gap.
    items = [{"word": "Listen.", "start": 0, "end": .5}, {"word": "And", "start": 5, "end": 20}, {"word": "action!", "start": 20.1, "end": 20.6}]
    speech = [{"start": 0, "end": .5, "speaker": "A"}, {"start": 8, "end": 9, "speaker": "B"}, {"start": 19.5, "end": 21, "speaker": "A"}]
    assert build_sentences([segment(items)], speech, Settings())[1]["words"][0] == ["And", 19.5, 20]
    # Nobody heard there: the end beside the next word is kept.
    assert build_sentences([segment(items)], [], Settings())[1]["words"][0] == ["And", 18.5, 20]


def test_a_sentence_cut_in_one_breath_goes_to_one_speaker():
    # B starts while A is still talking, so both are heard during the first two words.
    s = build_sentences([segment(words("Oh, whatever, Tom."))],
                        [{"start": 0, "end": .78, "speaker": "A"}, {"start": 0.05, "end": 1.2, "speaker": "B"}], Settings())
    assert [x["text"] for x in s] == ["Oh, whatever, Tom."]
    s = build_sentences([segment(words("We already tried that one. No."))],
                        [{"start": 0, "end": 1.18, "speaker": "A"}, {"start": 1.18, "end": 3, "speaker": "B"}], Settings())
    assert [(x["speaker"], x["text"]) for x in s] == [("Speaker 1", "We already tried that one."), ("Speaker 2", "No.")]


def test_no_words():
    assert build_sentences([], [], Settings()) == []


def texts(text):
    return [s["text"] for s in build_sentences([segment(words(text))], [], Settings())]


def test_names_and_hesitations_do_not_end_a_sentence():
    assert texts("Michael F. Iademarco is here. Hello.") == ["Michael F. Iademarco is here.", "Hello."]
    assert texts("I said... stop. Wait... What?") == ["I said... stop.", "Wait...", "What?"]
    assert texts("He works in the U.S. Navy now. Yes.") == ["He works in the U.S. Navy now.", "Yes."]
    assert texts("So did I. Then we left.") == ["So did I.", "Then we left."]


def test_a_corrected_speaker_makes_the_sentence_whole_again():
    seen = []

    def check(rows):
        seen.extend(rows)
        return {1: "A"}

    # The pause before "surveillance?" is too long to join the pieces without comparing the voices.
    items = words("challenges you face in") + words("surveillance? Some.", 2)
    s = build_sentences([segment(items)], [
        {"start": 0, "end": 1.59, "speaker": "A"}, {"start": 1.95, "end": 4, "speaker": "B"}], Settings(), check)
    assert [r["speaker"] for r in seen] == ["A", "B", "B"]
    assert [(x["speaker"], x["text"]) for x in s] == [
        ("Speaker 1", "challenges you face in surveillance?"), ("Speaker 2", "Some.")]
