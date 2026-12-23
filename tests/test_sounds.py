import numpy as np
import pytest

from video_breakdown import clean, media, profile, sounds
from video_breakdown.config import Settings


def sentence(number, speaker, start, words):
    timed = [[w, start + i * .5, start + i * .5 + .4] for i, w in enumerate(words.split())]
    return {"id": number, "speaker": speaker, "start": start, "end": timed[-1][2], "words": timed, "overlap": 0}


def event(tag, start, end):
    return {"tag": tag, "start": start, "end": end, "score": .9, "person": tag in sounds.PEOPLE}


def curves(**spans):
    out = {tag: np.zeros(250, np.float32) for tag in sounds.TAGS}
    for tag, (a, b, value) in spans.items():
        out[tag.replace("_", " ")][a:b] = value
    return out


def test_every_sound_name_exists_in_the_model():
    names = sounds.class_names()
    assert len(names) == 447
    assert not [n for _, group in sounds.TAGS.values() for n in group if n not in names]


def test_a_cough_lands_between_the_right_words():
    s = [sentence(1, "Speaker 1", 0, "I said stop.")]
    e = [event("COUGH", .92, 1.0)]
    sounds.place(s, e)
    assert s[0]["tagged"] == "I said [COUGH] stop."
    assert e[0]["speaker"] == "Speaker 1" and e[0]["sentence"] == 1


def test_sounds_between_sentences():
    s = [sentence(1, "Speaker 1", 0, "One two."), sentence(2, "Speaker 1", 2, "Three."), sentence(3, "Speaker 2", 4, "Four.")]
    e = [event("SIGH", 1.2, 1.6), event("DOOR", 1.2, 1.6), event("LAUGH", 3.0, 3.4)]
    sounds.place(s, e)
    assert [x["speaker"] for x in e] == ["Speaker 1", "", ""]
    assert all(x["sentence"] is None for x in e) and s[0]["tagged"] == "One two."


def test_events_have_their_own_thresholds_and_explain_each_other():
    found = sounds.find_events(curves(SNEEZE=(50, 60, .12), COUGH=(50, 60, .35), LAUGH=(100, 110, .2)))
    assert [(e["tag"], e["start"], e["end"]) for e in found] == [("SNEEZE", 2.0, 2.4)]
    assert [e["tag"] for e in sounds.find_events(curves(LAUGH=(100, 110, .2)), .5)] == ["LAUGH"]


def test_a_broken_up_laugh_is_one_event_and_music_is_apart():
    c = curves(MUSIC=(0, 100, .9))
    c["LAUGH"][10:20] = c["LAUGH"][25:40] = .8
    assert len(sounds.find_events(c)) == 1
    assert sounds.find_music(c)[0]["end"] == 4.0


def test_windows_are_joined_at_the_right_time(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from video_breakdown import atst

    class Echo(torch.nn.Module):
        """Gives each 40 ms frame its loudness, so a click must come back at its own time."""

        def load(self, weights):
            return self

        def forward(self, audio):
            return audio.reshape(len(audio), 250, 640).amax(2, keepdim=True).expand(-1, -1, 447)

    torch.save({}, tmp_path / "w.pt")
    monkeypatch.setattr(sounds, "download", lambda *a: tmp_path / "w.pt")
    monkeypatch.setattr(atst, "SoundModel", Echo)
    audio = np.zeros(16000 * 37, np.float32)
    clicks = [0, 7.99, 8.0, 15.5, 31.96, 36.9]
    for t in clicks:
        audio[round(t * 16000)] = 1
    curve = sounds.listen(audio, Settings(device="cpu"), lambda p: None)["COUGH"]
    assert len(curve) == 925
    assert np.flatnonzero(curve).tolist() == [int(t * 25 + 1e-6) for t in clicks]


def test_small_model_shapes():
    torch = pytest.importorskip("torch")
    from video_breakdown.atst import SoundModel

    with torch.inference_mode():
        assert SoundModel(32, 1, 2).eval()(torch.randn(2, 160000)).shape == (2, 250, 447)


def test_which_parts_are_cleaned():
    music = [{"start": 5, "end": 8}, {"start": 9.5, "end": 12}, {"start": 40, "end": 59.8}]
    assert clean.stretches(Settings(), music, 60) == [[4, 13], [39, 60]]
    assert clean.stretches(Settings(clean_voice="off"), music, 60) == []
    assert clean.stretches(Settings(clean_voice="all"), [], 60) == [[0, 60]]


def test_cleaning_changes_only_its_part_and_keeps_the_time(moving_face, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    class Same(torch.nn.Module):
        sources = ["drums", "bass", "other", "vocals"]
        gain = 1.0

        def forward(self, mix):
            return torch.stack([mix * 0, mix * 0, mix * 0, mix * self.gain], 1)

    media.extract_audio(moving_face, tmp_path / "a.wav")
    audio = media.load_wav(tmp_path / "a.wav")
    monkeypatch.setattr(clean, "load_separator", Same)
    same = clean.clean_voice(moving_face, audio, [[2.0, 4.0]], Settings(device="cpu"), tmp_path, lambda p: None)
    # A separator that returns its input must give the original back, at the same moment.
    middle = slice(33000, 63000)
    assert np.abs(same - audio)[middle].max() < .02 * np.abs(audio).max() + .002
    Same.gain = 0.0
    silent = clean.clean_voice(moving_face, audio, [[2.0, 4.0]], Settings(device="cpu"), tmp_path, lambda p: None)
    assert np.array_equal(silent[:32000], audio[:32000]) and np.array_equal(silent[64000:], audio[64000:])
    assert np.abs(silent[36000:60000]).max() < .01 and not (tmp_path / "stereo.raw").exists()


def test_long_pieces_join_without_a_seam():
    torch = pytest.importorskip("torch")

    class Same(torch.nn.Module):
        sources = ["vocals"]

        def forward(self, mix):
            return mix[:, None]

    mix = torch.randn(2, 44100 * 31) * .1
    out = clean.separate(Same(), mix, "cpu", lambda p: None)
    assert np.abs(out - (mix.mean(0) - mix.mean()).numpy()).max() < 1e-3


def test_age_and_gender_summary():
    clear = profile.summarise([(4, 30, [.9, .1, 0]), (4, 34, [.8, .2, 0]), (2, 80, [.9, .1, 0])])
    assert clear["age"] == 34 and clear["age_range"] == [24, 44] and clear["gender"] == "female"
    assert profile.summarise([(6, 40, [.55, .45, 0])])["gender"] == "unclear"
    assert profile.summarise([(3, 40, [.9, .1, 0])])["age"] is None


def test_clips_avoid_other_voices():
    s = [{"start": 0, "end": 30, "overlap": 0}, {"start": 40, "end": 45, "overlap": .5}, {"start": 50, "end": 51, "overlap": 0}]
    assert profile.choose_clips(s) == [(0, 10.0)]


@pytest.fixture(scope="session")
def tiny_profile(tmp_path_factory):
    """An untrained model with the same layers as the real one, to test loading and shapes."""
    pytest.importorskip("transformers")
    import torch
    from safetensors.torch import save_file
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    folder = tmp_path_factory.mktemp("profile")
    config = Wav2Vec2Config(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
                            conv_dim=(8,) * 7, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
    weights = {f"wav2vec2.{k}": v.clone() for k, v in Wav2Vec2Model(config).state_dict().items()}
    for head, size in (("age", 1), ("gender", 3)):
        weights |= {f"{head}.dense.weight": torch.randn(16, 16), f"{head}.dense.bias": torch.zeros(16),
                    f"{head}.out_proj.weight": torch.randn(size, 16), f"{head}.out_proj.bias": torch.zeros(size)}
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    config.save_pretrained(folder)
    Wav2Vec2FeatureExtractor(return_attention_mask=False).save_pretrained(folder)
    return str(folder)


def test_profile_model_runs(tiny_profile):
    s = [{**sentence(1, "Speaker 1", 0, "a b"), "end": 8.0}, {**sentence(2, "Speaker 2", 9, "a b"), "end": 11.0}]
    audio = np.random.default_rng(0).normal(0, .1, 16000 * 12).astype(np.float32)
    out = profile.describe(s, audio, Settings(profile_model=tiny_profile, device="cpu"), lambda p: None)
    assert out["Speaker 1"]["age"] is not None and out["Speaker 2"]["age"] is None
