"""The emotion code runs here on tiny untrained models, to test loading and shapes, not quality."""
import numpy as np
import pytest

from video_breakdown.config import EMOTIONS, Settings
from video_breakdown.emotion import combine, label_map

LABELS = ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]


def peak(name, value):
    rest = (1 - value) / 6
    return {e: value if e == name else rest for e in EMOTIONS}


def test_agreement_and_uncertainty():
    s = Settings()
    assert combine(peak("Anger", .8), peak("Anger", .7), s)["final"] == "Anger"
    weak = combine(peak("Anger", .4), None, s)
    assert weak["final"] == "Uncertain" and weak["best"] == "Anger"
    close = {**dict.fromkeys(EMOTIONS, 0.0), "Anger": .52, "Fear": .48}
    assert combine(close, None, s)["final"] == "Uncertain"
    assert combine(None, None, s)["final"] == "Uncertain"


def test_label_names():
    assert label_map({0: "joy", 1: "sad", 2: "contempt"}, "m") == {0: "Happiness", 1: "Sadness"}
    with pytest.raises(ValueError):
        label_map({0: "LABEL_0", 1: "LABEL_1"}, "m")


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification,
                              Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification)

    names = {"id2label": dict(enumerate(LABELS)), "label2id": {n: i for i, n in enumerate(LABELS)}}
    text, audio = tmp_path_factory.mktemp("text"), tmp_path_factory.mktemp("audio")
    vocab = {w: i for i, w in enumerate(["<s>", "<pad>", "</s>", "<unk>", "hello", "there"])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>").save_pretrained(text)
    RobertaForSequenceClassification(RobertaConfig(
        vocab_size=6, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
        max_position_embeddings=140, **names)).save_pretrained(text)
    Wav2Vec2ForSequenceClassification(Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16, conv_dim=(8,) * 7,
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, classifier_proj_size=8, **names)).save_pretrained(audio)
    Wav2Vec2FeatureExtractor(return_attention_mask=False).save_pretrained(audio)
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    face = tmp_path_factory.mktemp("face")
    ViTForImageClassification(ViTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16,
                                        image_size=32, patch_size=16, **names)).save_pretrained(face)
    ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(face)
    return str(text), str(audio), str(face)


def test_models_run(tiny_models):
    from video_breakdown.emotion import read_texts, read_voices

    settings = Settings(text_model=tiny_models[0], audio_model=tiny_models[1], device="cpu")
    audio = np.random.default_rng(0).normal(0, .1, 16000 * 30).astype(np.float32)
    by_text = read_texts(tiny_models[0], ["hello there", "hello", "word " * 300], settings, lambda p: None)
    by_voice = read_voices(tiny_models[1], [[0, 2], [3, 3.2], [4, 29]], audio, settings, lambda p: None)
    out = [combine(a, b, settings) for a, b in zip(by_text, by_voice, strict=True)]
    assert out[1]["audio"] is None and out[1]["scores"] == out[1]["text"]
    for one in out:
        assert abs(sum(one["scores"].values()) - 1) < .01


def test_short_sentences_are_read_with_their_neighbour():
    from video_breakdown.emotion import too_little, with_context

    def s(text, turn):
        return {"text": text, "words": text.split(), "turn": turn}

    rows = [s("Terrific.", 1), s("What is next?", 1), s("Thank you.", 2), s("I am glad to be here.", 3), s("Yes.", 3)]
    read = with_context(rows)
    assert read == ["Terrific. What is next?", "What is next?", "Thank you.", "I am glad to be here.",
                    "I am glad to be here. Yes."]
    assert [too_little(r, t, None) for r, t in zip(rows, read, strict=True)] == [False, False, True, False, False]
