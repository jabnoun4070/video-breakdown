"""The models offered in the lists. Any other Hugging Face model of the same kind can be typed in."""

from __future__ import annotations

from typing import Any

# (id, name in the list, what to know about it)
MODELS: dict[str, dict[str, Any]] = {
    "asr_model": {"name": "Speech to text", "several": False, "list": [
        ("large-v3-turbo", "Whisper large-v3-turbo", "Best balance of speed and quality"),
        ("large-v3", "Whisper large-v3", "Slower, sometimes better on hard sound"),
        ("distil-large-v3", "Distil-Whisper large-v3", "Fast, English only"),
        ("medium.en", "Whisper medium.en", "English only, less memory"),
        ("small.en", "Whisper small.en", "English only, for a computer without a graphics card"),
        ("base.en", "Whisper base.en", "English only, fastest, more mistakes"),
    ]},
    "text_model": {"name": "Emotion from the words", "several": True, "list": [
        ("jihedjabnoun/text-emotion-distilroberta", "DistilRoBERTa by J. Jabnoun", "7 emotions"),
        ("j-hartmann/emotion-english-distilroberta-base", "DistilRoBERTa by J. Hartmann",
         "7 emotions, trained on six datasets"),
    ]},
    "audio_model": {"name": "Emotion from the voice", "several": True, "list": [
        ("jihedjabnoun/hubert-emotion-recognition-v2", "HuBERT by J. Jabnoun", "7 emotions"),
        ("superb/hubert-large-superb-er", "HuBERT large, SUPERB", "4 emotions: neutral, happiness, anger, sadness (IEMOCAP)"),
        ("Dpngtm/wav2vec2-emotion-recognition", "Wav2Vec2 by Dpngtm", "7 emotions, calm counts as neutral"),
        ("3loi/SER-Odyssey-Baseline-WavLM-Categorical", "WavLM large, Odyssey 2024",
         "Trained on natural podcast speech, not on actors. Runs code from its authors, at a fixed version"),
    ]},
    "face_model": {"name": "Emotion from the face", "several": True, "list": [
        ("jihedjabnoun/vit-face-emotion-recognition", "ViT by J. Jabnoun", "7 emotions, four datasets"),
        ("trpakov/vit-face-expression", "ViT by trpakov", "7 emotions, FER2013"),
    ]},
    "object_model": {"name": "Objects", "several": False, "list": [
        ("ustc-community/dfine-small-obj365", "D-FINE small, 365 kinds", "Fast"),
        ("ustc-community/dfine-medium-obj365", "D-FINE medium, 365 kinds", "A little better, slower"),
        ("ustc-community/dfine-large-obj365", "D-FINE large, 365 kinds", "Needs a graphics card"),
        ("ustc-community/dfine-medium-obj2coco", "D-FINE medium, 80 kinds", "Fewer kinds, fewer mistakes"),
    ]},
    "language_model": {"name": "Descriptions, translation and questions", "several": False, "list": [
        ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3-VL 4B", "Fits a 15 GB graphics card (T4)"),
        ("Qwen/Qwen3-VL-2B-Instruct", "Qwen3-VL 2B", "Faster, weaker answers"),
        ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL 8B", "Better answers, needs 24 GB (L4 or A100)"),
    ]},
    "detector": {"name": "Face detector", "several": False, "list": [
        ("yunet", "YuNet", "Recommended"),
        ("mtcnn", "MTCNN", ""),
        ("dnn", "OpenCV DNN", "Old, for comparison"),
        ("mtcnn+dnn", "MTCNN and DNN together", ""),
        ("yunet+mtcnn", "YuNet and MTCNN together", ""),
    ]},
}

# Models whose authors ship their own code. It only runs for these, at the version that was looked at.
OWN_CODE = {"3loi/SER-Odyssey-Baseline-WavLM-Categorical": "50632bbc8b89cbaa45077f1404601d9776cfe387"}

LANGUAGES = ["Arabic", "Chinese", "Dutch", "English", "French", "German", "Hindi", "Indonesian", "Italian", "Japanese",
             "Korean", "Polish", "Portuguese", "Russian", "Spanish", "Turkish", "Vietnamese"]


# Whisper's codes for the languages above, to leave out the one the video is already in
CODES = dict(zip(["ar", "zh", "nl", "en", "fr", "de", "hi", "id", "it", "ja", "ko", "pl", "pt", "ru", "es", "tr", "vi"], LANGUAGES, strict=True))


def split(value: str) -> list[str]:
    """"a, b" to ["a", "b"], each once, in order."""
    return list(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))


def nice(model: str) -> str:
    """The name in the list, or the id."""
    for kind in MODELS.values():
        for key, name, _ in kind["list"]:
            if key == model:
                return name
    return model
