"""All the settings of a run, with validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from .models import LANGUAGES, split

EMOTIONS = ["Neutral", "Happiness", "Surprise", "Sadness", "Fear", "Disgust", "Anger"]
UNCERTAIN = "Uncertain"
DETECTORS = ("yunet", "mtcnn", "dnn")


@dataclass
class Settings:
    # What to run
    speech: bool = True
    diarize: bool = True
    emotions: bool = True
    sounds: bool = True
    profile: bool = True  # estimated age and gender of each speaker
    faces: bool = True
    people: bool = True    # recognise the same face after a cut, and find who on screen is talking
    objects: bool = True
    read_text: bool = True  # text on screen; name captions also name the people
    describe: bool = True   # scenes, chapters, summary and key moments; needs a graphics card
    translate_to: str = ""  # languages of the extra subtitles, for example "French, Arabic"; needs a graphics card

    # Speech
    language: str = "en"
    asr_model: str = "large-v3-turbo"
    names: str = ""  # names and rare words the transcript should spell right, for example "Iademarco, CDC"
    batch_size: int = 16
    device: str = "auto"
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None

    # Music and noise. Cleaning often makes Whisper worse, so the transcript uses the original sound
    # unless told otherwise. The cleaned voice serves the voice emotion, the age and the gender.
    clean_voice: str = "music"  # "off", "music" (only where there is music) or "all"
    transcribe_cleaned: bool = False
    sound_strictness: float = 1.0  # multiplies the score each sound needs

    # Grouping, in seconds
    max_sentence: float = 20.0
    turn_gap: float = 5.0
    conversation_gap: float = 30.0

    # Emotion. The weights are hand-set, not tuned: see "Known limits" in the README. They can be moved in the player.
    # Several models can be given with commas: the first one counts, and the player can switch to the others.
    text_model: str = "jihedjabnoun/text-emotion-distilroberta"
    audio_model: str = "jihedjabnoun/hubert-emotion-recognition-v2"
    face_model: str = "jihedjabnoun/vit-face-emotion-recognition"
    profile_model: str = "audeering/wav2vec2-large-robust-24-ft-age-gender"
    text_weight: float = 0.85
    voice_weight: float = 0.15
    face_weight: float = 0.15  # used when the speaker's face is on screen
    uncertain_below: float = 0.5
    uncertain_margin: float = 0.1

    # Faces. "mtcnn+dnn" runs both detectors and merges their boxes.
    detector: str = "yunet"
    detect_fps: float = 5.0
    crop_fps: float = 1.0
    min_face: int = 32
    face_score: float = 0.8
    detect_width: int = 960

    # The picture
    object_model: str = "ustc-community/dfine-small-obj365"
    objects_fps: float = 2.0
    object_score: float = 0.5
    text_every: float = 3.0       # seconds between two readings of the screen, when the picture changes
    scene_seconds: float = 30.0   # wanted length of a scene
    language_model: str = "Qwen/Qwen3-VL-4B-Instruct"

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Settings":
        known = {f.name: f for f in fields(cls)}
        unknown = set(values) - set(known)
        if unknown:
            raise ValueError(f"Unknown setting: {', '.join(sorted(unknown))}")
        clean: dict[str, Any] = {}
        for name, value in values.items():
            default = known[name].default
            if value is None or value == "":
                if default is None or default == "":
                    continue
                raise ValueError(f"{name} cannot be empty")
            try:
                if isinstance(default, bool):
                    if not isinstance(value, bool):
                        raise TypeError
                    clean[name] = value
                elif isinstance(default, int) or default is None:
                    clean[name] = int(value)
                elif isinstance(default, float):
                    clean[name] = float(value)
                else:
                    clean[name] = str(value).strip()
            except (TypeError, ValueError):
                raise ValueError(f"{name} has an invalid value: {value!r}") from None
        return cls(**clean)

    def validate(self) -> None:
        def between(name: str, low: float, high: float) -> None:
            value = getattr(self, name)
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} must be between {low:g} and {high:g}, not {value}")

        between("detect_fps", 0.2, 30)
        between("crop_fps", 0, 30)
        between("batch_size", 1, 128)
        between("min_face", 8, 1000)
        between("face_score", 0.05, 1)
        between("detect_width", 160, 3840)
        between("max_sentence", 2, 120)
        between("turn_gap", 0, 3600)
        between("conversation_gap", 0, 36000)
        between("objects_fps", 0.1, 30)
        between("text_every", 0.5, 600)
        between("scene_seconds", 5, 600)
        for name in ("text_weight", "voice_weight", "face_weight", "uncertain_below", "uncertain_margin", "object_score"):
            between(name, 0, 1)
        if self.text_weight + self.voice_weight + self.face_weight <= 0:
            raise ValueError("At least one of the three emotion weights must be above 0")
        for name in ("text_model", "audio_model", "face_model"):
            if not split(getattr(self, name)):
                raise ValueError(f"{name} cannot be empty")
        for language in split(self.translate_to):
            if language not in LANGUAGES:
                raise ValueError(f"{language} is not in the list of languages: {', '.join(LANGUAGES)}")
        between("sound_strictness", 0.3, 3)
        if self.clean_voice not in ("off", "music", "all"):
            raise ValueError("clean_voice must be off, music or all")
        for name in ("num_speakers", "min_speakers", "max_speakers"):
            between(name, 1, 50)
        if self.crop_fps > self.detect_fps:
            raise ValueError("crop_fps cannot be higher than detect_fps")
        if self.min_speakers and self.max_speakers and self.min_speakers > self.max_speakers:
            raise ValueError("min_speakers cannot be higher than max_speakers")
        parts = self.detector.split("+")
        if not parts or any(p not in DETECTORS for p in parts) or len(set(parts)) != len(parts):
            raise ValueError(f"detector must be {', '.join(DETECTORS)}, or several joined with +")
        if not (self.speech or self.sounds or self.faces or self.objects or self.read_text or self.describe):
            raise ValueError("Turn on at least one part of the analysis")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
