"""Transcription, word timing and speakers, all through WhisperX."""

from __future__ import annotations

import gc
import importlib.util
import os
from typing import Any, Callable

import numpy as np

from .config import Settings

# pyannote reports usage to its makers unless told not to. Videos can be private, so it is off here.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "0")

Progress = Callable[[float], None]

SPEAKER_MODEL = "pyannote/speaker-diarization-community-1"
TOKEN_HELP = (
    "Finding the speakers needs a Hugging Face token. Accept the conditions at "
    f"https://huggingface.co/{SPEAKER_MODEL}, create a read token, "
    "and set it as HF_TOKEN. Or turn off speaker detection."
)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def free_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def check_ready(settings: Settings) -> None:
    """Fail before the long work starts, not after an hour."""
    if settings.speech and settings.diarize and not os.environ.get("HF_TOKEN"):
        raise RuntimeError(TOKEN_HELP)
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError('The transcript and the sounds need more packages: pip install -e ".[speech]"')
    if settings.speech and settings.diarize:
        check_access()


def check_access() -> None:
    """Ask Hugging Face whether this token may download the speaker model."""
    from huggingface_hub import auth_check
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        auth_check(SPEAKER_MODEL, token=os.environ["HF_TOKEN"])
    except RepositoryNotFoundError:  # also raised when the conditions are not accepted, or the token is wrong
        raise RuntimeError(f"Hugging Face refused this token. {TOKEN_HELP}") from None
    except Exception:  # no network just now: the model may already be on this computer
        pass


def transcribe(audio: np.ndarray, settings: Settings, progress: Progress) -> list[dict[str, Any]]:
    """Return what was said, in segments of a few seconds to half a minute."""
    import whisperx

    device = pick_device(settings.device)
    model = whisperx.load_model(
        settings.asr_model, device, language=settings.language,
        compute_type="float16" if device == "cuda" else "int8",
        asr_options={"hotwords": settings.names} if settings.names else None)
    batch = settings.batch_size
    while True:
        try:
            result = model.transcribe(audio, batch_size=batch, language=settings.language,
                                      progress_callback=lambda p: progress(p / 100))
            break
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or batch == 1:
                raise
            batch //= 2  # smaller batches need less GPU memory
            free_memory()
    del model
    free_memory()
    return [{"start": float(s["start"]), "end": float(s["end"]), "text": s["text"]} for s in result["segments"]]


def time_words(segments: list[dict[str, Any]], audio: np.ndarray, settings: Settings,
               progress: Progress) -> list[dict[str, Any]]:
    """Find when each word of the segments starts and ends."""
    import whisperx

    if not segments:
        return []
    device = pick_device(settings.device)
    aligner, metadata = whisperx.load_align_model(settings.language, device)
    aligned = whisperx.align(segments, aligner, metadata, audio, device,
                             progress_callback=lambda p: progress(p / 100))
    del aligner
    free_memory()
    return [
        {"start": float(s["start"]), "end": float(s["end"]), "text": s["text"],
         "words": [{"word": w["word"], **{k: float(w[k]) for k in ("start", "end") if k in w}} for w in s.get("words", [])]}
        for s in aligned["segments"]
    ]


def find_speakers(audio: np.ndarray, settings: Settings, progress: Progress) -> list[dict[str, Any]]:
    """Return who speaks when, over the whole recording. Entries may overlap."""
    from whisperx.diarize import DiarizationPipeline

    device = pick_device(settings.device)
    pipeline = DiarizationPipeline(SPEAKER_MODEL, token=os.environ.get("HF_TOKEN"), device=device)
    table = pipeline(audio, num_speakers=settings.num_speakers, min_speakers=settings.min_speakers,
                     max_speakers=settings.max_speakers, progress_callback=lambda p: progress(p / 100))
    del pipeline
    free_memory()
    return [{"start": float(r.start), "end": float(r.end), "speaker": str(r.speaker)}
            for r in table.itertuples()]
