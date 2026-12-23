"""A vision-language model that describes the scenes, writes the chapters, translates, and answers questions.

It gets a few pictures and the facts the other steps found. Everything it writes is generated text and can be wrong.
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import cache
from pathlib import Path
from typing import Any, Callable

from .config import Settings

Message = tuple[str, list[Any]]  # text, pictures
Progress = Callable[[float], None]

NEEDS = {"2B": 5, "4B": 10, "8B": 18}  # GB of graphics memory, with room to work
RULES = ("Say only what can be seen or what is said below. Do not guess who people are, or their origin, religion or health. "
         "Give a person's title exactly as it is said or shown, never shortened: the director of a center is not the director "
         "of the whole organisation. Write in English.")


def clock(seconds: float) -> str:
    s = int(max(0, seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def missing(settings: Settings) -> str:
    """Why the model cannot run here, or nothing."""
    from .speech import pick_device

    try:
        device = pick_device(settings.device)
    except ImportError:  # PyTorch is not installed
        device = "cpu"
    if device != "cuda":
        return "Descriptions, translation and questions need a graphics card, so they were left out."
    size = next((gb for name, gb in NEEDS.items() if f"-{name}" in settings.language_model), 0)
    memory = _graphics_memory()
    if memory and memory < size:
        return (f"{settings.language_model.split('/')[-1]} needs about {size} GB of graphics memory and there are "
                f"{memory:.0f}, so descriptions and translation were left out. Choose a smaller model.")
    return ""


@cache
def _graphics_memory() -> float:
    """In GB, asked from the driver: asking PyTorch would make this process take a part of it."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        return int(out.stdout.split()[0]) * 1048576 / 1e9
    except (OSError, IndexError, ValueError):
        return 0.0


class Brain:
    def __init__(self, settings: Settings):
        import torch
        from transformers import AutoProcessor

        from .speech import pick_device

        self.torch, self.name = torch, settings.language_model
        self.device = pick_device(settings.device)
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.processor.tokenizer.padding_side = "left"
        native = self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
        self.type = torch.float32 if self.device == "cpu" else torch.bfloat16 if native else torch.float16
        self._load()

    def _load(self) -> None:
        from transformers import AutoModelForImageTextToText

        self.model = AutoModelForImageTextToText.from_pretrained(self.name, dtype=self.type).to(self.device).eval()

    def __call__(self, messages: list[Message], longest: int = 200) -> list[str]:
        """Answer several messages at once. The batch is halved when the graphics memory is full."""
        try:
            answers = self._answer(messages, longest)
        except self.torch.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(messages) < 2:
                raise
            half = len(messages) // 2
            return self(messages[:half], longest) + self(messages[half:], longest)
        if self.type == self.torch.float16 and any(broken(a) for a in answers):
            # Some numbers do not fit in 16-bit floats on older cards. bfloat16 is slower there, but safe.
            self.type = self.torch.bfloat16
            self.model = None
            self.torch.cuda.empty_cache()
            self._load()
            answers = self._answer(messages, longest)
        return answers

    def _answer(self, messages: list[Message], longest: int) -> list[str]:
        prompts, pictures = [], []
        for text, images in messages:
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
            prompts.append(self.processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True))
            pictures += images
        inputs = self.processor(text=prompts, images=pictures or None, padding=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=longest, do_sample=False)
        texts = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.strip() for t in texts]


def broken(answer: str) -> bool:
    return not answer or answer.count("!") > len(answer) / 2


def read_json(text: str) -> Any:
    """The first JSON value in an answer, also inside ```json, also when the end was cut off."""
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    body = text[start:]
    try:
        return json.JSONDecoder().raw_decode(body)[0]
    except ValueError:
        pass
    for end in (i for i in range(len(body), 0, -1) if body[i - 1] in "}\""):  # close what was cut
        for close in ("", "}", "]", "}]", "]}", "}]}"):
            try:
                return json.loads(body[:end] + close)
            except ValueError:
                continue
        if len(body) - end > 400:
            break
    return None


def _picture(path: Path) -> Any:
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


def _said(sentences: list[dict[str, Any]], start: float, end: float, most: int = 700) -> str:
    text = " ".join(f"{s.get('name') or s['speaker']}: {s['tagged']}" for s in sentences if s["end"] > start and s["start"] < end)
    return text if len(text) <= most else text[:most // 2] + " ... " + text[-most // 2:]


def describe(brain: Brain, scenes: list[dict[str, Any]], sentences: list[dict[str, Any]], pictures: Path,
             progress: Progress) -> list[dict[str, str]]:
    """A title, a description, a place, an action and a mood for each scene."""
    out: list[dict[str, str]] = []
    for i in range(0, len(scenes), 4):
        batch: list[Message] = []
        for scene in scenes[i:i + 4]:
            facts = [f"These pictures are from one scene of a video, from {clock(scene['start'])} to {clock(scene['end'])}, in order."]
            said = _said(sentences, scene["start"], scene["end"])
            if said:
                facts.append(f"What is said: {said}")
            if scene.get("text"):
                facts.append(f"Text on screen: {'; '.join(scene['text'][:8])}")
            facts.append('Answer with JSON only: {"title": "at most 6 words on what happens, without the words scene, video or speaker", "description": "1 or 2 sentences on what is seen and '
                         'what happens", "place": "a few words", "action": "a few words", "mood": "one word"}. ' + RULES)
            batch.append(("\n".join(facts), [_picture(pictures / p) for p in scene["pictures"] if (pictures / p).exists()]))
        for answer in brain(batch, 220):
            found = read_json(answer)
            found = found if isinstance(found, dict) else {"title": "", "description": answer[:400]}
            out.append({k: str(found.get(k) or "").strip()[:600] for k in ("title", "description", "place", "action", "mood")})
        progress(min(1, (i + 4) / len(scenes)))
    return out


def _outline(scenes: list[dict[str, Any]], full: bool) -> str:
    return "\n".join(f"{s['id']}. [{clock(s['start'])}] {s.get('title') or 'Scene'}" + (f": {s['description']}" if full else "")
                     for s in scenes)


def tell(brain: Brain, scenes: list[dict[str, Any]], sentences: list[dict[str, Any]], duration: float,
         progress: Progress) -> dict[str, Any]:
    """The summary, the chapters and the key moments of the whole video."""
    outline = _outline(scenes, len(scenes) <= 80)
    count = min(12, max(2, round(duration / 240) + 1, len(scenes) // 6))
    words = " ".join(f"{s.get('name') or s['speaker']}: {s['text']}" for s in sentences)
    words = words if len(words) < 9000 else " ... ".join(words[int(i * len(words) / 6):][:1500] for i in range(6))
    summary = brain([(f"These are the scenes of a video:\n{outline}\n\nWhat is said: {words}\n\nWrite a summary of the whole video in "
                      f"3 to 5 plain sentences and at most 100 words. Say what it is about; do not go through the scenes one by one. {RULES}",
                      [])], 260)[0]
    summary = whole(summary)
    progress(0.4)
    chapters: list[dict[str, Any]] = []
    if len(scenes) > 2:
        answer = read_json(brain([(
            f"These are the scenes of a video:\n{outline}\n\nDivide the video into at most {count} chapters. Answer with JSON only, a list "
            'in order: [{"scene": number of the first scene of the chapter, "title": "at most 7 words"}]. '
            "The first chapter starts at scene 1.", [])], 500)[0])
        last = 0
        for c in answer if isinstance(answer, list) else []:
            n = c.get("scene") if isinstance(c, dict) else None
            if isinstance(n, int) and last < n <= len(scenes) and str(c.get("title") or "").strip():
                chapters.append({"start": 0.0 if not chapters else scenes[n - 1]["start"], "title": str(c["title"]).strip()[:120]})
                last = n
    chapters = fewer(chapters, count, duration)
    progress(0.7)
    moments = []
    if len(scenes) > 3:
        answer = read_json(brain([(
            f"These are the scenes of a video:\n{outline}\n\nChoose the {min(6, max(3, len(scenes) // 5))} scenes that matter most. Answer with JSON "
            'only: [{"scene": number, "why": "at most 14 words"}].', [])], 400)[0])
        seen = set()
        for m in answer if isinstance(answer, list) else []:
            n = m.get("scene") if isinstance(m, dict) else None
            if isinstance(n, int) and 1 <= n <= len(scenes) and n not in seen:
                seen.add(n)
                moments.append({"scene": n, "start": scenes[n - 1]["start"], "end": scenes[n - 1]["end"], "why": str(m.get("why") or "").strip()[:200]})
    progress(1)
    return {"summary": summary, "chapters": chapters, "moments": sorted(moments, key=lambda m: m["start"])}


def whole(text: str) -> str:
    """Drop a last sentence that was cut off."""
    if re.search(r"[.!?…][\"'”’)]*$", text):
        return text
    ends = [m.end() for m in re.finditer(r"[.!?…][\"'”’)]*(?=\s)", text)]
    return text[:ends[-1]] if ends else text


def fewer(chapters: list[dict[str, Any]], most: int, duration: float) -> list[dict[str, Any]]:
    """The model often makes a chapter of every scene. The shortest ones become part of the chapter before."""
    chapters = list(chapters)
    while len(chapters) > most:
        ends = [c["start"] for c in chapters[1:]] + [duration]
        i = min(range(len(chapters)), key=lambda i: ends[i] - chapters[i]["start"])
        if i == 0:  # the first one takes in the second
            chapters.pop(1)
        else:
            chapters.pop(i)
    return chapters


def translate(brain: Brain, texts: list[str], language: str, progress: Progress, voices: list[str] | None = None) -> list[str]:
    """One translation for each text. A text the model skips is asked again alone.

    `voices` says for each text whether a man or a woman speaks: many languages change words with it.
    """
    voices = voices or [""] * len(texts)
    known = any(voices)
    out = [""] * len(texts)
    blocks = [list(range(i, min(i + 12, len(texts)))) for i in range(0, len(texts), 12)]

    def ask(block: list[int]) -> Message:
        lines = "\n".join(f"{n}. " + (f"({voices[i]}) " if voices[i] else "") + texts[i] for n, i in enumerate(block, 1))
        who = "The word in brackets says who speaks: use the right gender for that person, and leave the brackets out. " if known else ""
        return (f"Translate these lines of a conversation into {language}, for subtitles. Use natural spoken {language}. Keep the names. {who}"
                f"Answer only with the same numbers and the translations, one per line.\n\n{lines}", [])

    for b in range(0, len(blocks), 4):
        group = blocks[b:b + 4]
        longest = min(2000, 60 + 3 * max(sum(len(texts[i].split()) for i in block) for block in group) + 12 * 8)
        for block, answer in zip(group, brain([ask(x) for x in group], longest), strict=True):
            for number, line in re.findall(r"^\s*(\d+)\s*[.)\-:]\s*(.+?)\s*$", answer, re.M):
                if 1 <= int(number) <= len(block):
                    out[block[int(number) - 1]] = re.sub(r"^\([^)]{2,12}\)\s*", "", line) if known else line
        progress(min(1, (b + 4) / len(blocks)))
    for i, text in enumerate(out):
        if not text:
            answer = brain([(f"Translate into {language}. Answer only with the translation.\n\n{texts[i]}", [])],
                            min(600, 40 + 5 * len(texts[i].split())))[0]
            out[i] = answer.splitlines()[0].strip() if answer else ""
    return out


_COMMON = set("a an and are as at be but by did do does for from had has have he her him his how i in is it its me my of on or our she so "
              "that the their them there they this to us was we were what when where which who why will with you your video scene".split())


def _terms(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"\w+", text.lower()) if w not in _COMMON and len(w) > 1}


def answer(brain: Brain, question: str, result: dict[str, Any], folder: Path, now: float | None = None) -> str:
    """Answer from what was found in the video. With `now`, the picture at that moment is shown to the model too."""
    wanted = _terms(question)
    scenes, sentences = result.get("scenes") or [], result["sentences"]
    rows = []
    for s in scenes:
        facts = f"{s.get('title', '')} {s.get('description', '')} {' '.join(s.get('objects', []))} {' '.join(s.get('text', []))}"
        rows.append((s["start"], len(wanted & _terms(facts)),
                     f"[{clock(s['start'])}] Scene: {s.get('title') or ''}. {s.get('description') or ''} Objects: {', '.join(s.get('objects', [])[:8])}"))
    for s in sentences:
        rows.append((s["start"], len(wanted & _terms(s["text"])) * 1.2, f"[{clock(s['start'])}] {s.get('name') or s['speaker']}: {s['tagged']}"))
    near = [r for r in rows if now is not None and abs(r[0] - now) < 20]
    best = sorted(rows, key=lambda r: -r[1])[:40] if len(rows) > 40 else rows
    chosen = "\n".join(dict.fromkeys(r[2] for r in sorted(best + near, key=lambda r: r[0])))[:12000]
    images = []
    if now is not None and scenes:
        scene = max((s for s in scenes if s["start"] <= now + 0.01), key=lambda s: s["start"], default=scenes[0])
        images = [_picture(folder / "scenes" / p) for p in _closest(scene["pictures"], now) if (folder / "scenes" / p).exists()]
    about = "\n".join(filter(None, [
        f"Title: {result['title']}", f"Summary: {result['summary']}" if result.get("summary") else "",
        "Chapters: " + "; ".join(f"[{clock(c['start'])}] {c['title']}" for c in result["chapters"]) if result.get("chapters") else "",
        "People: " + "; ".join(filter(None, (p.get("name") and f"{p['name']} {p.get('role') or ''}".strip() for p in result.get("faces_of", []))))]))
    here = f"The person is watching at {clock(now)}; the picture shows that scene.\n" if now is not None else ""
    return brain([(f"You answer questions about a video.\n{about}\n\nWhat was found in it:\n{chosen}\n\n{here}Question: {question}\n\n"
                   "Answer in at most 5 sentences, only from the information above and the picture. Give the time of what you use as "
                   "[m:ss]. If the answer is not there, say so. Do not guess who people are from their face.", images)], 300)[0]


def _closest(names: list[str], now: float) -> list[str]:
    def when(name: str) -> float:
        h, m, s, ms = (int(x) for x in re.findall(r"\d+", name)[:4])
        return h * 3600 + m * 60 + s + ms / 1000

    return sorted(names, key=lambda n: abs(when(n) - now))[:1]
