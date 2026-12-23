"""The web interface: upload a video, follow its progress, open the results.

It has no accounts. Keep it on your own computer or inside Colab.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import brain
from .config import Settings
from .export import WEB, pack
from .pipeline import STEPS, fingerprint, planned_steps
from .models import CODES, LANGUAGES, MODELS
from .worker import Assistant, Worker

VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".ts", ".wmv", ".flv"}
ID = re.compile(r"^[0-9a-f]{32}$")


class Jobs:
    """Jobs live on disk, one folder each, and run one at a time."""

    def __init__(self, folder: Path, cache: Path, copies: Path | None = None):
        self.cache = cache
        self.copies = copies  # where finished results are also saved, for example on Google Drive
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.queue: queue.Queue[str] = queue.Queue()
        self.worker: Worker | None = None
        self.assistant: Assistant | None = None
        self._sweep()
        for path in folder.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if job["state"] in ("waiting", "running"):
                job.update(state="stopped", message="The server closed. Continue to go on from here.")
            self.jobs[job["id"]] = job
        threading.Thread(target=self._work, daemon=True).start()

    def _sweep(self) -> None:
        """Remove uploads that were never finished."""
        for path in self.folder.iterdir():
            if path.is_dir() and ID.match(path.name) and all(p.name.startswith("input.") for p in path.iterdir()):
                shutil.rmtree(path)

    def save(self, job: dict[str, Any]) -> None:
        path = self.folder / job["id"] / "job.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        part.replace(path)

    def get(self, job_id: str) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This video is not here any more")
        return job

    def add(self, job_id: str, name: str, video: Path, settings: Settings) -> dict[str, Any]:
        with self.lock:
            job = {"id": job_id, "name": name, "video": str(video), "settings": settings.to_dict(),
                   "steps": planned_steps(settings), "state": "waiting", "progress": {},
                   "message": "", "created": time.time()}
            self.jobs[job_id] = job
            self.save(job)
            self.queue.put(job_id)
            return job

    def _work(self) -> None:
        while True:
            job = self.jobs.get(self.queue.get())
            if job is not None:
                self._run(job)

    def _run(self, job: dict[str, Any]) -> None:
        with self.lock:
            if job["state"] != "waiting":
                return
            if self.assistant:  # both would not fit on the graphics card
                self.assistant.close()
                self.assistant = None
            job.update(state="running", message="", progress={})
            self.save(job)
            self.worker = Worker(Path(job["video"]), self.folder / job["id"] / "result", job["settings"],
                                 Path(job["name"]).stem, self.cache)

        def report(step: str, fraction: float) -> None:
            job["progress"] = {**job["progress"], step: round(fraction, 4)}

        state, message = self.worker.follow(report)
        with self.lock:
            self.worker = None
            job.update(state=state, message=message)
            if job["id"] in self.jobs:
                self.save(job)
        if state == "done" and self.copies:
            self._copy(job)

    def _copy(self, job: dict[str, Any]) -> None:
        """Save the finished result a second time, where it stays when this computer is gone."""
        target = self.copies / f"{Path(job['name']).stem} breakdown.zip"
        job["message"] = "Saving a copy. Wait before you close."
        try:
            pack(self.folder / job["id"] / "result", target)
            job["message"] = f"Also saved as {target.name} in {self.copies}"
        except OSError as error:
            job["message"] = f"The copy could not be saved in {self.copies}: {error.strerror or error}. Use Download all."
        with self.lock:
            if job["id"] in self.jobs:
                self.save(job)

    def forget(self, job: dict[str, Any]) -> None:
        """Delete a video, its results, and what the cache knows about it."""
        video = Path(job["video"])
        if video.is_file() and not any(j["video"] == job["video"] for j in self.jobs.values() if j is not job):
            shutil.rmtree(self.cache / fingerprint(video), ignore_errors=True)
        shutil.rmtree(self.folder / job["id"])
        del self.jobs[job["id"]]


def create_app(data: Path, videos: Path | None = None, cache: Path | None = None, copies: Path | None = None) -> FastAPI:
    data = Path(data).resolve()
    videos = Path(videos).resolve() if videos else None
    jobs = Jobs(data, Path(cache).resolve() if cache else data / "cache", Path(copies).resolve() if copies else None)
    app = FastAPI(title="Video breakdown", docs_url=None, redoc_url=None, openapi_url=None)

    def folder_of(job_id: str) -> Path:
        if not ID.match(job_id):
            raise HTTPException(404, "Unknown video")
        return data / job_id

    def video_type(name: str) -> str:
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_TYPES:
            raise HTTPException(400, f"{suffix or 'This file'} is not a video type this tool reads")
        return suffix

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        page = (WEB / "upload.html").read_text(encoding="utf-8")
        return page.replace("/*THEME*/", (WEB / "theme.css").read_text(encoding="utf-8"))

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        listed = []
        if videos and videos.is_dir():
            listed = sorted(p.name for p in videos.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_TYPES)
        return {"settings": Settings().to_dict(), "steps": STEPS, "videos": listed,
                "token": bool(os.environ.get("HF_TOKEN")), "types": sorted(VIDEO_TYPES), "models": MODELS, "languages": [x for x in LANGUAGES if x != CODES.get(Settings().language)],
                "no_language_model": brain.missing(Settings()).replace("so they were", "so they will be").replace("translation were", "translation will be")}

    @app.post("/api/uploads")
    async def start_upload(request: Request) -> dict[str, str]:
        body = await request.json()
        suffix = video_type(str(body.get("name", "")))
        if int(body.get("size", 0)) > shutil.disk_usage(data).free * 0.45:
            raise HTTPException(400, "There is not enough free disk space for this video")
        job_id = uuid.uuid4().hex
        (data / job_id).mkdir()
        (data / job_id / f"input{suffix}").touch()
        return {"id": job_id}

    @app.put("/api/uploads/{job_id}")
    async def upload_part(job_id: str, offset: int, request: Request) -> dict[str, int]:
        """Add a piece. A piece sent twice after a lost connection is simply rewritten."""
        if job_id in jobs.jobs:
            raise HTTPException(409, "This upload is already finished")
        path = next(folder_of(job_id).glob("input.*"), None)
        if path is None:
            raise HTTPException(404, "Unknown upload")
        if not 0 <= offset <= path.stat().st_size:
            raise HTTPException(409, "A piece of the upload is missing")
        piece = await request.body()

        def write() -> int:
            with path.open("r+b") as file:
                file.seek(offset)
                file.write(piece)
                file.truncate()
                return file.tell()

        return {"received": await run_in_threadpool(write)}

    @app.post("/api/jobs")
    async def start_job(request: Request) -> dict[str, Any]:
        body = await request.json()
        try:
            settings = Settings.from_dict(body.get("settings", {}))
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        if body.get("upload"):
            job_id = str(body["upload"])
            video = next(folder_of(job_id).glob("input.*"), None)
            if video is None or job_id in jobs.jobs:
                raise HTTPException(404, "Unknown upload")
            if video.stat().st_size != int(body.get("size", -1)):
                raise HTTPException(409, "The upload is not complete")
            name = Path(str(body.get("name") or "video")).name
        else:
            name = str(body.get("video", ""))
            if not videos or name != Path(name).name or not (videos / name).is_file():
                raise HTTPException(404, "This video is not in the videos folder")
            video_type(name)
            video, job_id = videos / name, uuid.uuid4().hex
            (data / job_id).mkdir()
        return jobs.add(job_id, name, video, settings)

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return sorted(list(jobs.jobs.values()), key=lambda j: j["created"], reverse=True)

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: str) -> dict[str, Any]:
        with jobs.lock:
            job = jobs.get(job_id)
            if job["state"] == "waiting":
                job.update(state="stopped", message="")
                jobs.save(job)
            elif job["state"] == "running" and jobs.worker:
                jobs.worker.stop()
                job["message"] = "Stopping"
            return job

    @app.post("/api/jobs/{job_id}/continue")
    async def continue_job(job_id: str, request: Request) -> dict[str, Any]:
        """Go on with a stopped run, or run again with other settings. Finished steps are reused."""
        chosen = (await request.json()).get("settings")
        try:
            settings = Settings.from_dict(chosen) if chosen is not None else None
        except ValueError as error:
            raise HTTPException(400, str(error)) from None
        with jobs.lock:
            job = jobs.get(job_id)
            if job["state"] in ("stopped", "failed") or (settings and job["state"] == "done"):
                if settings:
                    job.update(settings=settings.to_dict(), steps=planned_steps(settings))
                job.update(state="waiting", message="")
                jobs.save(job)
                jobs.queue.put(job_id)
            return job

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, bool]:
        with jobs.lock:
            job = jobs.get(job_id)
            if job["state"] == "running":
                raise HTTPException(409, "Stop the analysis first")
            jobs.forget(job)
        return {"deleted": True}

    @app.get("/api/jobs/{job_id}/zip")
    def download_all(job_id: str) -> FileResponse:
        """The page, the video, the CSV files and the crops, ready to open on another computer."""
        job = jobs.get(job_id)
        if job["state"] != "done":
            raise HTTPException(409, "The analysis is not finished")
        target = pack(folder_of(job_id) / "result", folder_of(job_id) / "result.zip")
        return FileResponse(target, filename=f"{Path(job['name']).stem} breakdown.zip")

    @app.get("/api/jobs/{job_id}/assistant")
    def assistant(job_id: str) -> dict[str, Any]:
        """Can questions be answered now?"""
        settings = Settings.from_dict(jobs.get(job_id)["settings"])
        reason = brain.missing(settings).replace("so they were left out", "and there is none here").replace(
            ", so descriptions and translation were left out", "")
        if not reason and jobs.worker:
            reason = "Another video is being analysed. Questions work again when it is done."
        return {"ready": not reason, "reason": reason}

    @app.post("/api/jobs/{job_id}/ask")
    async def ask(job_id: str, request: Request) -> dict[str, str]:
        body = await request.json()
        question, now = str(body.get("question", "")).strip()[:1000], body.get("now")
        job = jobs.get(job_id)
        if not question:
            raise HTTPException(400, "Write a question first")
        if now is not None and not isinstance(now, (int, float)):
            raise HTTPException(400, "The moment must be a number of seconds")
        state = assistant(job_id)
        if not state["ready"]:
            raise HTTPException(409, state["reason"])
        with jobs.lock:
            helper = jobs.assistant
            if helper is None or not helper.process.is_alive() or helper.model != job["settings"]["language_model"]:
                if helper:
                    helper.close()
                helper = jobs.assistant = Assistant(job["settings"])
        try:
            return {"answer": await run_in_threadpool(helper.ask, question, folder_of(job_id) / "result", now)}
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from None

    @app.get("/api/jobs/{job_id}/corrections")
    def read_corrections(job_id: str) -> dict[str, Any]:
        jobs.get(job_id)
        path = folder_of(job_id) / "result" / "corrections.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    @app.put("/api/jobs/{job_id}/corrections")
    async def save_corrections(job_id: str, request: Request) -> dict[str, bool]:
        """What the person corrected in the player. It is kept beside the results and goes into the zip."""
        job = jobs.get(job_id)
        body = await request.body()
        if len(body) > 20_000_000:
            raise HTTPException(413, "Too large")
        try:
            value = json.loads(body)
        except ValueError:
            value = None
        if not isinstance(value, dict) or not isinstance(value.get("lines"), dict):
            raise HTTPException(400, "These are not corrections")
        path = folder_of(job_id) / "result" / "corrections.json"
        part = path.with_suffix(".part")
        part.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        part.replace(path)
        if jobs.copies:  # beside the zip, for "Load corrections" in the player
            try:
                jobs.copies.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, jobs.copies / f"{Path(job['name']).stem} corrections.json")
            except OSError:
                pass  # the corrections themselves are saved
        return {"saved": True}

    app.mount("/files", StaticFiles(directory=data), name="files")
    return app
