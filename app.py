"""Mute: local web server. Run `python app.py`, then open http://127.0.0.1:8000

Everything stays on this computer. The server only listens on 127.0.0.1.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import shutil
import threading
import time
import traceback
import uuid
import webbrowser

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
import numpy as np
from pydantic import BaseModel, Field
import soundfile as sf
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from mute import mix, pipeline
from mute.media import SAMPLE_RATE

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"
JOBS_DIR = WORKSPACE / "jobs"
VIDEO_TYPES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".mpg"}
FILES = re.compile(r"preview\.mp4|thumbnail\.jpg|mix\.wav|person[1-4]\.wav")

app = FastAPI(title="Mute", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
worker = ThreadPoolExecutor(1)      # one video at a time
jobs: dict[str, dict] = {}
device = "auto"


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Other websites open in the browser must not be able to start jobs here."""
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Cross-site request refused"}, 403)
    return await call_next(request)


def get_job(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "This video is no longer loaded. Please process it again.")
    return jobs[job_id]


def run_job(job: dict, video: Path) -> None:
    def report(stage: str, fraction: float, text: str) -> None:
        job.update(stage=stage, fraction=round(fraction, 3), text=text)

    job.update(state="running", started=time.time())
    try:
        job["result"] = pipeline.process(video, video.parent, device, report)
        job["state"] = "done"
    except Exception as exc:
        traceback.print_exc()
        job.update(state="failed", error=str(exc) or type(exc).__name__)
    finally:
        video.unlink(missing_ok=True)


@app.post("/api/jobs")
async def create_job(request: Request, filename: str):
    suffix = Path(filename).suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(400, f"Please choose a video file ({', '.join(sorted(VIDEO_TYPES))}).")
    job_id = uuid.uuid4().hex
    folder = JOBS_DIR / job_id
    folder.mkdir(parents=True)
    video = folder / f"input{suffix}"
    try:
        with open(video, "wb") as out:
            async for chunk in request.stream():
                out.write(chunk)
        if not video.stat().st_size:
            raise HTTPException(400, "The file is empty.")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    jobs[job_id] = {"id": job_id, "filename": Path(filename).name, "state": "queued", "stage": "models",
                    "fraction": 0, "text": "Waiting", "folder": folder}
    worker.submit(run_job, jobs[job_id], video)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = get_job(job_id)
    status = {k: v for k, v in job.items() if k not in ("folder", "started")}
    if job["state"] == "running":
        status["elapsed"] = round(time.time() - job["started"], 1)
    return status


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str, download: str | None = None):
    path = get_job(job_id)["folder"] / name
    if not FILES.fullmatch(name) or not path.is_file():
        raise HTTPException(404, "No such file")
    return FileResponse(path, filename=safe_name(download) + path.suffix if download else None)


def safe_name(text: str) -> str:
    return re.sub(r"[^\w\- ]+", "", text).strip()[:60] or "track"


class StripIn(BaseModel):
    volume: float = Field(ge=0, le=2)
    solo: bool
    mute: bool


@app.post("/api/jobs/{job_id}/export")
def export(job_id: str, strips: list[StripIn]):
    job = get_job(job_id)
    if job["state"] != "done" or len(strips) != len(job["result"]["people"]):
        raise HTTPException(400, "The mixer settings do not match this video.")
    tracks = [sf.read(job["folder"] / f"person{i}.wav", dtype="float32")[0] for i in range(1, len(strips) + 1)]
    final = mix.render(tracks, [mix.Strip(s.volume, s.solo, s.mute) for s in strips])
    buffer = io.BytesIO()
    sf.write(buffer, final, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return Response(buffer.getvalue(), media_type="audio/wav",
                    headers={"Content-Disposition": 'attachment; filename="mute-mix.wav"'})


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


def main() -> None:
    global device
    parser = argparse.ArgumentParser(description="Mute: a volume slider for every person in a video.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    device = args.device
    # Videos from earlier runs cannot be reached any more, and they are private: remove them.
    shutil.rmtree(JOBS_DIR, ignore_errors=True)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Mute is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
