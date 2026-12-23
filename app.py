"""Mute: local web server. Run `python app.py`, then open http://127.0.0.1:8000

Everything stays on this computer. The server only listens on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import asyncio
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

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
import numpy as np
from pydantic import BaseModel, Field
import soundfile as sf
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from mute import live, mix, pipeline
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
live_running = threading.Lock()
live_socket: WebSocket | None = None      # the tab that is live now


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
    if live_running.locked():
        raise HTTPException(409, "Live mode is running. Stop it first.")
    job_id, folder = new_folder()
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
    submit(job_id, video)
    return {"id": job_id}


def new_folder() -> tuple[str, Path]:
    job_id = uuid.uuid4().hex
    folder = JOBS_DIR / job_id
    folder.mkdir(parents=True)
    return job_id, folder


def submit(job_id: str, video: Path) -> None:
    jobs[job_id] = {"id": job_id, "state": "queued", "stage": "models", "fraction": 0, "text": "Waiting",
                    "folder": video.parent}
    worker.submit(run_job, jobs[job_id], video)


@app.websocket("/api/live")
async def live_mode(socket: WebSocket):
    """Browser sends blocks (see live.unpack_block) and finally "stop" or "keep"; results come back packed."""
    global live_socket
    if socket.headers.get("origin") != f"http://{socket.headers.get('host')}":
        return await socket.close(1008)
    await socket.accept()
    if any(j["state"] in ("queued", "running") for j in jobs.values()):
        await socket.send_bytes(live.pack({"error": "A video is still being processed. Try again when it is done."}))
        return await socket.close()
    if live_running.locked() and live_socket:     # the newest tab wins, so a forgotten one never blocks it
        try:
            await live_socket.send_bytes(live.pack({"error": "Live mode was started in another tab."}))
            await live_socket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
    if not await asyncio.to_thread(live_running.acquire, timeout=20):
        await socket.send_bytes(live.pack({"error": "The previous live session is still closing. Try again in a moment."}))
        return await socket.close()
    live_socket = socket
    loop, results = asyncio.get_running_loop(), asyncio.Queue()
    job_id, folder = new_folder()
    session, sender, keep = None, None, False

    async def send_results():
        while True:
            await socket.send_bytes(await results.get())

    def begin() -> live.LiveSession:
        pipeline.ensure_models()
        separator = pipeline.get_separator(device)
        if separator.device == "cpu":
            raise RuntimeError("Live mode needs an NVIDIA graphics card and the CUDA version of PyTorch (see README). "
                               "On the CPU, record a video and open it instead.")
        return live.LiveSession(separator, folder, lambda data: loop.call_soon_threadsafe(results.put_nowait, data))

    try:
        session = await asyncio.to_thread(begin)
        await socket.send_bytes(live.pack({"ready": True}))
        sender = asyncio.create_task(send_results())
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                session.add(*live.unpack_block(message["bytes"]))
            else:
                keep = message.get("text") == "keep"
                break
        sender.cancel()
        await asyncio.to_thread(session.close)
        if keep and session.count:
            video = await asyncio.to_thread(session.save_recording)
            submit(job_id, video)
            await socket.send_bytes(live.pack({"job": job_id}))
        await socket.close()
    except (WebSocketDisconnect, RuntimeError, ValueError) as exc:
        if sender is None or keep:
            try:
                await socket.send_bytes(live.pack({"error": str(exc)}))
                await socket.close()
            except (WebSocketDisconnect, RuntimeError):
                pass
    finally:
        if sender:
            sender.cancel()
        if session:
            await asyncio.to_thread(session.close)
            session.delete_raw()
        if job_id not in jobs:
            shutil.rmtree(folder, ignore_errors=True)
        live_running.release()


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
