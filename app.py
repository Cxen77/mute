"""Mute: local web server. Run `python app.py`, then open http://127.0.0.1:8000

Everything stays on this computer. The server only listens on 127.0.0.1. Only when you press
"Invite someone" in live mode, ngrok makes one secret https link that opens the call page, and nothing else.
"""
from __future__ import annotations

import argparse
import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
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
import uvicorn

from mute import live, mix, pipeline
from mute.media import SAMPLE_RATE

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT / "workspace"
JOBS_DIR = WORKSPACE / "jobs"
VIDEO_TYPES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".mpg"}
FILES = re.compile(r"preview\.mp4|thumbnail\.jpg|mix\.wav|person[1-4]\.wav")

LOCAL_HOSTS = {"127.0.0.1", "localhost"}
CALL_PAGE = re.compile(r"/call/([\w-]+)")

app = FastAPI(title="Mute", docs_url=None, redoc_url=None, openapi_url=None)
worker = ThreadPoolExecutor(1)      # one video at a time
jobs: dict[str, dict] = {}
device = "auto"
port = 8000
live_running = threading.Lock()
live_socket: WebSocket | None = None      # the tab that is live now
share: dict = {"process": None, "url": None, "host": None, "token": None}   # the ngrok link, if any
call_sockets: dict[str, WebSocket | None] = {"host": None, "guest": None}


def host_name(headers) -> str:
    return (headers.get("host") or "").rsplit(":", 1)[0].lower()


def is_owner(headers) -> bool:
    """The person at this computer. Anything that came through ngrok carries X-Forwarded-For."""
    return host_name(headers) in LOCAL_HOSTS and "x-forwarded-for" not in headers


def is_guest_host(headers) -> bool:
    return bool(share["host"]) and host_name(headers) == share["host"]


def same_origin(headers) -> bool:
    origin, host = headers.get("origin"), headers.get("host")
    return origin in (f"http://{host}", f"https://{host}")


@app.middleware("http")
async def guard(request: Request, call_next):
    """Other websites must not be able to start jobs here, and the shared link opens only the call page."""
    if request.headers.get("origin") and not same_origin(request.headers):
        return JSONResponse({"detail": "Cross-site request refused"}, 403)
    if not is_owner(request.headers):
        page = CALL_PAGE.fullmatch(request.url.path)
        if not (is_guest_host(request.headers) and page and secrets.compare_digest(page[1], share["token"] or "")):
            return JSONResponse({"detail": "Not found"}, 404)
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
    if not is_owner(socket.headers) or socket.headers.get("origin") != f"http://{socket.headers.get('host')}":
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


# ---------- call: one guest opens the secret link, sees and hears the live result, and has own faders ----------
def start_tunnel() -> None:
    """Starts ngrok and waits for its https address."""
    exe = shutil.which("ngrok")
    if not exe:
        raise HTTPException(503, "ngrok is not installed. Install it (winget install ngrok.ngrok), "
                                 "sign in once with: ngrok config add-authtoken <your token>, then try again.")
    process = subprocess.Popen([exe, "http", f"127.0.0.1:{port}", "--log", "stdout", "--log-format", "json"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    found: dict = {}

    def read() -> None:
        for line in process.stdout:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("url", "").startswith("https://"):
                found["url"] = entry["url"]
            elif entry.get("lvl") in ("eror", "crit") and "error" not in found:
                found["error"] = entry.get("err") or entry.get("msg")

    threading.Thread(target=read, daemon=True).start()
    deadline = time.time() + 20
    while time.time() < deadline and "url" not in found and process.poll() is None:
        time.sleep(0.1)
    if "url" not in found:
        process.kill()
        detail = found.get("error") or "ngrok did not answer in time"
        raise HTTPException(502, f"The invite link could not be made: {detail}. If ngrok runs somewhere else already, close it.")
    share.update(process=process, url=found["url"], host=found["url"].split("//", 1)[1].lower(),
                 token=secrets.token_urlsafe(12))


def stop_tunnel() -> None:
    if share["process"] and share["process"].poll() is None:
        share["process"].kill()
    share.update(process=None, url=None, host=None, token=None)


atexit.register(stop_tunnel)


@app.post("/api/share")
def make_link():
    if not (share["process"] and share["process"].poll() is None):
        stop_tunnel()
        start_tunnel()
    return {"link": f"{share['url']}/call/{share['token']}", "token": share["token"]}


@app.delete("/api/share")
async def end_link():
    for role, other in list(call_sockets.items()):
        if other:
            call_sockets[role] = None
            try:
                await other.close()
            except RuntimeError:
                pass
    stop_tunnel()
    return {"ok": True}


@app.get("/call/{token}")
def call_page(token: str):
    if not share["token"] or not secrets.compare_digest(token, share["token"]):
        raise HTTPException(404, "This invite link has ended.")
    return FileResponse(ROOT / "static" / "call.html", headers={"Cache-Control": "no-cache"})


@app.websocket("/api/call/{token}")
async def call_relay(socket: WebSocket, token: str, role: str = "guest"):
    """Passes the WebRTC set-up messages between the host page and the guest page. The call itself is peer to peer."""
    allowed = is_owner(socket.headers) or is_guest_host(socket.headers)
    if (role not in call_sockets or (role == "host" and not is_owner(socket.headers)) or not allowed
            or not same_origin(socket.headers) or not share["token"] or not secrets.compare_digest(token, share["token"])):
        return await socket.close(1008)
    await socket.accept()
    other_role = "guest" if role == "host" else "host"
    old, call_sockets[role] = call_sockets[role], socket
    if old:                                   # a newer tab or a second guest replaces the old one
        try:
            await old.send_text(json.dumps({"type": "replaced"}))
            await old.close()
        except RuntimeError:
            pass

    async def tell(target: WebSocket | None, message: dict) -> None:
        if target:
            try:
                await target.send_text(json.dumps(message))
            except RuntimeError:
                pass

    await tell(socket, {"type": "peer", "present": call_sockets[other_role] is not None})
    await tell(call_sockets[other_role], {"type": "peer", "present": True})
    try:
        while True:
            text = await socket.receive_text()
            if len(text) > 200_000:
                continue
            await tell(call_sockets[other_role], json.loads(text))
    except (WebSocketDisconnect, RuntimeError, ValueError):
        pass
    finally:
        if call_sockets[role] is socket:
            call_sockets[role] = None
            await tell(call_sockets[other_role], {"type": "peer", "present": False})


def main() -> None:
    global device, port
    parser = argparse.ArgumentParser(description="Mute: a volume slider for every person in a video.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    device, port = args.device, args.port
    # Videos from earlier runs cannot be reached any more, and they are private: remove them.
    shutil.rmtree(JOBS_DIR, ignore_errors=True)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Mute is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
