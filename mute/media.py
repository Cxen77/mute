"""Read the input video: 16 kHz mono mix plus a 25 fps copy on the same clock."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
FPS = 25
MAX_SIDE = 1280


def ffmpeg_exe() -> str:
    """The system ffmpeg if installed, otherwise the copy bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run_ffmpeg(args: list[str], problem: str) -> None:
    result = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise RuntimeError(f"{problem} ({lines[-1] if lines else 'ffmpeg failed'})")


def extract_audio(video: Path, out: Path) -> np.ndarray:
    # first_pts=0 pads the start when the audio stream begins later than the video,
    # and async=1 fills timestamp gaps, so sample n is always at n / 16000 s.
    _run_ffmpeg(["-i", str(video), "-map", "0:a:0", "-vn", "-af", "aresample=async=1:first_pts=0",
                 "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out)],
                "Could not read an audio track from this video")
    audio, rate = sf.read(out, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1:
        raise RuntimeError("Audio extraction did not give mono 16 kHz")
    if len(audio) < SAMPLE_RATE:
        raise RuntimeError("The clip is too short. Use at least 1 second of video with sound.")
    return audio


def make_25fps_video(video: Path, out: Path) -> None:
    """Constant 25 fps H.264 copy: frame n is the picture at n / 25 s.

    ffmpeg's fps filter picks frames by timestamp, never by counting, so 30 fps and
    variable-frame-rate input do not drift. The browser preview plays this file too.
    """
    scale = f"scale=w='if(gte(iw,ih),min({MAX_SIDE},iw),-2)':h='if(gte(iw,ih),-2,min({MAX_SIDE},ih))'"
    _run_ffmpeg(["-i", str(video), "-map", "0:v:0", "-an",
                 "-vf", f"fps={FPS}:start_time=0,{scale},crop=trunc(iw/2)*2:trunc(ih/2)*2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-g", str(FPS),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                "Could not read the picture from this video")


def slot_count(samples: int) -> int:
    """Number of 25 fps mouth frames for this much audio."""
    return max(1, int(samples * FPS / SAMPLE_RATE + 0.5))


def read_frames(video: Path, count: int):
    """Yield exactly `count` BGR frames; the last picture is held if the video ends early."""
    capture = cv2.VideoCapture(str(video))
    try:
        frame = None
        for _ in range(count):
            ok, new = capture.read()
            if ok:
                frame = new
            elif frame is None:
                raise RuntimeError("Could not decode any video frame")
            yield frame
    finally:
        capture.release()
