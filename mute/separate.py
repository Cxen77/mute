"""FALCON wrapper: the same mix every time, one run per person with that person's mouth crops.

Long clips are cut into 10 second windows to bound memory use. Windows overlap by 2 seconds:
the start of a window has little past context, so there the previous window is kept, and the
two are joined with a short crossfade. In our tests 10 s windows separated better than the 2 s
windows of FALCON's live demo (about 10.6 dB against 7.5 dB) and ran faster.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

from .media import FPS, SAMPLE_RATE
from .models import ROOT, model_path

FRAME = SAMPLE_RATE // FPS   # 640 samples per mouth frame
WINDOW = 250                 # frames: 10 s
HOP = 200                    # frames: 8 s
GUARD = 2                    # frames at the window end that are not used: 80 ms
FADE = 320                   # samples: 20 ms


def window_starts(frames: int, window: int, hop: int) -> list[int]:
    if frames <= window:
        return [0]
    starts = list(range(0, frames - window, hop))
    return starts + [frames - window]


def join(pieces, starts: list[int], frames: int, window: int, guard: int) -> np.ndarray:
    """Later windows replace the earlier ones from the earlier window's guard point onwards."""
    out = np.zeros(frames * FRAME, np.float32)
    ramp = np.linspace(0, 1, FADE, dtype=np.float32)
    edge = 0
    for start, piece in zip(starts, pieces):
        begin = start * FRAME
        if edge == 0:
            out[begin:begin + len(piece)] = piece
        else:
            local = edge - begin
            out[edge:edge + FADE] = out[edge:edge + FADE] * (1 - ramp) + piece[local:local + FADE] * ramp
            out[edge + FADE:begin + len(piece)] = piece[local + FADE:]
        edge = (start + window - guard) * FRAME
    return out


class Separator:
    """Loads FALCON once and keeps it in memory. device: auto, cpu or cuda."""

    def __init__(self, device: str = "auto"):
        falcon = str(ROOT / "third_party" / "falcon")
        if falcon not in sys.path:
            sys.path.insert(0, falcon)
        # FALCON reads this when it loads; 6 threads was fastest on a 10-core laptop.
        os.environ.setdefault("FALCON_CPU_THREADS", str(max(1, min(6, (os.cpu_count() or 2) // 2))))
        from falcon_runtime import FalconRuntime
        self._runtime = FalconRuntime("small", checkpoint_path=Path(model_path("falcon.pt"))).load(device)
        self.device = self._runtime.device

    def step(self, sound: np.ndarray, mouths: np.ndarray) -> np.ndarray:
        """One FALCON pass. sound: (people, frames x 640) float32, mouths: (people, frames, 96, 96) uint8."""
        import torch
        lips = (mouths[:, None, :, 4:92, 4:92].astype(np.float32) / 255.0 - 0.421) / 0.165
        with torch.inference_mode():
            embedding = self._runtime.video_model(torch.from_numpy(lips).to(self.device))
            voices = self._runtime.audio_model(torch.from_numpy(sound).to(self.device), embedding)
            return voices[:, 0].float().cpu().numpy()

    def extract(self, mix: np.ndarray, mouth: np.ndarray, progress=lambda fraction: None,
                window: int = WINDOW, hop: int = HOP, guard: int = GUARD) -> np.ndarray:
        """Voice of the person whose mouth is given; same length as `mix`."""
        frames = len(mouth)
        needed = frames * FRAME
        audio = np.pad(mix, (0, max(0, needed - len(mix))))[:needed].astype(np.float32)
        starts = window_starts(frames, window, hop)
        pieces = []
        for done, start in enumerate(starts, 1):
            piece = self.step(audio[None, start * FRAME:(start + window) * FRAME], mouth[None, start:start + window])
            pieces.append(piece[0])
            progress(done / len(starts))
        voice = join(pieces, starts, frames, window, guard)
        if not np.isfinite(voice).all():
            raise RuntimeError("FALCON produced invalid audio")
        return np.pad(voice, (0, max(0, len(mix) - len(voice))))[:len(mix)]
