"""FALCON wrapper: the same mix every time, one run per person with that person's mouth crops.

The runs then help each other (measured in RESEARCH.md):
1. Second pass. FALCON runs again for each person, with half of the other people's first results
   taken out of the mix, so there is less to separate.
2. Sharing. What the voices together still miss from the mix is half handed back, at every moment
   and pitch, to the voices that are strongest there.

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
REMOVE = 0.5                 # part of the other voices taken out before the second pass
SHARE = 0.5                  # part of the missing sound that is handed back
FFT, FFT_HOP = 512, 128
SHARE_BLOCK = 30 * SAMPLE_RATE // FFT_HOP * FFT_HOP      # long recordings are shared in pieces, to bound memory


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


def without_others(mix: np.ndarray, voices: np.ndarray) -> np.ndarray:
    """Second-pass input for each person: the mix minus part of the other voices."""
    return mix - REMOVE * (voices.sum(axis=0) - voices)


def share_rest(mix: np.ndarray, voices: np.ndarray) -> np.ndarray:
    """Give SHARE of (mix - sum of voices) back to the voices, by their strength at each time and frequency.

    With one person the rest is by definition not that person, so nothing is handed back.
    """
    if len(voices) < 2:
        return voices
    import torch
    window = torch.hann_window(FFT)
    out = np.empty_like(voices)
    margin = 8 * FFT_HOP                      # wider than one FFT window, so the cuts leave no trace
    for start in range(0, len(mix), SHARE_BLOCK):
        stop = min(start + SHARE_BLOCK, len(mix))
        a, b = max(0, start - margin), min(len(mix), stop + margin)
        if b - a <= FFT // 2:                 # shorter than 16 ms
            return voices
        v = torch.stft(torch.from_numpy(voices[:, a:b]), FFT, FFT_HOP, window=window, return_complex=True)
        x = torch.stft(torch.from_numpy(mix[a:b]), FFT, FFT_HOP, window=window, return_complex=True)
        strength = v.abs() + 1e-8
        v = v + SHARE * strength / strength.sum(0) * (x - v.sum(0))
        out[:, start:stop] = torch.istft(v, FFT, FFT_HOP, window=window, length=b - a)[:, start - a:stop - a].numpy()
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

    def lips(self, mouths: np.ndarray):
        """What FALCON reads from the mouths: (people, frames, 96, 96) uint8 -> tensor, reused by later passes."""
        import torch
        crops = (mouths[:, None, :, 4:92, 4:92].astype(np.float32) / 255.0 - 0.421) / 0.165
        with torch.inference_mode():
            return self._runtime.video_model(torch.from_numpy(crops).to(self.device))

    def voices(self, sound: np.ndarray, lips) -> np.ndarray:
        """One FALCON pass over (people, frames x 640) float32 sound."""
        import torch
        with torch.inference_mode():
            return self._runtime.audio_model(torch.from_numpy(sound).to(self.device), lips)[:, 0].float().cpu().numpy()

    def step(self, sound: np.ndarray, mouths: np.ndarray) -> np.ndarray:
        return self.voices(sound, self.lips(mouths))

    def separate(self, mix: np.ndarray, mouths: list[np.ndarray],
                 progress=lambda person, again, fraction: None) -> np.ndarray:
        """Everybody's voice, (people, samples), same length as `mix`.

        progress(person, again, fraction): person counts from 1, again is True in the second pass.
        """
        frames = len(mouths[0])
        needed = frames * FRAME
        audio = np.pad(mix, (0, max(0, needed - len(mix))))[:needed].astype(np.float32)
        starts = window_starts(frames, WINDOW, HOP)
        lips = {}

        def run(person: int, sound: np.ndarray, again: bool) -> np.ndarray:
            pieces = []
            for start in starts:
                if (person, start) not in lips:
                    lips[person, start] = self.lips(mouths[person][None, start:start + WINDOW])
                pieces.append(self.voices(sound[None, start * FRAME:(start + WINDOW) * FRAME], lips[person, start])[0])
                progress(person + 1, again, len(pieces) / len(starts))
            return join(pieces, starts, frames, WINDOW, GUARD)

        voices = np.stack([run(p, audio, False) for p in range(len(mouths))])
        if len(mouths) > 1:
            voices = np.stack([run(p, sound, True) for p, sound in enumerate(without_others(audio, voices))])
            voices = share_rest(audio, voices)
        if not np.isfinite(voices).all():
            raise RuntimeError("FALCON produced invalid audio")
        return np.pad(voices, ((0, 0), (0, max(0, len(mix) - needed))))[:, :len(mix)]
