"""Find out how many frames the picture is late (or early) compared with the sound.

FALCON only works when lips and sound agree within about 40 ms, and cameras and meeting apps are
often further off. No clean voice is needed to measure it: with the right offset the separated
voices add up to the mix again, with a wrong one they do not.
"""
from __future__ import annotations

from collections import deque
import time

import numpy as np

FRAME = 640
MAX_OFFSET = 8            # frames: +-320 ms
REST_SECONDS = 60         # pause between checks once the offset is certain
QUIET = 0.004             # RMS below this is not speech
GOOD = 7.0                # dB: voices that add up this well can only come from matching lips


def window_at(offset: int, length: int, window: int) -> tuple[int, int]:
    """Newest usable (sound start, mouth start) in a history of `length` frames.

    offset > 0: the picture is late, so sound at frame a belongs to the mouth at frame a + offset.
    """
    sound = length - max(0, offset) - window
    return sound, sound + offset


def loud_places(mix: np.ndarray, frames: int, window: int, count: int) -> list[int]:
    """Start frames of the loudest windows that do not overlap, away from the ends."""
    power = np.convolve((mix[:frames * FRAME].reshape(frames, FRAME) ** 2).mean(axis=1), np.ones(window), "valid")
    power = power[MAX_OFFSET:frames - window - MAX_OFFSET + 1].copy()
    places = []
    while len(places) < count and power.size and power.max() > window * QUIET ** 2:
        start = int(power.argmax())
        places.append(start + MAX_OFFSET)
        power[max(0, start - window + 1):start + window] = 0
    return places


def find_offset(step, mix: np.ndarray, mouths: np.ndarray, places: int = 4, window: int = 50,
                progress=lambda fraction: None) -> int:
    """How many frames the picture of a recording is late; 0 unless another offset is clearly better.

    mouths: (people, frames, 96, 96). step: Separator.step.
    """
    frames = min(mouths.shape[1], len(mix) // FRAME)
    starts = loud_places(mix, frames, window, places)
    if len(mouths) < 2 or not starts:
        return 0
    scores: dict[int, float] = {}

    def test(k: int) -> float:
        if k not in scores:
            each = []
            for s in starts:
                sound = mix[s * FRAME:(s + window) * FRAME].astype(np.float32)
                voices = step(np.repeat(sound[None], len(mouths), 0), mouths[:, s + k:s + k + window])
                rest = sound - voices.sum(axis=0)
                each.append(10 * np.log10((sound @ sound + 1e-9) / (rest @ rest + 1e-9)))
            scores[k] = float(np.mean(each))
            progress(min(1, len(scores) / (MAX_OFFSET + 3)))
        return scores[k]

    if test(0) >= GOOD:
        return 0
    for k in range(-MAX_OFFSET, MAX_OFFSET + 1, 2):
        test(k)
    best = max(scores, key=scores.get)
    for k in (best - 1, best + 1):
        if abs(k) <= MAX_OFFSET:
            test(k)
    best = max(scores, key=scores.get)
    margin = scores[best] - max(v for k, v in scores.items() if abs(k - best) > 2)
    return best if margin > 1.5 and scores[best] - scores[0] > 2.5 else 0


def shift(mouths: np.ndarray, offset: int) -> np.ndarray:
    """Mouth crops on the clock of the sound; the first or last picture is repeated at the end that has none."""
    frames = mouths.shape[1]
    return mouths[:, np.clip(np.arange(frames) + offset, 0, frames - 1)] if offset else mouths


class SyncFinder:
    """Tests one offset per call, so the search fits between the live steps."""

    def __init__(self, window: int):
        self.window = window
        self.offset = 0
        self.certain = False
        self._order = sorted(range(-MAX_OFFSET, MAX_OFFSET + 1), key=lambda k: (k % 2, abs(k)))
        self._history: deque[dict[int, float]] = deque(maxlen=4)
        self._snapshot: tuple[np.ndarray, np.ndarray] | None = None
        self._scores: dict[int, float] = {}
        self._rest_until = 0.0

    @property
    def resting(self) -> bool:
        return time.monotonic() < self._rest_until

    def run_one(self, step, sound: np.ndarray, mouths: np.ndarray) -> None:
        """sound: whole history, mouths: (people, history, 96, 96). step: Separator.step."""
        if self._snapshot is None:
            if self.resting or np.sqrt(np.mean(sound ** 2)) < QUIET:
                return
            self._snapshot, self._scores = (sound, mouths), {}
        sound, mouths = self._snapshot
        k = self._order[len(self._scores)]
        a, m = window_at(k, mouths.shape[1], self.window)
        # Every offset is judged on the same stretch of sound.
        a_fixed = mouths.shape[1] - MAX_OFFSET - self.window
        m += a_fixed - a
        mix = sound[a_fixed * FRAME:(a_fixed + self.window) * FRAME]
        voices = step(np.repeat(mix[None], len(mouths), 0), mouths[:, m:m + self.window])
        rest = mix - voices.sum(axis=0)
        self._scores[k] = float(min(15, 10 * np.log10((mix @ mix + 1e-9) / (rest @ rest + 1e-9))))
        if len(self._scores) == MAX_OFFSET + 1 and not self.certain:
            self._decide(early=True)              # every second offset is tested: maybe that is clear enough
        if len(self._scores) == len(self._order):
            self._history.append(self._scores)
            self._snapshot = None
            self._decide()

    def _decide(self, early: bool = False) -> None:
        rounds = [*self._history, self._scores] if early else self._history
        total = {k: float(np.mean([r[k] for r in rounds])) for k in self._scores}
        best = max(total, key=total.get)
        margin = total[best] - max(v for k, v in total.items() if abs(k - best) > 2)
        if margin < (3 if len(rounds) == 1 else 1.5):
            return
        if early:
            self.offset = best                    # good enough to start with, the full round refines it
            return
        if not self.certain or total[best] > total[self.offset] + 0.5:
            self.offset = best
        self.certain = True
        if len(self._history) == self._history.maxlen:
            self._rest_until = time.monotonic() + REST_SECONDS
