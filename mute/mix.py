"""Mixing math. static/index.html applies the same rules and the same soft clip while playing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KNEE = 0.8   # below this level the signal is untouched


@dataclass
class Strip:
    volume: float = 1.0   # 0.0 to 2.0
    solo: bool = False
    mute: bool = False


def gains(strips: list[Strip]) -> list[float]:
    any_solo = any(s.solo for s in strips)
    return [0.0 if s.mute or (any_solo and not s.solo) else min(max(s.volume, 0.0), 2.0) for s in strips]


def soft_clip(x: np.ndarray) -> np.ndarray:
    """Unchanged up to KNEE, then bends smoothly towards 1.0 and never passes it."""
    level = np.abs(x)
    bent = KNEE + (1 - KNEE) * np.tanh((level - KNEE) / (1 - KNEE))
    return np.where(level <= KNEE, x, np.sign(x) * bent).astype(np.float32)


def render(tracks: list[np.ndarray], strips: list[Strip]) -> np.ndarray:
    if len(tracks) != len(strips):
        raise ValueError("Need one strip per track")
    total = np.zeros(len(tracks[0]), np.float32)
    for track, gain in zip(tracks, gains(strips)):
        if gain:
            total += track * gain
    return soft_clip(total)
