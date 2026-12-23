"""E08: find the lip/sound offset of a recording. With the right offset the voices add up to the mix again.

Every offset from -8 to 8 frames (40 ms each) is scored on short windows; the true offset of these clips is 0.
Runs on its own:  python research/e08_sync.py clean|room|hidden
"""
import json
import sys

import numpy as np

from bench import CHECK, FRAME, RESULTS, TUNE, Bench

WINDOW, REACH, PLACES = 50, 8, 4
condition = sys.argv[1]
b = Bench(TUNE + CHECK, [condition])
step = b.separator.step
rows = {}


def loud_places(mix, frames):
    """The loudest windows that do not overlap, away from the ends."""
    power = np.convolve((mix[:frames * FRAME].reshape(frames, FRAME) ** 2).mean(1), np.ones(WINDOW), "valid")
    power = power[REACH:frames - WINDOW - REACH + 1].copy()
    places = []
    while len(places) < PLACES and power.max() > 0:
        s = int(power.argmax())
        places.append(s + REACH)
        power[max(0, s - WINDOW):s + WINDOW] = 0
    return places


for clip in b.clips:
    scores = np.zeros((PLACES, 2 * REACH + 1))
    for i, s in enumerate(loud_places(clip.mix, clip.mouths.shape[1])):
        x = clip.mix[s * FRAME:(s + WINDOW) * FRAME]
        for k in range(-REACH, REACH + 1):
            rest = x - step(np.repeat(x[None], len(clip.mouths), 0), clip.mouths[:, s + k:s + k + WINDOW]).sum(0)
            scores[i, k + REACH] = 10 * np.log10((x @ x) / (rest @ rest))
    rows[clip.key] = np.round(scores, 2).tolist()
    for places in (1, 2, 4):
        total = scores[:places].mean(0)
        best = int(total.argmax())
        margin = total[best] - max(v for i, v in enumerate(total) if abs(i - best) > 2)
        print(f"{clip.key if places == 1 else '':36s} {places} windows: offset {best - REACH:+d}, score {total[best]:4.1f} dB, "
              f"at 0 {total[REACH]:4.1f}, margin {margin:4.1f}")
(RESULTS / f"e08_sync_{condition}.json").write_text(json.dumps(
    {"unit": "mix/rest ratio in dB; one row per window, offsets -8..8 frames", "results": rows}, indent=1), "utf-8")