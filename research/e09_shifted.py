"""E09: the finished offset search on clips whose picture was shifted on purpose (all nine clips).

Runs on its own:  python research/e09_shifted.py clean -5
"""
import json
import sys

import numpy as np

from bench import CHECK, RESULTS, TUNE, Bench
from mute.sync import find_offset

condition, late = sys.argv[1], int(sys.argv[2])
b = Bench(TUNE + CHECK, [condition])
found = {}
for clip in b.clips:
    frames = clip.mouths.shape[1]
    moved = clip.mouths[:, np.clip(np.arange(frames) - late, 0, frames - 1)]
    calls = []
    found[clip.name] = find_offset(b.separator.step, clip.mix, moved, progress=lambda f: calls.append(f))
    print(f"{condition:6s} picture {late:+d} frames, {clip.name:30s} found {found[clip.name]:+d} after {len(calls)} tests", flush=True)
(RESULTS / f"e09_shifted_{condition}_{late:+d}.json").write_text(json.dumps({"true offset": late, "found": found}, indent=1), "utf-8")