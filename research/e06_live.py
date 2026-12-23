"""E06: the same idea in live mode's 2 s windows (one step every 0.4 s, 80 ms guard), first 12 s of each tuning clip.

feedback: no second pass; the input is cleaned with the voices already returned by earlier steps, and only the
newest part of the window, which no step has seen yet, stays untouched.
Runs on its own:  python research/e06_live.py
"""
import json
import time

import numpy as np
import torch

from bench import FRAME, RESULTS, TUNE, Bench, join, share_rest, si_sdr

WINDOW, HOP, GUARD = 50, 10, 2
b = Bench(TUNE, ["clean"])
runtime = b.separator._runtime
rows, times = {}, {}


def run(lips, sound, half=False):
    with torch.autocast("cuda", torch.float16, enabled=half):
        return runtime.audio_model(torch.from_numpy(sound.astype(np.float32)).to(runtime.device), lips)[:, 0].float().cpu().numpy()


def timed(name, *args):
    began = time.perf_counter()
    out = run(*args)
    times.setdefault(name, []).append((time.perf_counter() - began) * 1000)
    return out


for clip in b.clips:
    people, frames = len(clip.mouths), min(clip.mouths.shape[1], 300)
    starts = list(range(0, frames - WINDOW + 1, HOP))
    size = (starts[-1] + WINDOW) * FRAME
    pieces = {}
    said = np.zeros((people, size + WINDOW * FRAME), np.float32)    # what live mode has returned so far
    known = 0
    keep = lambda name, voices: pieces.setdefault(name, []).append(voices)
    others = lambda v: v.sum(0) - v
    with torch.inference_mode():
        for s in starts:
            x = clip.mix[s * FRAME:(s + WINDOW) * FRAME]
            crops = (torch.from_numpy(clip.mouths[:, None, s:s + WINDOW, 4:92, 4:92].astype(np.float32)) / 255 - 0.421) / 0.165
            lips = runtime.video_model(crops.to(runtime.device))
            mix = np.repeat(x[None], people, 0)
            one = timed("full precision", lips, mix)
            half = timed("half precision", lips, mix, True)
            two = run(lips, mix - 0.5 * others(one))
            past = said[:, s * FRAME:(s + WINDOW) * FRAME].copy()
            back = run(lips, mix - 0.5 * others(past))
            keep("one pass (before)", one)
            keep("one pass, half precision", half)
            keep("one pass + half shared", share_rest(x, one, 1, 0.5))
            keep("second pass + half shared", share_rest(x, two, 1, 0.5))
            keep("feedback", back)
            keep("feedback + half shared", share_rest(x, back, 1, 0.5))
            end = (s + WINDOW - GUARD) * FRAME
            said[:, known:end] = pieces["feedback + half shared"][-1][:, known - s * FRAME:end - s * FRAME]
            known = end
    for name, list_ in pieces.items():
        voices = [join([v[p] for v in list_], starts, starts[-1] + WINDOW, WINDOW, GUARD) for p in range(people)]
        rows.setdefault(name, {})[clip.key] = [round(si_sdr(v, c[:size]) - si_sdr(clip.mix[:size], c[:size]), 3)
                                               for v, c in zip(voices, clip.clean)]
for name, row in rows.items():
    v = [np.mean(r) for r in row.values()]
    print(f"{name:28s}" + " ".join(f"{x:5.1f}" for x in v) + f" = {np.mean(v):5.2f}")
print({k: f"{np.median(v):.0f} ms" for k, v in times.items()})
(RESULTS / "e06_live.json").write_text(json.dumps({"unit": "SI-SDR improvement in dB per voice", "results": rows,
    "median_ms": {k: round(float(np.median(v))) for k, v in times.items()}}, indent=1), "utf-8")