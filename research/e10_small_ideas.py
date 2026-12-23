"""E10: cheap ideas around the network that did not turn out to matter. One change at a time, on top of one pass."""
from dataclasses import replace

import numpy as np

from bench import Bench

b = Bench()
base = b.model("base")
first = b.measure("one pass", base)
everybody = lambda c: np.repeat(c.mix[None], len(c.mouths), 0)


def moved(c, k):
    frames = c.mouths.shape[1]
    return replace(c, mouths=c.mouths[:, np.clip(np.arange(frames) + k, 0, frames - 1)], view=f"_moved{k:+d}")


b.measure("mean with mirrored mouths", lambda c: (first[c.key] + base(replace(c, mouths=c.mouths[..., ::-1].copy(), view="_mirror"))) / 2)
b.measure("mean over mouths -1, 0, +1 frame", lambda c: (2 * first[c.key] + base(moved(c, -1)) + base(moved(c, 1))) / 4)
b.measure("again on half mix + half first result", lambda c: base(c, 0.5 * everybody(c) + 0.5 * first[c.key]))
b.save("e10_small_ideas")