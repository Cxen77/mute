"""E07: cases where sharing the rest could do harm: a loud background, and people taking turns.

Leak: level of a person's track while that person is silent and somebody else speaks, relative to the mix (dB,
lower is better).  Runs on its own:  python research/e07_risks.py loud|turns
"""
import sys

import numpy as np

from bench import TUNE, Bench, share_rest

condition = sys.argv[1]
b = Bench(TUNE, [condition])
base = b.model("base")


def show(label, method):
    out = b.measure(label, method)
    if condition == "turns":
        leak = []
        for c in b.clips:
            for v, q in zip(out[c.key], c.clean):
                silent = q == 0
                leak.append(10 * np.log10(np.mean(v[silent] ** 2) / np.mean(c.mix[silent] ** 2) + 1e-9))
        print(f"{label:36s} leak {np.mean(leak):6.1f} dB, worst {max(leak):6.1f} dB")
        b.rows[label + " | leak"] = {"all": [round(float(x), 2) for x in leak]}
    return out


first = show("one pass (before)", base)
second = show("second pass", lambda c: base(c, c.mix - 0.5 * (first[c.key].sum(0) - first[c.key])))
show("one pass, half shared", lambda c: share_rest(c.mix, first[c.key], 1, 0.5))
show("second pass, half shared", lambda c: share_rest(c.mix, second[c.key], 1, 0.5))
show("second pass, a quarter shared", lambda c: share_rest(c.mix, second[c.key], 1, 0.25))
show("second pass, half, rest is a source", lambda c: share_rest(c.mix, second[c.key], 1, 0.5, 1))
show("second pass, all, rest is a source", lambda c: share_rest(c.mix, second[c.key], 1, 1, 1))
b.save(f"e07_{condition}")
for label, row in b.rows.items():
    if "leak" not in label:
        v = [np.mean(r) for r in row.values()]
        print(f"{label:38s}" + " ".join(f"{x:5.1f}" for x in v) + f" = {np.mean(v):5.2f}  worst {min(min(r) for r in row.values()):5.1f}")