"""E01: which released FALCON checkpoint is best for Mute? One pass each, and plain averages of their outputs."""
from bench import Bench, share_rest

b = Bench()
names = {"base": "RealSSA (used by Mute)", "big": "RealSSA, big model", "vox2": "VoxCeleb2", "lrs2": "LRS2", "lrs3": "LRS3"}
out = {n: b.measure(label, b.model(n)) for n, label in names.items()}
for group in (("base", "vox2"), ("base", "big"), ("base", "vox2", "big"), tuple(names)):
    b.measure("mean of " + "+".join(group), lambda c: sum(out[n][c.key] for n in group) / len(group))
b.measure("RealSSA, rest shared", lambda c: share_rest(c.mix, out["base"][c.key]))
b.save("e01_checkpoints")