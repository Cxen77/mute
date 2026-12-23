"""E04: let a second FALCON checkpoint (trained on VoxCeleb2) take part, in the first or in the second pass."""
from bench import Bench, share_rest

b = Bench()
base, vox = b.model("base"), b.model("vox2")
half = lambda c, v: share_rest(c.mix, v, 1, 0.5)
others_out = lambda c, v, a=0.5: c.mix - a * (v.sum(0) - v)
first = b.measure("one pass", base)
second = b.measure("2nd x0.5", lambda c: half(c, base(c, others_out(c, first[c.key]))))
b.measure("2nd x0.5 from half-shared voices", lambda c: half(c, base(c, others_out(c, half(c, first[c.key])))))
second_vox = b.measure("2nd by vox2 instead", lambda c: half(c, vox(c, others_out(c, first[c.key]))))
for w in (0.25, 0.5):
    b.measure(f"2nd by both, vox2 weight {w}", lambda c: (1 - w) * second[c.key] + w * second_vox[c.key])
b.save("e04_other_models")