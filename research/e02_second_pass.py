"""E02: does a second FALCON pass help when the other people's first-pass voices are taken out of its input?"""
from bench import Bench, share_rest

b = Bench()
base = b.model("base")
first = b.measure("one pass", base)
b.measure("one pass, rest shared", lambda c: share_rest(c.mix, first[c.key]))


def without_others(clip, voices, amount):
    return clip.mix - amount * (voices.sum(0) - voices)


for a in (0.4, 0.6, 0.8):
    second = b.measure(f"subtract others x{a}", lambda c: base(c, without_others(c, first[c.key], a)))
    b.measure(f"subtract others x{a}, rest shared", lambda c: share_rest(c.mix, second[c.key]))
    b.measure(f"subtract others x{a}, mean of 1+2", lambda c: (second[c.key] + first[c.key]) / 2)
    if a == 0.6:
        third = b.measure("  x0.6, then again x0.6", lambda c: base(c, without_others(c, second[c.key], a)))
        b.measure("  third pass, rest shared", lambda c: share_rest(c.mix, third[c.key]))
        shared = {c.key: share_rest(c.mix, first[c.key]) for c in b.clips}
        b.measure("  x0.6 of shared voices", lambda c: base(c, without_others(c, shared[c.key], a)))
b.save("e02_second_pass")