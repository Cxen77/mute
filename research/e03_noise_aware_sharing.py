"""E03: share the rest of the mix without handing noise and unseen voices back to the people."""
from bench import Bench, share_rest

b = Bench()
base = b.model("base")
first = b.measure("one pass", base)
second = b.measure("second pass x0.5", lambda c: base(c, c.mix - 0.5 * (first[c.key].sum(0) - first[c.key])))
for power in (1, 2):
    b.measure(f"2nd, rest shared p{power}", lambda c: share_rest(c.mix, second[c.key], power))
    b.measure(f"2nd, rest shared p{power} x0.5", lambda c: share_rest(c.mix, second[c.key], power, 0.5))
    for r in (0.5, 1, 2):
        b.measure(f"2nd, p{power}, rest is a source x{r}", lambda c: share_rest(c.mix, second[c.key], power, 1, r))
mean = {c.key: (first[c.key] + second[c.key]) / 2 for c in b.clips}
b.measure("mean of 1+2, rest shared p1", lambda c: share_rest(c.mix, mean[c.key]))
b.measure("mean of 1+2, p1, rest is a source x1", lambda c: share_rest(c.mix, mean[c.key], 1, 1, 1))
b.measure("one pass, p1, rest is a source x1", lambda c: share_rest(c.mix, first[c.key], 1, 1, 1))
b.save("e03_noise_aware_sharing")