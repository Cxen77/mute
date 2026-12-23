"""E05: the settings chosen in E02-E04, run once on the check clips (other speakers, not used before)."""
from bench import CHECK, Bench, share_rest

b = Bench(CHECK)
base = b.model("base")
first = b.measure("one pass (before)", base)
b.measure("one pass, half of the rest shared", lambda c: share_rest(c.mix, first[c.key], 1, 0.5))
second = b.measure("second pass only", lambda c: base(c, c.mix - 0.5 * (first[c.key].sum(0) - first[c.key])))
b.measure("second pass + half shared (chosen)", lambda c: share_rest(c.mix, second[c.key], 1, 0.5))
b.save("e05_check")