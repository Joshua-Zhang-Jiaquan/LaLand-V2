"""Fixed scheduling for two CPU-only measurements. No timing or tensor dependencies."""

from itertools import permutations, product

MODES = ("native", "batch", "adaptive")
ORDERS = tuple(permutations(MODES))
STANDARD = ("uniform", "recent", "repeated")
CONTRAST = ("delayed", "frequent")


def grid():
    yield from product((64, 256), (8, 64), (False, True), STANDARD)
    yield from product((64, 256), (8, 64), (True,), CONTRAST)
