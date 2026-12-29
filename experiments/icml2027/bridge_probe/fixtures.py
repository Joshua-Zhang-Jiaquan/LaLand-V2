"""Fresh generated sequences only. This module does not read a corpus or checkpoint."""

from typing import NamedTuple

import numpy as np


class Case(NamedTuple):
    name: str
    prefix: np.ndarray
    required: tuple


def cases(seed, length=16384, *, vocabulary=8192):
    """All data and labels are generated locally. Only prefix goes to search."""
    if length % 32 or not 2048 <= length <= 524288 or not 96 <= vocabulary <= 262144:
        raise ValueError("use an aligned context and at least 96 token types")
    rng = np.random.default_rng(seed)
    n = length // 16
    pages = rng.integers(vocabulary, size=(n, 16), dtype=np.int32)
    # Inject common tokens and repeated language-like fragments without
    # separating key and response alphabets.
    common = rng.random(pages.shape) < 0.3
    pages[common] = rng.integers(64, size=int(common.sum()))
    a, b, c, d, decoy = map(int, rng.choice(n - 24, size=5, replace=False))
    while a + 1 in {b, c, d, decoy}:
        a = int(rng.integers(n - 24))
        if a in {b, c, d, decoy}:
            a = int(next(p for p in range(n - 24) if p not in {b, c, d, decoy}))
    key, alias, width = map(int, [rng.integers(4, 9), rng.integers(4, 9), rng.integers(3, 7)])
    pool = rng.choice(vocabulary, size=2 * (key + alias + width) + 4, replace=False)
    x, y, v, u, z, w, unused = np.split(pool, np.cumsum([key, alias, width, key, alias, width]))
    other = np.concatenate((u, z))
    first = np.concatenate((x, y))
    reply = np.concatenate((y, v))
    alternate = np.concatenate((z, w))

    def place(dst, p, value, start=None):
        if start is None:
            start = int(rng.integers(17 - len(value)))
        dst[p, start : start + len(value)] = value
        return start

    def emit(name, arr, required):
        return Case(name, arr.reshape(-1), tuple(map(int, required)))

    base = pages.copy()
    loc = {}
    for p, span in ((a, first), (b, reply), (c, other), (d, alternate)):
        loc[p] = place(base, p, span)
    base[-1, -key:] = x
    yield emit("related", base, (a, b))

    switched = base.copy()
    switched[-1, -key:] = u
    yield emit("changed", switched, (c, d))

    moved = pages.copy()
    for p, span in ((a, first), (b, reply), (c, other), (d, alternate)):
        place(moved, p, span, (loc[p] + 1) % (17 - len(span)))
    place(moved, -1, x, int(rng.integers(16 - key)))
    arrangement = rng.permutation(n - 1)
    moved[arrangement] = moved[:-1].copy()
    yield emit("moved", moved, (arrangement[a], arrangement[b]))

    # Competing chains differ by one random query token. Both images of
    # history are byte-identical. The second query asks for a different pair.
    rival = base.copy()
    near = x.copy()
    near[int(rng.integers(key))] = unused[0]
    place(rival, c, near, loc[c])
    yield emit("near", rival, (a, b))
    changed = rival.copy()
    changed[-1, -key:] = near
    yield emit("near_changed", changed, (c, d))

    clash = base.copy()
    alias_near = y.copy()
    alias_near[int(rng.integers(alias))] = unused[1]
    place(clash, decoy, np.concatenate((alias_near, w)))
    yield emit("near_alias", clash, (a, b))

    repeated = base.copy()
    # A long, irrelevant matching fragment was copied from the visible text.
    run = int(rng.integers(4, 17 - key))
    place(repeated, decoy, repeated[-1, :run])
    yield emit("repeated_context", repeated, (a, b))

    overwritten = base.copy()
    later = rng.choice(np.arange(n - 23, n - 1), size=2 * (alias - 1), replace=False)
    for i, p in enumerate(later):
        place(overwritten, int(p), y[i // 2 : i // 2 + 2])
    yield emit("overwritten_pairs", overwritten, (a, b))

    split = base.copy()
    split[a] = pages[a]
    place(split, a, first[: key + 1], 15 - key)
    place(split, a + 1, y[1:], 0)
    yield emit("split_link", split, (a, b))

    absent = base.copy()
    absent[b] = pages[b]
    yield emit("absent", absent, (a,))

    direct = base.copy()
    direct[a] = pages[a]
    direct[b] = pages[b]
    place(direct, a, np.concatenate((x, v)))
    yield emit("span", direct, (a,))
    shared = direct.copy()
    place(shared, b, np.concatenate((x, w)))
    # Both pages are needed to compare two values. Also score latest-first
    # separately as an update diagnostic. The search sees no task flags.
    yield emit("two_direct", shared, (min(a, b), max(a, b)))
