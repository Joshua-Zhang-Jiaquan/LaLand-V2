"""Fresh counterfactual families. Only Pair crosses the reader boundary."""

import numpy as np
import torch
from chain_pointer.fixtures import Cases, batch
from chain_pointer.reader import Pair, N
from .gate import require

SEEDS = (8719084, 11736208, 84592465)
ROWS = 128
WIDTH = 4
REUSE = tuple(range(WIDTH + 1))


def conflict(seed, n):
    """A short lookup and a missing longer lookup with exactly the same visible input.

    The history binds K to V. The visible page contains K followed by a symbol t.
    The external lookup is either K or K+t. V starts with a different symbol.
    The prefix interface has no field that identifies which lookup was required.
    """
    rng = np.random.default_rng(seed)
    q = np.empty((n, N), dtype=np.int64)
    pages = np.empty((n, 2, N), dtype=np.int64)
    position = np.empty((n, 2), dtype=np.int64)
    target = np.empty((n, WIDTH), dtype=np.int64)
    seen = np.empty_like(target)
    starts = []
    for i in range(n):
        draws = rng.choice(248070, N * 3 + WIDTH, replace=False)
        q[i] = draws[:N]
        pages[i] = draws[N : 3 * N].reshape(2, N)
        target[i] = draws[-WIDTH:]
        position[i] = rng.choice(255, 2, replace=False)
        length = int(rng.integers(3, N - WIDTH))
        start = int(rng.integers(N - length))
        key = q[i, start : start + length]
        stop = int(rng.integers(length, N - WIDTH + 1))
        page = int(rng.integers(2))
        pages[i, page, stop - length : stop] = key
        candidates = np.r_[q[i, :start], q[i, start + length + 1 :]]
        seen[i] = rng.choice(candidates, WIDTH, replace=False)
        starts.append((page, stop))
        require(q[i, start + length] not in seen[i], "ambiguous key extension")
    absent = torch.full((n, WIDTH), -1, dtype=torch.long)
    for count in REUSE:
        history = pages.copy()
        actual = target.copy()
        if count:
            actual[:, -count:] = seen[:, -count:]
        for i, (page, stop) in enumerate(starts):
            history[i, page, stop : stop + WIDTH] = actual[i]
        pair = Pair(*(torch.from_numpy(v.copy()) for v in (q, history, position)))
        yield count, Cases(pair, torch.from_numpy(actual), absent), Cases(pair, absent, absent)


def stale(seed, n):
    """A stale match includes an extra adjacent visible ID, the newer match does not."""
    rng = np.random.default_rng(seed)
    q = np.empty((n, N), dtype=np.int64)
    pages = np.empty((n, 2, N), dtype=np.int64)
    pos = np.empty((n, 2), dtype=np.int64)
    now = np.empty((n, WIDTH), dtype=np.int64)
    old = np.empty_like(now)
    for i in range(n):
        draws = rng.choice(248070, N * 3 + WIDTH * 2, replace=False)
        q[i] = draws[:N]
        pages[i] = draws[N : 3 * N].reshape(2, N)
        old[i], now[i] = draws[3 * N :].reshape(2, WIDTH)
        pos[i] = np.sort(rng.choice(255, 2, replace=False))
        length = int(rng.integers(3, N - WIDTH))
        start = int(rng.integers(1, N - length + 1))
        for page, answer in enumerate((old[i], now[i])):
            key = q[i, start - 1 + page : start + length]
            j = int(rng.integers(N - len(key) - WIDTH + 1))
            pages[i, page, j : j + len(key) + WIDTH] = np.r_[key, answer]
    return Cases(
        Pair(*(torch.from_numpy(x) for x in (q, pages, pos))),
        torch.from_numpy(now),
        torch.from_numpy(old),
    )


def age(sample, *, updated):
    pair, gold, obsolete = sample
    return Cases(
        pair._replace(positions=pair.positions.flip(1)),
        obsolete if updated else gold,
        gold if updated else obsolete,
    )


def samples(seed, n=ROWS):
    def fresh(kind, index, **options):
        return batch(seed + index, kind, rows=n, high=True, layout="any", **options)

    result = dict(
        direct=fresh("direct", 1),
        near=fresh("near", 2),
        revision=fresh("update", 3),
        indirect=fresh("chain", 4),
        near_without_answer=fresh("missing_near", 5),
        missing_link=fresh("chain_missing", 6),
        competing_chains=fresh("dual_near", 7),
        small_alphabet=fresh("direct", 8, vocabulary=24),
        stale_first=stale(seed + 9, n),
    )
    for name in ("revision", "stale_first", "indirect"):
        result[name + "_swap_age"] = age(result[name], updated=name != "indirect")
    for count, present, missing in conflict(seed + 10, n):
        result["valid_shared_" + str(count)] = present
        result["missing_shared_" + str(count)] = missing
    return result
