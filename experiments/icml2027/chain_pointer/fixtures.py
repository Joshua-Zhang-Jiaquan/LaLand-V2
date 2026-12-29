"""Independent synthetic generators. Record grammars and answers stay in this module."""

from typing import NamedTuple
import numpy as np
import torch
from .reader import Pair, N


class Cases(NamedTuple):
    pair: Pair
    gold: torch.Tensor
    stale: torch.Tensor


TRAIN = (
    "direct",
    "direct",
    "near",
    "near",
    "update",
    "chain",
    "chain",
    "chain",
    "missing",
    "missing",
)


def batch(
    seed,
    kind="mixture",
    *,
    rows=32,
    layout="train",
    shift=None,
    switch=False,
    high=False,
    vocabulary=8192,
    width=4,
):
    rng = np.random.default_rng(seed)
    visible = rng.integers(vocabulary, size=(rows, N))
    pages = rng.integers(vocabulary, size=(rows, 2, N))
    positions = np.zeros((rows, 2), dtype=np.int64)
    target = np.full((rows, width), -1, dtype=np.int64)
    stale = target.copy()
    parity = {"train": 0, "unseen": 1}

    def at(length):
        loc = rng.integers(N - length + 1) if layout == "any" else None
        if loc is not None:
            return loc
        values = list(range(parity[layout], N - length + 1, 2))
        if not values:
            values = [0]
        return rng.choice(values)

    def write(dest, seq):
        j = at(len(seq))
        dest[j : j + len(seq)] = seq

    for i in range(rows):
        if kind == "mixture":
            case = rng.choice(TRAIN)
        elif kind == "hard_mixture":
            case = rng.choice((*TRAIN[:-1], "missing_near"))
        else:
            case = kind
        key_len = int(rng.integers(5, 9))
        mid_len = int(rng.integers(4, 7))
        if case in ("ambiguous_chain", "ambiguous_direct"):
            mid_len = width
        if case == "legacy":
            key_len = 8
        if case in ("dual", "dual_near"):
            key_len, mid_len = 4, 3
        if case == "unseen_lengths":
            key_len = int(rng.choice((4, 9)))
            mid_len = int(rng.choice((3, 5)))
        # All symbols are drawn from the same alphabet, including filler.
        drawn = rng.choice(vocabulary, size=key_len + mid_len + 2 * width + 1, replace=False)
        k, link, value, other, extra = np.split(drawn, np.cumsum([key_len, mid_len, width, width]))
        competitor = rng.choice(vocabulary, size=key_len, replace=False)
        before, after = np.sort(rng.choice(4000, size=2, replace=False))
        positions[i] = [before, after] if rng.integers(2) else [after, before]
        query = k
        target[i] = value
        a, b = pages[i]
        if case in ("dual", "dual_near"):
            if case == "dual_near":
                competitor = k.copy()
                competitor[rng.integers(len(k))] = extra[0]
            extra_link = rng.choice(vocabulary, size=mid_len, replace=False)

            def pack(dest, one, two):
                if rng.integers(2):
                    one, two = two, one
                padding = rng.multinomial(N - len(one) - len(two), [1 / 3] * 3)
                first = padding[0]
                second = first + len(one) + padding[1]
                dest[first : first + len(one)] = one
                dest[second : second + len(two)] = two

            pack(a, np.concatenate((k, link)), np.concatenate((competitor, extra_link)))
            pack(b, np.concatenate((link, value)), np.concatenate((extra_link, other)))
            if switch:
                query = competitor
                target[i] = other
        elif case in (
            "chain",
            "overlap",
            "unseen_lengths",
            "ambiguous_chain",
            "ambiguous_direct",
            "chain_missing",
            "different_order",
            "gap",
            "repeated",
            "chain_decoy",
        ):
            if case == "overlap":
                link[:3] = k[-3:]
            if switch:
                value = other
                target[i] = other
            if case == "repeated":
                link[1:] = link[0]
                value[1::2] = value[0]
                target[i] = value
            if case == "gap":
                left = np.concatenate((k, extra, link))
                right = np.concatenate((link, extra, value))
            elif case == "different_order":
                left = np.concatenate((link, k))
                right = np.concatenate((value, link))
            else:
                left = np.concatenate((k, link))
                right = np.concatenate((link, value))
            write(a, left)
            if case == "chain_missing":
                right = competitor
                target[i] = -1
            if case == "ambiguous_direct":
                target[i] = link
            if case == "chain_decoy":
                # Additional shared content is unrelated to the desired path.
                # Preserve the true records, with the decoy before the second.
                b[:3] = k[:3]
                j = rng.integers(3, N - len(right) + 1)
                b[j : j + len(right)] = right
            else:
                write(b, right)
        elif case == "update":
            write(a, np.concatenate((k, value)))
            write(b, np.concatenate((k, other)))
            target[i] = value if positions[i, 0] > positions[i, 1] else other
            stale[i] = other if positions[i, 0] > positions[i, 1] else value
        else:
            if case in ("near", "missing_near"):
                competitor = k.copy()
                competitor[rng.integers(len(k))] = extra[0]
            if case in ("missing", "missing_near"):
                query = rng.choice(vocabulary, size=key_len, replace=False)
                if case == "missing_near":
                    query = k.copy()
                    query[rng.integers(key_len)] = other[0]
                else:
                    count = int(rng.integers(0, 4))
                    query[:count] = k[:count]
                target[i] = -1
            elif case in ("direct", "legacy"):
                pass
            elif case != "near":
                raise ValueError(case)
            write(a, np.concatenate((k, value)))
            write(b, np.concatenate((competitor, other)))
            if switch:
                if case not in ("direct", "near", "legacy"):
                    raise ValueError("unavailable query intervention")
                query = competitor
                target[i] = other
        if shift is None:
            write(visible[i], query)
        else:
            j = N - shift - len(query)
            if j < 0:
                raise ValueError("shift exceeds free query space")
            visible[i] = np.roll(visible[i], j + len(query))
            visible[i, j : j + len(query)] = query
        if rng.integers(2):
            pages[i] = pages[i, ::-1].copy()
            positions[i] = positions[i, ::-1].copy()

    def ids(x):
        return torch.from_numpy(np.where(x < 0, -1, 130000 + 3 * x) if high else x)

    return Cases(
        Pair(ids(visible), ids(pages), torch.from_numpy(positions)), ids(target), ids(stale)
    )
