"""Independent simulated prefix pages with nested, competing and repeated records."""

import numpy as np
import torch
from chain_pointer.fixtures import Cases
from chain_pointer.reader import N, Pair

TRAIN = (
    "direct",
    "near",
    "near",
    "tail",
    "tail",
    "separator",
    "shared_value",
    "neighbor",
    "competing",
    "competing",
    "nested",
    "nested",
    "dominant",
    "update",
    "update_tail",
    "update_tail",
    "chain",
    "chain",
    "chain_tail",
    "chain_tail",
    "partial_link",
    "near_tail",
    "near",
    "update_shift",
    "update_equal",
    "cross_link",
    "nested",
    "missing",
)


def make(seed, mode="mixture", *, rows=32, test=False, width=8192, change=False, prefer=None):
    g = np.random.default_rng(seed)
    visible = g.integers(width, size=(rows, N))
    pages = g.integers(width, size=(rows, 2, N))
    positions = g.integers(24000, size=(rows, 2))
    positions[:, 1] += positions[:, 0] == positions[:, 1]
    gold = np.full((rows, 4), -1, dtype=np.int64)
    stale = gold.copy()

    def put(dst, values):
        v = np.concatenate(values)
        assert len(v) <= N
        start = g.choice(list(range(int(test), N - len(v) + 1, 2)) or [0])
        dst[start : start + len(v)] = v

    for i in range(rows):
        kind = g.choice(TRAIN) if mode == "mixture" else mode
        a, b = pages[i]
        q = visible[i]
        key_size = g.integers(5, 8)
        ln = g.integers(4, 7)
        symbols = g.choice(width, size=40, replace=False)
        k = symbols[:key_size]
        z = symbols[7 : 7 + ln]
        v, w = symbols[13:17], symbols[17:21]
        sep = symbols[21 : 21 + g.integers(3, 6)]
        old = symbols[26 : 26 + g.integers(5, 9)]
        extra = symbols[34:39]
        pad = symbols[39:]
        label = v
        prompt = [k]
        first = 0.5
        if kind in ("direct", "missing", "near"):
            if kind == "missing":
                prompt = [extra]
                label = None
            if kind == "near":
                old = k.copy()
                old[g.integers(len(old))] = pad[0]
                if change:
                    prompt = [old]
                    label = w
            put(a, [k, v])
            put(b, [old, w])
        elif kind in ("tail", "separator", "near_tail", "shared_value", "competing_tail"):
            if kind == "near_tail":
                old = k.copy()
                old[g.integers(len(old))] = pad[0]
            if kind == "shared_value":
                w = w.copy()
                c = int(g.integers(2, 4))
                w[:c] = v[:c]
            if kind == "competing_tail":
                first = 0.95
                prompt = [old, pad, k] if g.integers(2) else [k, pad, old]
            if kind == "separator":
                prompt = [sep, pad, k] if g.integers(2) else [k, pad, sep]
            put(a, [k, v, sep])
            put(b, [sep, old, w] if len(sep) + len(old) + len(w) <= N else [sep, old])
        elif kind in ("chain", "chain_tail", "partial_link", "cross_link", "missing_link"):
            if kind == "partial_link":
                z = z[:3]
            if kind == "cross_link":
                z[:3] = k[-3:]
            shared = []
            if kind != "chain":
                shared = [sep[: min(N - len(k) - len(z), len(sep))]]
            put(a, [k, z, *shared])
            if kind == "missing_link":
                put(b, [old, w])
                label = None
            else:
                put(b, [z, v, *shared])
        elif kind in ("update", "update_tail", "update_equal", "update_shift"):
            if kind == "update_equal":
                w[:3] = v[:3]
            shared = [sep] if kind != "update" else []
            if kind == "update_shift":
                shared = []
                prompt = [pad, k]
                put(a, [pad, k, v])
            else:
                put(a, [k, v, *shared])
            put(b, [k, w, *shared])
            recent = positions[i, 0] > positions[i, 1]
            label, stale[i] = (v, w) if recent else (w, v)
        elif kind in ("competing", "nested", "neighbor", "dominant"):
            if kind == "dominant":
                k = k[:5]
                old = old[:7]
                prompt = [k, pad, old] if g.integers(2) else [old, pad, k]
                put(a, [k, v, old])
                put(b, [old, w])
            else:
                first = 0.95 if kind != "neighbor" else 0.5
                if kind == "competing":
                    prompt = [old, pad, k] if g.integers(2) else [k, pad, old]
                    competitor = old
                else:
                    bonus = extra[: g.integers(1, 6)]
                    competitor = np.concatenate((bonus, k) if g.integers(2) else (k, bonus))
                    prompt = [competitor]
                put(a, [k, v])
                if kind == "neighbor":
                    b[-len(competitor) :] = competitor
                else:
                    put(b, [competitor, w])
                    if kind == "nested" and g.integers(2):
                        label = w
                        first = 1 - first
        else:
            raise ValueError(kind)
        put(q, prompt)
        if label is not None:
            gold[i] = label
        if g.random() > (first if prefer is None else prefer):
            pages[i] = pages[i, ::-1].copy()
            positions[i] = positions[i, ::-1].copy()

    def as_ids(x):
        return torch.from_numpy(np.where(x < 0, -1, 110000 + 5 * x) if test else x)

    # The supervised target must be a single contiguous record in either
    # candidate page whenever an answer is present.
    windows = np.lib.stride_tricks.sliding_window_view(pages, 4, axis=-1)
    assert ((gold[:, 0] < 0) | (windows == gold[:, None, None, :]).all(-1).any((1, 2))).all()
    return Cases(
        Pair(as_ids(visible), as_ids(pages), torch.from_numpy(positions)),
        as_ids(gold),
        as_ids(stale),
    )
