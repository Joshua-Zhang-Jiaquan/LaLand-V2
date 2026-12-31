"""Sparse prediction over the two fixed crops of the final F2 development panel."""

from collections import Counter
import hashlib
import json

import numpy as np

from dual_history import State, crop
from suffix_cache import engine as e, oracle
from suffix_cache.index import Index

TARGETS = 256


def checked_rows(x, cut):
    """Independent audits rescan each observed prefix. Only the full index predicts."""
    e.check(
        isinstance(x, np.ndarray)
        and x.dtype.kind in "iu"
        and x.ndim == 1
        and 0 <= x.min(initial=0)
        and x.max(initial=0) < 248070
        and type(cut) is int
        and 0 < cut <= x.size - TARGETS - 16,
        "history or crop out of range",
    )
    n = len(x)
    table = Index(n)
    for item in x[:-TARGETS].tolist():
        table.append(item)
    full, near = [], []
    for t in range(n - TARGETS, n):
        e.check(table.position == t, "wrong insertion order")
        row = table.lookup()
        short = crop(row, cut)
        e.check(
            row == oracle._scan(x[:t]) and short == oracle._scan(x[cut:t]),
            "prefix scan mismatch",
        )
        full.append(row)
        near.append(short)
        table.append(int(x[t]))
    return full, near


def choices(row):
    return sorted(e.distribution(e.winners(row)))


def counts(x, cut, full, near, swap):
    """Aggregate only. Successor labels are used after each independent prediction."""
    keys = (
        "targets",
        "active",
        "active_remote",
        "correct_remote",
        "exchanged_active_remote",
        "exchanged_correct_remote",
        "changed_from_buffer",
        "changed_by_exchange",
        "extension_crossed_cut",
    )
    out = {k: Counter(dict.fromkeys(keys, 0)) for k in ("all", "first", "later")}
    for j, (y, a, b, c) in enumerate(zip(x[-TARGETS:], full, near, swap, strict=True)):
        winners = e.winners(a)
        remote = [v for v in winners if v[0] < cut]
        donor = [v for v in e.winners(c) if v[0] < cut]
        stats = dict(
            targets=1,
            active=int(bool(a)),
            active_remote=int(bool(remote)),
            correct_remote=int(any(k == y for _, k, _ in remote)),
            exchanged_active_remote=int(bool(donor)),
            exchanged_correct_remote=int(any(k == y for _, k, _ in donor)),
            changed_from_buffer=int(choices(a) != choices(b)),
            changed_by_exchange=int(choices(a) != choices(c)),
            extension_crossed_cut=int(
                any(p >= cut and p - m < cut for p, _, m in winners)
            ),
        )
        out["all"].update(stats)
        out["later" if j % 32 else "first"].update(stats)
    return out


def child(x, rows, p):
    losses, _ = e.score(p, x[-TARGETS:], rows)
    ref = oracle._losses(p, rows, x[-TARGETS:])
    e.check(np.allclose(losses, ref, rtol=0, atol=2e-10), "unverified child")
    return losses[2]


def one(x, partner, base, cut):
    """Use fixed per-token neural losses for both intact and exchanged history."""
    e.check(
        isinstance(base, np.ndarray)
        and base.shape == (2, TARGETS)
        and base.dtype == np.float64
        and np.isfinite(base).all()
        and base.min() >= 0,
        "bad base",
    )
    e.check(x.shape == partner.shape and x.dtype == partner.dtype, "unaligned pair")
    full, near = checked_rows(x, cut)
    donor, again = checked_rows(np.concatenate((partner[:cut], x[cut:])), cut)
    e.check(near == again, "recipient effect on buffer")
    buffered = np.empty_like(base)
    extended = np.empty((2, 2, TARGETS))
    dynamic = np.empty_like(extended)
    static = np.empty_like(extended)
    for idx, p in enumerate(base):
        buffered[idx] = child(x, near, p)
        for scope, rows in enumerate((full, donor)):
            extended[idx, scope] = child(x, rows, p)
            state = State()
            for j, row in enumerate(rows):
                pending = state.predict(row, cut)
                state, dynamic[idx, scope, j], static[idx, scope, j] = pending.observe(
                    int(x[j - TARGETS]), p[j]
                )
    meta = counts(x, cut, full, near, donor)
    trace = hashlib.sha256(
        json.dumps([full, near, donor], separators=(",", ":")).encode()
    ).digest()
    return (buffered, extended, dynamic, static), meta, trace
