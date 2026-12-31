"""Causal sparse scores paired with each of two already-scored neural histories."""

import numpy as np

from suffix_cache import engine, oracle
from suffix_cache.index import Index

LENGTH = 262144
BUFFER = 131328
CUT = LENGTH - BUFFER
LOCAL = 4096
TARGETS = 256


def _rows(seq):
    """Expose only the accepted prefix to both the table and direct scan."""
    table = Index(len(seq))
    for token in seq[:-TARGETS].tolist():
        table.append(token)
    rows = []
    for t in range(len(seq) - TARGETS, len(seq)):
        engine.check(table.position == t, "shifted prefix")
        row = table.lookup()
        engine.check(row == oracle._scan(seq[:t]), "prefix scan disagrees")
        rows.append(row)
        table.append(int(seq[t]))
    return rows


def _posterior(base, observed, rows):
    scores, _ = engine.score(base, observed, rows)
    direct = oracle._losses(base, rows, observed)
    engine.check(
        np.allclose(scores, direct, rtol=0, atol=2e-10),
        "sparse likelihood disagrees with independent oracle",
    )
    return scores[2]


def _counts(rows, observed):
    result = dict(
        changed_buffer=0, changed_local=0, changed_exchange=0, true_remote=0, any_remote=0
    )
    for i, group in enumerate(zip(*rows, strict=True)):
        winners = [engine.winners(r) for r in group]
        # Compare normalized token mass, ignoring posting order and coalescing duplicates.
        local, buffered, full, exchanged = [dict(engine.distribution(w)) for w in winners]
        result["changed_buffer"] += int(buffered != full)
        result["changed_local"] += int(local != full)
        result["changed_exchange"] += int(exchanged != full)
        remote = [(p, y) for p, y, _ in winners[2] if p < CUT]
        engine.check(all(LENGTH - TARGETS + i - p >= 131073 for p, _ in remote), "distance")
        result["any_remote"] += int(bool(remote))
        result["true_remote"] += int(any(y == observed[i] for _, y in remote))
    return result


def one(ids, partner, bases):
    """Return FP64 [neural, scope, target] losses and five full-history counts.

    Scope order is native, 4K, buffered, full, exchanged. The neural losses
    stay fixed even when the early lexical history is exchanged.
    """
    for x in (ids, partner):
        engine.check(
            isinstance(x, np.ndarray)
            and not np.ma.isMaskedArray(x)
            and x.shape == (LENGTH,)
            and x.dtype == np.uint32
            and x.max() < 248070,
            "expected 262144 uint32 text IDs",
        )
    engine.check(
        isinstance(bases, np.ndarray)
        and not np.ma.isMaskedArray(bases)
        and bases.shape == (2, TARGETS)
        and bases.dtype == np.float32
        and np.isfinite(bases).all()
        and bases.min() >= 0,
        "expected two rows of finite nonnegative FP32 neural losses",
    )
    histories = (ids[-LOCAL:], ids[-BUFFER:], ids, np.concatenate((partner[:CUT], ids[CUT:])))
    observed = ids[-TARGETS:]
    scores = np.empty((2, 5, TARGETS), dtype=np.float64)
    scores[:, 0] = bases
    rows = []
    for j, seq in enumerate(histories, 1):
        engine.check(np.array_equal(seq[-TARGETS:], observed), "recipient targets changed")
        rows.append(_rows(seq))
        for k in range(2):
            scores[k, j] = _posterior(scores[k, 0], observed, rows[-1])
    return scores, _counts(rows, observed)
