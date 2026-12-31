"""Fixed sparse continuation policy and independent prefix-only checks."""

from collections import Counter
import hashlib
import json
import sys

import numpy as np

from confirmation_training.binding import bind
from donor_65.members import require
from suffix_cache import engine as e, oracle
from source_131 import SHORT, RETAIN, EXCHANGE, LENGTH, TARGETS

# Restrict the local copy to the three registered lengths. Preserve the old reader.
collect = bind(e.collect, HORIZONS=(SHORT, RETAIN, LENGTH))
SCOPES = ("nominal", "buffered", "full", "exchanged")


def histories(ids, partner):
    for seq in (ids, partner):
        require(
            type(seq) is np.ndarray
            and seq.shape == (LENGTH,)
            and seq.dtype.kind in "iu"
            and seq.min() >= 0
            and seq.max() < 248070,
            "unrecognized input",
        )
    require(
        ids.dtype == partner.dtype and LENGTH - TARGETS - (EXCHANGE - 1) == 65537,
        "wrong distance",
    )
    mixed = np.concatenate((partner[:EXCHANGE], ids[EXCHANGE:]))
    require(np.array_equal(mixed[-RETAIN:], ids[-RETAIN:]), "changed recipient buffer")
    return ids[-SHORT:], ids[-RETAIN:], ids, mixed


def rows_for(seq):
    rows = collect(seq)
    direct = [oracle._scan(seq[:t]) for t in range(len(seq) - TARGETS, len(seq))]
    require(rows == direct and len(rows) == TARGETS, "posting scan disagrees")
    return rows


def verify_scores(rows, observed, base):
    out, gap = e.score(base, observed, rows)
    independent = oracle._losses(base, rows, observed)
    error = float(np.abs(out - independent).max())
    require(
        error < 2e-10 and np.isfinite(out).all() and out.min() >= 0,
        "cache scores not reproduced",
    )
    for i, row in enumerate(rows):
        if not row:
            require((out[:, i] == base[i]).all(), "abstention changed the base")
    return out, float(gap), error


def choices(row):
    return tuple(sorted(e.distribution(e.winners(row))))


def one(seq, partner, bases):
    require(
        bases.shape in ((1, 2, TARGETS), (2, 2, TARGETS)) and bases.dtype == np.float64,
        "wrong neural scores",
    )
    y = seq[-TARGETS:]
    values = np.empty((len(bases), 2, 4, 3, TARGETS), dtype=np.float64)
    rows = []
    work = {}
    maxima = [0.0, 0.0]
    for k, s in enumerate(histories(seq, partner)):
        r = rows_for(s)
        rows.append(r)
        require(np.array_equal(s[-TARGETS:], y), "label mismatch")
        work[SCOPES[k]] = dict(
            positions=len(s),
            active=sum(bool(v) for v in r),
            candidate_count=sum(map(len, r)),
            winners=sum(len(e.winners(v)) for v in r),
        )
        for checkpoint, base in enumerate(bases):
            for model, b in enumerate(base):
                scores, gap, error = verify_scores(r, y, b)
                maxima = [max(maxima[0], gap), max(maxima[1], error)]
                values[checkpoint, model, k] = scores
    old = np.zeros(TARGETS, dtype=np.bool_)
    detail = Counter(
        any_remote=0,
        correct_remote=0,
        changed_by_length=0,
        changed_by_exchange=0,
        changed_by_buffer=0,
        active_from_longer_match=0,
    )
    for j, (nominal, buffered, full, swap) in enumerate(zip(*rows, strict=True)):
        recent = e.winners(full)
        remote = [v for v in recent if v[0] < EXCHANGE]
        require(
            all(LENGTH - TARGETS + j - p >= 65537 for p, _, _ in remote),
            "distance violation",
        )
        old[j] = any(token == y[j] for _, token, _ in remote)
        detail["any_remote"] += bool(remote)
        detail["correct_remote"] += int(old[j])
        detail["changed_by_length"] += choices(full) != choices(buffered)
        detail["changed_by_exchange"] += choices(full) != choices(swap)
        detail["changed_by_buffer"] += choices(buffered) != choices(nominal)
        detail["active_from_longer_match"] += any(
            pos >= EXCHANGE and pos - match < EXCHANGE for pos, _, match in recent
        )
    return (
        values,
        old,
        work,
        dict(detail),
        maxima,
        hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).digest(),
    )


def analyze(ids, bases):
    require(
        ids.shape == (36, 2, LENGTH)
        and bases.shape in ((1, 36, 2, 2, TARGETS), (2, 36, 2, 2, TARGETS)),
        "incomplete cache panel",
    )
    values = np.empty((len(bases), 36, 2, 2, 4, 3, TARGETS), dtype=np.float64)
    old = np.zeros((36, 2, TARGETS), dtype=np.bool_)
    work = {s: Counter() for s in SCOPES}
    totals = Counter()
    maxima = np.zeros(2)
    order = hashlib.sha256()
    for i, pair in enumerate(ids):
        for j in (0, 1):
            v, older, local, extra, checks, witness = one(
                pair[j], pair[1 - j], bases[:, i, j]
            )
            values[:, i, j] = v
            old[i, j] = older
            for s in SCOPES:
                work[s].update(local[s])
            totals.update(extra)
            maxima = np.maximum(maxima, checks)
            order.update(witness)
        if (i + 1) % 3 == 0:
            print(i + 1, "cache pairs verified", file=sys.stderr, flush=True)
    require(
        int(old.sum()) == totals["correct_remote"] <= totals["any_remote"] <= 18432,
        "inconsistent successor counts",
    )
    return (
        values,
        old,
        dict(
            work={k: dict(v) for k, v in work.items()},
            counts=dict(totals),
            order=order.hexdigest(),
            max_product_error=float(maxima[0]),
            max_oracle_error=float(maxima[1]),
        ),
    )
