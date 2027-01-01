"""Paired final development comparison with one local prefill and a long index."""

from pathlib import Path

import numpy as np

from confirmation_training.binding import bind
from remote_endpoint import CUT, LONG, SAMPLES, SCORED, geometry
from short_reader_262 import index as earlier
from short_reader_262 import COUNTS, check_counts, report as paired, require
from suffix_cache import engine

HERE = Path(__file__).resolve().parent
DESIGN = "f17e28c04086b98b0bd5be77f04f10d4bd6bf5034eba669c2ace35f25f5dec4f"
BUFFER = LONG - CUT
PAIRS = SAMPLES // 2
STEP = 11778
LOCAL = 4096


def _counts(rows, observed):
    require(len(rows) == 4 and len(rows[2]) == SCORED, "wrong posting panel")
    counts = dict.fromkeys(COUNTS, 0)
    for i, group in enumerate(zip(*rows, strict=True)):
        winners = [engine.winners(row) for row in group]
        local, buffer, full, exchange = [
            dict(engine.distribution(ties)) for ties in winners
        ]
        counts["changed_local"] += int(local != full)
        counts["changed_buffer"] += int(buffer != full)
        counts["changed_exchange"] += int(exchange != full)
        remote = []
        for p, token, _ in winners[2]:
            require(4 <= p < LONG - SCORED + i, "invalid posting")
            if p < CUT:
                require(LONG - SCORED + i - p >= 265985, "wrong distance")
                remote.append(token)
        counts["any_remote"] += int(bool(remote))
        counts["true_remote"] += int(int(observed[i]) in remote)
    return counts


_one = bind(earlier.one, LENGTH=LONG, BUFFER=BUFFER, CUT=CUT, _counts=_counts)


def one(ids, partner, bases):
    require(
        (LONG, BUFFER, CUT, LOCAL, SCORED) == (524288, 266240, 258048, 4096, 256)
        and (earlier.LOCAL, earlier.TARGETS) == (LOCAL, SCORED)
        and geometry()["minimum_index_distance"] == 265985,
        "unexpected scope",
    )
    for x in (ids, partner):
        require(
            type(x) is np.ndarray and x.shape == (LONG,), "expected a 524K packed row"
        )
    scores, counts = _one(ids, partner, bases)
    check_counts(counts)
    require(
        scores.shape == (2, 5, SCORED)
        and scores.dtype == np.float64
        and np.array_equal(scores[:, 0], bases),
        "native neural scores changed",
    )
    return scores, counts


def assemble(local, recorded):
    """Select only the intact 524K trajectory from the two replayed views."""
    require(
        type(local) is np.ndarray
        and local.shape == (SAMPLES, SCORED)
        and local.dtype == np.float32
        and type(recorded) is np.ndarray
        and recorded.shape == (SAMPLES, 2, SCORED)
        and recorded.dtype == np.float64
        and np.isfinite(recorded).all()
        and recorded.min() >= 0
        and np.array_equal(recorded, recorded.astype(np.float32))
        and np.isfinite(local).all()
        and local.min() >= 0,
        "bad recorded neural scores",
    )
    return np.stack((local, recorded[:, 1].astype(np.float32)), axis=1)


def analyze(panel, bases, anchors):
    require(
        len(panel) == 40 and bases.shape == (40, 2, 256) and bases.dtype == np.float32,
        "incomplete observations",
    )
    scores, counts = zip(
        *(one(row, panel[i ^ 1], bases[i]) for i, row in enumerate(panel)), strict=True
    )
    result = paired(np.stack(scores), counts, anchors)
    criteria = result["criteria"]
    criteria["useful_beyond_262k"] = criteria.pop("useful_beyond_131k")
    return result
