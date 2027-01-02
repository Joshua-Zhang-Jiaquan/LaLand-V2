"""Replay the existing adaptive comparison and observe its intact 16K postings."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

from calibrated_cache import State
from calibrated_cache.measure import episode
from confirmation_training.binding import bind
from ordinary_backoff import check, score, wire
from single_backoff import READERS, run as original

from . import header, parents, reference, required
from .stats import control, summarize
from .table import reconcile


def _stream(doc, native, rows, groups, votes):
    state = State()
    out = []
    for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
        t = 16128 + i
        forecast = state.predict(row, group, t)
        y = int(doc[t])
        value, state = forecast.observe(y, float(native[i]))
        check((y in dict(forecast.atoms)) == votes[i], "changed direct vote")
        out.append(value)
    check(state.step == 256, "incomplete predictive history")
    return np.asarray(out, dtype=np.float64)


def observe(doc, native):
    packets = []

    def tap(fn, *, lists):
        # The original function binds a cache hit, so the second access here
        # returns the same lists by identity without re-executing a lookup.
        check(fn is score.policy, "unknown scoring path")
        policy = bind(fn, lists=lists)

        def apply(ids, terms):
            result = policy(ids, terms)
            if len(ids) == 16384:
                check(ids is doc, "different intact view")
                packets.append((*lists(ids), result[0]))
            return result
        return apply

    scores, votes = bind(original.one, bind=tap)(doc, native)
    check(len(packets) == 3, "missing intact observations")
    episodes = []
    for j, (rows, groups, arr) in enumerate(packets):
        check(
            rows is packets[0][0] and groups is packets[0][1]
            and np.array_equal(arr[0], native[j]) and np.array_equal(arr[4], scores[2, j]),
            "changed posting order or trajectory",
        )
        item = episode(doc, arr, rows, groups, diagnostic=j == 2)
        actual = _stream(doc, native[j], rows, groups, votes)
        check(
            actual.tobytes() == item["calibrated"].tobytes()
            and (not episodes or item["work"] == episodes[0]["work"]),
            "calibrated term or work mismatch",
        )
        episodes.append(item)
    return (scores, votes), dict(
        adaptive=scores[2], calibrated=np.stack([d["calibrated"] for d in episodes]),
        votes=votes, checks=[d["checks"] for d in episodes], control=episodes[2],
    )


def collect(*, backoff, backoff_sha256, calibrated, calibrated_sha256, **kwargs):
    a, c = parents(backoff=backoff, backoff_sha256=backoff_sha256,
                   calibrated=calibrated, calibrated_sha256=calibrated_sha256)
    meta = header(a, c)
    check(a["receipts"] == dict(O=kwargs["original_receipt"], B=kwargs["converted_receipt"],
                                L=kwargs["ordinary_receipt"]), "wrong term receipts")
    records = []

    def one(doc, native):
        result, item = observe(doc, native)
        records.append(item)
        return result

    parent = bind(original.collect, one=one)(**kwargs)
    check(wire(parent) == wire(a), "adaptive replay changed")
    check(wire(control([r["control"] for r in records])) == wire(reference(c)),
          "prior intact F2 projections changed")
    return reconcile(dict(meta, **summarize(records)), a, c)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False, description=__doc__)
    required(p)
    for k in ("root", "pilot", "endpoint", "ordinary", "one", "primary", "base", "shared",
              "original", "converted"):
        p.add_argument("--" + k, required=True, type=Path)
    for k in ("original", "converted", "ordinary"):
        p.add_argument("--" + k + "-receipt", required=True)
    sys.stdout.buffer.write(wire(collect(**vars(p.parse_args()))))
