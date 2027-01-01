"""Offline analysis of archived development responses, with no inference."""

from argparse import ArgumentParser
import json
from math import fsum
from pathlib import Path

import numpy as np

from digit_loss import replay as raw
from distant_sums import custody
from distant_sums.panel import DIGITS, families
from .additive import measure
from .additive_report import (
    ARMS,
    DESIGN,
    KEYS,
    LABELS,
    PATHS,
    REF,
    SCORES,
    audit,
    change,
    need,
    sources,
    sums,
)


def summarize(items):
    return {k: fsum(r[k] for r in items) / len(items) for k in KEYS}


def contrast(items, draws):
    out = {}
    for p in PATHS[1:]:
        out[p] = {}
        for k in SCORES:
            d = np.array([change(row, p, k) for row in items], dtype=np.float64)
            low, high = np.quantile(
                d[draws].mean(axis=1), [0.025, 0.975], method="linear"
            )
            out[p][k] = [fsum(d) / len(d), float(low), float(high)]
    return out


def run(pilot, folders):
    _, orig = sources()
    out = dict(protocol=DESIGN, assignment=REF, readers={}, paired={})
    draws = raw.draws()
    need(draws.shape == (10000, 40))
    for a in ARMS:
        ref = orig["readers"][a]
        agg = sums.HERE / "evidence" / (a + "-11650.json")
        _, meta = raw.audit(a, pilot, folders[a], agg, ref["aggregate"])
        need(meta == ref)
        rows, _ = custody.snapshot(folders[a], ref["receipt"], False)
        results = {mode: [] for mode in LABELS}
        for f, saved in zip(families(pilot, 262144), rows[1:], strict=True):
            need(f.pin() == saved["pin"] and len({v[1:] for v in f.labels}) == 1)
            correct = tuple(DIGITS.index(v[0]) for v in f.labels)
            for m in LABELS:
                scores = [r[m]["digits"] for r in saved["rows"]]
                results[m].append(measure(scores, correct))
        need(all(len(series) == 40 for series in results.values()))
        out["readers"][a] = {
            name: {m: summarize(series[region]) for m, series in results.items()}
            for name, region in (
                ("all", slice(40)),
                ("english", slice(20)),
                ("chinese", slice(20, 40)),
            )
        }
        out["paired"][a] = {m: contrast(series, draws) for m, series in results.items()}
    audit(out)
    return out


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    for option in ("pilot", "f1", "f2"):
        p.add_argument("--" + option, type=Path, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            run(args.pilot, {"F1": args.f1, "F2": args.f2}),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
