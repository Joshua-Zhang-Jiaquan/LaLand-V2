"""Pair the order-locked late-stage F1/F2 records for an exploratory interaction."""

import argparse
import json
from pathlib import Path

import numpy as np

from data import check, sha
from remote_cues import __main__ as source
from window_gain import fractions, summary
from . import development


PINS = {
    "F1": "2d6e151aa9c80b9e448b17940a132f11775758d2a0afe8895f3ee3834fb0091a",
    "F2": "53e5a73b460d293c65959f43f348ac7dc5fd6c5e49abf5d28bab8ffb995b3543",
}


def inputs(arm, root, pilot, private):
    path = Path(__file__).parent / "evidence" / f"bothgates-{arm}-8834.json"
    check(sha(path) == PINS[arm], "prior changed")
    r = json.loads(path.read_bytes())
    auth = r["registration"]["binding"]
    check(
        development.run(
            root,
            pilot,
            8834,
            arm,
            auth["identity"]["checkpoint"],
            private,
            receipt=r["receipt"],
            replay=True,
        )
        == r,
        "different aggregate",
    )
    cache, _ = source.snapshot(private, r["receipt"], True)
    return auth["panel"], [record["data"] for record in cache[1:]]


def compare(first, second):
    check(len(first) == len(second) == 236, "need all matched sources")
    for a, b in zip(first, second, strict=True):
        check(
            a["long_match"] == b["long_match"]
            and all(
                a[k][v] == b[k][v]
                for k in ("suffix", "cued")
                for v in ("group", "redirected")
            ),
            "different prefix policies",
        )
    rng = np.random.default_rng(42)
    weights = [fractions(59, rng) for _ in range(4)]
    output = {}
    for part in ("all", "first", "later"):

        def values(rows, policy):
            mean, initial = [
                np.asarray([r[policy][k] for r in rows], dtype=np.float64)
                for k in ("mean", "first")
            ]
            check(mean.shape == initial.shape == (236, 8, 3, 2), "wrong dimensions")
            vals = dict(all=mean, first=initial, later=(32 * mean - initial) / 31)[part]
            check(
                np.isfinite(vals).all() and (vals >= -1e-7).all(),
                "invalid paired losses",
            )
            return vals.mean(1)

        effects = {}
        for p in ("cued", "suffix"):
            delta = values(first, p) - values(second, p)
            for i, name in enumerate(("live", "disabled")):
                for j, label in enumerate(("short", "native", p)):
                    k = name + "_" + label
                    check(
                        k not in effects or np.array_equal(effects[k], delta[:, j, i]),
                        "changed control",
                    )
                    effects[k] = delta[:, j, i]
                effects[name + "_additional_gain_" + p] = (
                    delta[:, 2, i] - delta[:, 1, i]
                )
                effects[name + "_context_difference_" + p] = (
                    delta[:, 2, i] - delta[:, 0, i]
                )
        x = np.stack(list(effects.values()), -1).reshape(4, 59, -1)
        draws = sum(w @ a for w, a in zip(weights, x, strict=True)) / 4
        output[part] = {
            k: summary(x[:, :, j], draws[:, j], source.summary.DOMAINS)
            for j, k in enumerate(effects)
        }
    return output


def run(root, pilot, f1, f2):
    a, first = inputs("F1", root, pilot, f1)
    b, second = inputs("F2", root, pilot, f2)
    check(a == b, "different panels")
    return dict(
        scope="exploratory-development",
        panel=a,
        step=8834,
        seed=42,
        draws=10000,
        sources=PINS,
        code=sha(Path(__file__)),
        effects=compare(first, second),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for k in ("root", "pilot", "f1", "f2"):
        parser.add_argument("--" + k, type=Path, required=True)
    print(
        json.dumps(
            run(**vars(parser.parse_args())), allow_nan=False, sort_keys=True, indent=2
        )
    )
