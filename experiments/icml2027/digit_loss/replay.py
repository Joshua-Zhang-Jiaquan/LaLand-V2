"""Replay the already completed arithmetic observations. This module has no generation path."""

import argparse
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path

import numpy as np
from distant_sums import custody
from distant_sums.__main__ import replay
from distant_sums.metrics import MODES
from distant_sums.panel import DIGITS, LANGUAGES, check, families
from sums_262.table import boundary
from .parts import measure

HERE = Path(__file__).resolve().parent
DESIGN = "960305213c90660c0d22d00933005b2b241f04ff4bd7dbbd878e03facfc193db"
PANEL = "c3524ad79914e1c355aeadae5d1fdc4608aaf789bca5cfd71e58e195dedf1768"
STUDY = "3d20a14f98d3fc49ab5b7dd453f589552c5f7beaf15ad1e773b1c9e5124106cc"
STAGE = {
    "F1": (
        "80638546077e02cbd4b681636d75250d03f12bac88c60522ae065aed1477c5dc",
        "8cdd44e876f28158945cb6ba32d11e1f644a4e8cdebcbb639d8f2719ad3a5729",
    ),
    "F2": (
        "52421238a8b26aaef92d60b05bcb4845a1b5ec27eeacf219faeadd31c4c11f9d",
        "02ba1903075c6ad63a58e7d42e8b4a278d90d1ba2a1a12478f26df6ae3e5e2aa",
    ),
}
NLL = ("first_nll", "digit_nll", "family_nll", "correct_nll")
COUNT = (
    "exact",
    "digit_choice",
    "choice",
    *(
        f"{prefix}_{j}"
        for prefix in ("wrong", "non_digit", "wrong_digit")
        for j in (1, 2, 3)
    ),
)


def ensure(ok):
    check(ok, "inconsistent diagnostic or source")


def agree(x, y):
    ensure(isclose(x, y, abs_tol=1e-10, rel_tol=1e-10))


def totals(rows):
    count = {k: sum(r[k] for r in rows) for k in COUNT}
    mean = {k: fsum(r[k] for r in rows) / len(rows) for k in NLL}
    n = 4 * len(rows)
    ensure(count["exact"] + sum(count[f"wrong_{j}"] for j in (1, 2, 3)) == n)
    for j in (1, 2, 3):
        ensure(
            count[f"wrong_{j}"] == count[f"non_digit_{j}"] + count[f"wrong_digit_{j}"]
        )
    agree(mean["first_nll"], fsum(mean[k] for k in NLL[1:]))
    return dict(prompts=n, first=n - count["wrong_1"], **count, **mean)


def audit(arm, pilot, folder, aggregate, digest):
    bound, model = STAGE[arm]
    stage = boundary(arm, bound)
    ensure(stage["checkpoint"] == model and stage["reported_gate"] is True)
    ensure(custody.valid_pin(digest) and not aggregate.is_symlink())
    raw = aggregate.read_bytes()
    ensure(sha256(raw).hexdigest() == digest)
    receipt = json.loads(raw)["receipt"]
    report, items = replay(
        folder, PANEL, pilot, 262144, expected=model, receipt=receipt
    )
    ensure(
        (json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
        == raw
    )
    ensure(
        report["identity"]["arm"] == arm
        and report["identity"]["step"] == 11650
        and report["identity"]["seed"] == 42
    )
    saved, _ = custody.snapshot(folder, receipt, False)
    rows = {mode: [] for mode in MODES}
    for f, p, item in zip(families(pilot, 262144), saved[1:], items, strict=True):
        ensure(f.pin() == p["pin"] == item["pin"])
        for mode in MODES:
            v = measure(f.labels, [u[mode] for u in p["rows"]], DIGITS)
            old = item["score"][mode]
            ensure(4 - v["wrong_1"] == old["first"] and v["exact"] == old["exact"])
            agree(v["first_nll"], old["first_nll"])
            agree(v["choice"], old["choice"])
            rows[mode].append(v)
    result = {}
    for lang, subset in zip(
        (*LANGUAGES, "all"), (slice(0, 20), slice(20, 40), slice(0, 40)), strict=True
    ):
        stats = {}
        for mode in MODES:
            r = totals(rows[mode][subset])
            for field in ("exact", "first", "first_nll", "choice", "prompts"):
                agree(r[field], report["results"][lang][mode][field])
            stats[mode] = r
        result[lang] = stats
    return rows, dict(
        aggregate=digest,
        receipt=receipt,
        checkpoint=model,
        boundary=bound,
        by_language=result,
    )


def draws():
    generator = np.random.Generator(np.random.PCG64(42))
    return np.column_stack(
        [generator.integers(j, j + 20, (10000, 20)) for j in (0, 20)]
    )


def vector(z):
    # All outputs oriented so larger is better.
    return (1 - z["wrong_1"] / 4, z["exact"] / 4, *(-z[k] for k in NLL))


def delta(x, y, b):
    ensure(len(x) == len(y) == 40 and b.shape == (10000, 40))
    shift = np.array([vector(a) for a in x]) - np.array([vector(a) for a in y])
    mean = shift.mean(axis=0)
    sample = shift[b].mean(axis=1)
    lo, hi = np.quantile(sample, [0.025, 0.975], axis=0, method="linear")
    ensure(np.allclose(sample[:, 2], sample[:, 3:].sum(axis=1), rtol=1e-9, atol=1e-10))
    return {
        k: [float(a), float(l), float(h)]
        for k, a, l, h in zip(("first", "exact", *NLL), mean, lo, hi, strict=True)
    }


def run(pilot, arms):
    ensure(sha256((HERE / "DESIGN.md").read_bytes()).hexdigest() == DESIGN)
    ensure(
        sha256((HERE.parent / "sums_262/DESIGN.md").read_bytes()).hexdigest() == STUDY
    )
    ensure(list(arms) in (["F1"], ["F1", "F2"]))
    block = draws()
    reports, tot, contrasts = {}, {}, {}
    for arm, (folder, file, pin) in arms.items():
        data, reports[arm] = audit(arm, pilot, folder, file, pin)
        tot[arm] = data["live"]
        contrasts[arm] = {
            k: delta(data["live"], data[k], block) for k in MODES if k != "live"
        }
    if "F2" in tot:
        contrasts["F2_vs_F1"] = delta(tot["F2"], tot["F1"], block)
    return dict(
        protocol=DESIGN,
        step=11650,
        panel=PANEL,
        training_seed=42,
        span=262144,
        resampling=dict(
            draws=10000, per_language=20, unit="family", seed=42, generator="PCG64"
        ),
        readers=reports,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--pilot", required=True, type=Path)
    for a in STAGE:
        parser.add_argument(
            "--" + a.lower(),
            nargs=3,
            metavar=("PRIVATE", "AGGREGATE", "SHA256"),
            required=(a == "F1"),
        )
    args = parser.parse_args()
    lookup = {
        a: (Path(t[0]), Path(t[1]), t[2])
        for a in STAGE
        if (t := getattr(args, a.lower()))
    }
    print(
        json.dumps(run(args.pilot, lookup), sort_keys=True, indent=2, allow_nan=False)
    )
