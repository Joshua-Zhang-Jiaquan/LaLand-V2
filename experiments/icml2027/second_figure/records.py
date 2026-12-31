"""Reconcile the published trained gap and second-query ablations on one roster."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAP = "579617f2de30cf445438b85835849e9d6acd83f095be2b3cbe4bf5315aff8073"
PATHS = "6750ecb1c1313f1876c15a289a9aec68f5807a43026f98902462a4656c2a2985"
LABELS = {
    "gap": "F1 loss − F2 loss",
    "total": "All corrections",
    "linear": "Linear share",
    "sparse": "Sparse share",
    "pointer": "Pointer share",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def source(directory, digest):
    raw = (HERE.parent / directory / "evidence/step-8954.json").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, "Unexpected input digest")
    return json.loads(raw)


def inputs():
    return source("source_65", GAP), source("read_paths", PATHS)


def close(x, y):
    check(math.isclose(x, y, abs_tol=1e-12, rel_tol=0), "Inconsistent paired arithmetic")


def contributions(losses):
    """Independent Shapley check by splitting each subset interaction equally."""
    check(len(losses) == 8, "Expected eight subsets")
    values = [losses[0] - x for x in losses]
    for bit in (1, 2, 4):
        for mask in range(8):
            if mask & bit:
                values[mask] -= values[mask ^ bit]
    return [sum(values[m] / m.bit_count() for m in range(1, 8) if m & bit) for bit in (1, 2, 4)]


def records(a, b):
    x, y = a["binding"], b["binding"]
    first, second = a["results"], b["results"]
    check(
        y["prior"] == GAP
        and x["inputs"] == y["inputs"]
        and x["profile"] == y["pilot"]
        and x["checkpoints"]["F2"] == y["checkpoint"]
        and y["arm"] == "F2"
        and x["not_before"] == 10883,
        "Unmatched records or checkpoints",
    )
    for binding, result in ((x, first), (y, second)):
        check(
            (binding["split"], binding["step"], binding["seed"]) == ("training", 8954, 42)
            and (result["parents"], result["pairs"], result["targets"]) == (110, 55, 28160),
            "Unexpected panel",
        )
    counts = first["domains"]
    check(
        counts == {"en": 32, "zh": 14, "math": 32, "qa": 32}
        and first["draws"] == 10000
        and first["seed"] == 42
        and second["linear_length_criterion_met"] is False,
        "Unexpected sampling or decision",
    )
    readers = first["readers"]
    one, two, gap = [readers[name]["live"]["all"] for name in ("F1", "F2", "F2_vs_F1")]
    tables = second["attribution"]
    short, long, extra = [tables["live_" + name]["all"] for name in ("16384", "65536", "extra")]
    for width, table in (("16384", short), ("65536", long)):
        losses = second["losses"][width]["live"]
        close(table["total"]["mean"], losses[0] - losses[7])
        for name, value in zip(("linear", "sparse", "pointer"), contributions(losses), strict=True):
            close(value, table[name]["mean"])

    for domain in (None, *counts):

        def f(d):
            return d["mean"] if domain is None else d["by_domain"][domain]

        for width in ("long", "mid"):
            close(f(gap[width]), f(one[width]) - f(two[width]))
        close(f(gap["gain_16"]), f(gap["long"]) - f(gap["mid"]))
        for measure in ("total", "linear", "sparse", "pointer"):
            close(f(extra[measure]), f(long[measure]) - f(short[measure]))
        for table in (short, long, extra):
            close(f(table["total"]), sum(f(table[k]) for k in ("linear", "sparse", "pointer")))

    rows = []
    for name in LABELS:
        cells = (gap["long"], gap["gain_16"]) if name == "gap" else (long[name], extra[name])
        for column, cell in zip(("65K", "65K_minus_16K"), cells, strict=True):
            mean = cell["mean"]
            lo, hi = cell["ci95"]
            check(math.isfinite(lo) and lo < mean < hi and math.isfinite(hi), "Invalid interval")
            close(mean, sum(cell["by_domain"][d] * n for d, n in counts.items()) / 110)
            if name == "gap" and column == "65K":
                check(lo > 0, "Trained comparison changed")
            else:
                check(lo < 0 < hi, "Caption disagrees with interval")
            rows.append(
                dict(
                    panel="A" if name == "gap" else "B",
                    effect=name,
                    contrast=column,
                    mean_nats_per_target=mean,
                    ci95_low_nats=lo,
                    ci95_high_nats=hi,
                    display_units_per_nat=1 if name == "gap" else 1000000,
                    step=8954,
                    seed=42,
                    training_records=110,
                    pairs=55,
                    targets=28160,
                    source_sha256=GAP if name == "gap" else PATHS,
                )
            )
    return rows
