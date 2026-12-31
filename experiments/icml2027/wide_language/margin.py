"""Relative ordinary loss and context gains over a fixed six-checkpoint family."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from wide_effect import _row_values
from window_gain import DRAWS, fractions, require
from . import run, table

DESIGN = "06426df42d8d1167b6f28642b09ebf9759fa42ffbfb623559651c29579eb273e"
STEPS = (11002, 11008, 11136, 11264, 11392, 11394)
TARGET = 0.005


def series(values, *, complete):
    """Arrays have checkpoints last. Standardize separately for each endpoint."""
    point, draws = values[0], values[1:]
    require(
        values.ndim == 2 and len(draws) == DRAWS and np.isfinite(values).all(),
        "bad resamples",
    )
    require(
        1 <= point.size <= len(STEPS) and complete == (point.size == len(STEPS)),
        "incorrect family",
    )
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    sd = draws.std(axis=0, ddof=1)
    critical = None
    if complete:
        require((sd > 0).all() and np.isfinite(sd).all(), "unresolved standard error")
        maxima = np.max(np.abs((draws - point) / sd), axis=1)
        critical = float(np.quantile(maxima, 0.95))
    cells = []
    for j, mean in enumerate(point):
        band = (
            None
            if critical is None
            else [float(mean - critical * sd[j]), float(mean + critical * sd[j])]
        )
        cells.append(
            dict(
                step=STEPS[j],
                estimate=float(mean),
                ci95=ci[:, j].tolist(),
                se=float(sd[j]),
                band95=band,
            )
        )
    return dict(critical=critical, observations=cells)


def summary(steps, loss):
    """Input layout is [checkpoint, reader, width, parent]. Reuse one draw across every cell."""
    k = len(steps)
    require(
        0 < k <= len(STEPS) and tuple(steps) == STEPS[:k],
        "require a complete chronological prefix",
    )
    require(
        loss.dtype == np.float64
        and loss.shape == (k, 2, 2, 256)
        and np.isfinite(loss).all()
        and (loss > 0).all(),
        "expected positive finite loss",
    )
    rng = np.random.default_rng(42)
    draws = np.zeros((DRAWS + 1, k, 2, 2), np.float64)
    draws[0] = loss.mean(axis=-1)
    for i in range(4):
        scores = loss[..., 64 * i : 64 * (i + 1)].reshape(-1, 64)
        draws[1:] += (fractions(64, rng) @ scores.T).reshape(DRAWS, k, 2, 2) / 4
    small = draws[:, :, :, 0]
    full = draws[:, :, :, 1]
    benefit = small - full
    diff = full[:, :, 0] - full[:, :, 1]
    series_values = dict(
        absolute=diff,
        relative=1 - full[:, :, 1] / full[:, :, 0],
        context=benefit[:, :, 1] - benefit[:, :, 0],
    )
    results = {
        k0: series(v, complete=k == len(STEPS)) for k0, v in series_values.items()
    }
    for r in results["relative"]["observations"]:
        r.update(
            positive_lower=r["ci95"][0] > 0,
            estimate_at_target=r["estimate"] >= TARGET,
            lower_above_target=r["ci95"][0] > TARGET,
        )
    return results


def build(root, through):
    require(
        through in STEPS and run.sha(run.HERE / "MARGIN.md") == DESIGN, "changed design"
    )
    steps = STEPS[: STEPS.index(through) + 1]
    inventory = table.inventory()
    bounds = run.verified_boundaries()
    loss = []
    papers = []
    refs = {}
    for n in steps:
        key = "flat" if (n, "flat") in inventory else "all"
        require((n, key) in inventory, "missing matched report")
        report = inventory[n, key]
        refs[str(n)] = dict(
            cohort=key, report=run.sha(run.HERE / "evidence" / f"{key}-{n}.json")
        )
        require(
            report["training_width"] == 131072
            and report["results"]["cases"] == run.CASES,
            "wrong cohort",
        )
        observations = report["current"]["observations"][:2]
        require([a["arm"] for a in observations] == ["F1", "F2"], "wrong reader order")
        data = []
        for obs in observations:
            saved, d, dev = run.receipt(
                root, obs["arm"], n, bounds, obs if n in run.SAVES else None
            )
            require(
                saved == obs and d == report["current"]["corpus"],
                "missing paired provenance",
            )
            pin, values = _row_values(dev["rows"])
            require(pin == run.CASES, "mismatched parent order")
            data.append(values[0].T)
        loss.append(data)
        papers.append(report)
    measures = summary(steps, np.asarray(loss))
    for name, field in [("absolute", "F2_vs_F1"), ("context", "F2_vs_F1_context")]:
        for v, r in zip(measures[name]["observations"], papers, strict=True):
            earlier = r["results"]["effects"]["all"][field]
            for a, b in zip(
                [v["estimate"], *v["ci95"]],
                [earlier["mean"], *earlier["ci95"]],
                strict=True,
            ):
                table.eq(a, b)
    return dict(
        version="flat-margin-v1",
        code=run.sha(Path(__file__)),
        design=DESIGN,
        split="development",
        seed=42,
        draws=DRAWS,
        numpy=np.__version__,
        steps=steps,
        documents=256,
        cases=run.CASES,
        target=TARGET,
        inputs=refs,
        training_width=131072,
        primary_score_width=16384,
        short_width=4096,
        metrics=measures,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--through", type=int, choices=STEPS, required=True)
    args = p.parse_args()
    print(
        json.dumps(
            build(args.root, args.through), allow_nan=False, sort_keys=True, indent=2
        )
    )
