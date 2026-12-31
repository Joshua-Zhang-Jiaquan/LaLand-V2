"""Paired document inference for the frozen sparse-continuation comparison."""

import numpy as np

from window_gain import fractions, summary
from donor_65.aggregate import sign_sensitivity
from donor_65.members import LANGUAGES
from .engine import check, N


def contrasts(p, loss, correct):
    check(
        p.shape == (40, N)
        and loss.shape == (40, 4, 3, N)
        and correct.shape == p.shape
        and correct.dtype == np.bool_
        and np.isfinite(p).all()
        and np.isfinite(loss).all()
        and p.min() >= 0
        and loss.min() >= -1e-12,
        "unpaired losses",
    )
    d = dict(base=p)
    for i, name in enumerate(("fixed", "static", "posterior")):
        short, medium, long, donated = np.moveaxis(loss[:, :, i], 1, 0)
        for k, v in (("4", short), ("16", medium), ("65", long), ("donor", donated)):
            d[f"{name}_{k}"] = v
        d[f"{name}_length"] = medium - long
        d[f"{name}_gain"] = p - long
        d[f"{name}_past4"] = short - long
        d[f"{name}_donation"] = donated - long
    for k in ("4", "16", "65", "donor"):
        d[f"iteration_{k}"] = d[f"static_{k}"] - d[f"posterior_{k}"]
    d["iteration_extra"] = d["posterior_length"] - d["static_length"]
    for end in ("gain", "length"):
        delta = d[f"posterior_{end}"]
        d[end + "_older_correct"] = np.where(correct, delta, 0.0)
        d[end + "_elsewhere"] = np.where(~correct, delta, 0.0)
    return d


def panel(p, loss, correct):
    data = contrasts(p, loss, correct)
    raw = np.stack(list(data.values()), axis=-1).reshape(2, 10, 2 * N, -1).mean(axis=2)
    rng = np.random.default_rng(42)
    sim = sum(fractions(10, rng) @ x for x in raw) / 2
    metrics = {}
    for i, name in enumerate(data):
        x = raw[:, :, i]
        metrics[name] = dict(
            **summary(x, sim[:, i], LANGUAGES),
            positive=int((x > 1e-12).sum()),
            negative=int((x < -1e-12).sum()),
            tied=int((np.abs(x) <= 1e-12).sum()),
        )

    def positive(*names):
        return all(metrics[k]["ci95"][0] > 0 for k in names)

    primary = raw[:, :, list(data).index("posterior_length")]
    return dict(
        scores=metrics,
        sign=sign_sensitivity(primary),
        beyond=positive("posterior_length", "posterior_gain", "posterior_donation"),
        iterative=positive("iteration_65", "iteration_extra"),
        primary=positive("posterior_length"),
        targets_with_correct_older_successor=int(correct.sum()),
        fraction_with_correct_older_successor=float(correct.mean()),
    )
