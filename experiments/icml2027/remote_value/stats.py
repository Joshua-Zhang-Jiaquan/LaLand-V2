"""One simultaneous family over 20 reciprocal pairs, including every scored position."""

import numpy as np

from archive_calibration.stats import level
from short_report_262 import require
from window_gain import fractions

from . import CELLS, CONFOUNDS, CONTROLS, LEVELS, PERTURBATIONS, TOL, WORK, decisions
from .measure import EVENT


def paired(matrix):
    require(
        matrix.shape == (20, 4) and matrix.dtype == np.float64 and np.isfinite(matrix).all(),
        "expected twenty paired contrasts",
    )
    rng = np.random.Generator(np.random.PCG64(42))
    boot = (fractions(10, rng) @ matrix[:10] + fractions(10, rng) @ matrix[10:]) / 2
    require(boot.shape == (10000, 4), "wrong draw count")
    means = matrix.mean(0)
    errors = np.abs(boot - means)
    sd = boot.std(0, ddof=1)
    constant = (np.ptp(matrix.reshape(2, 10, 4), axis=1) == 0).all(0)
    sd[constant | (sd <= 1e-15)] = 0.0
    scaled = np.divide(errors, sd, out=np.zeros_like(errors), where=sd > 0)
    critical = float(np.quantile(scaled.max(1), 0.95))
    contrasts = {}
    for j, name in enumerate(CONTROLS):
        x = matrix[:, j]
        positive = int((x > 1e-12).sum())
        excluded = min(positive, 3)
        mu, scale = float(x.mean()), float(sd[j])
        contrasts[name] = dict(
            level(x),
            scale=scale,
            ci95=np.quantile(boot[:, j], [0.025, 0.975]).tolist(),
            band95=[mu - critical * scale, mu + critical * scale],
            better=positive,
            worse=int((x < -1e-12).sum()),
            tied=int((np.abs(x) <= 1e-12).sum()),
            median=float(np.median(x)),
            excluded=excluded,
            trimmed=float(np.sort(x)[: 20 - excluded].mean()),
        )
    return dict(critical=critical, contrasts=contrasts, decision=decisions(contrasts))


def _parts(delta, original, control, *, shared_gate):
    cells = (original & control, original & ~control, ~original & control, ~original & ~control)
    if shared_gate:
        require(
            (delta[cells[1]] >= -TOL).all()
            and (delta[cells[2]] <= TOL).all()
            and not np.any(delta[cells[3]]),
            "same-state support violation",
        )
    return {
        name: dict(count=int(mask.sum()), contribution=level(delta * mask))
        for name, mask in zip(CELLS, cells, strict=True)
    }


def _activity(delta, events, mask):
    counters = {k: int(events[k][mask].sum()) for k in WORK}
    conditional = {}
    for field in ("eligible", "changed"):
        where = mask & events[field].astype(bool)
        require(not np.any(delta[~where]), "effect outside intervention")
        conditional[field] = float(delta[where].mean()) if where.any() else None
    return dict(counts=counters, conditional=conditional)


def summarize(records):
    require(len(records) == 40, "expected the complete panel")
    losses, support, events = (np.stack([r[j] for r in records]) for j in range(3))
    error = max(r.audit for r in records)
    require(
        losses.shape == (40, 5, 256)
        and losses.dtype == np.float64
        and np.isfinite(losses).all()
        and losses.min() >= 0.0
        and support.shape == losses.shape
        and support.dtype == np.bool_
        and events.shape == (40, 256)
        and events.dtype == EVENT
        and all(np.isfinite(r.audit) and 0 <= r.audit <= TOL for r in records),
        "invalid document trace",
    )
    exact, short = (events["gate"] == n for n in (0, 1))
    require(
        np.array_equal(events["active"], exact | short)
        and np.all(events["gate"] >= -1)
        and np.all(events["gate"] <= 1)
        and np.array_equal(events["affected"], losses[:, 0] != losses[:, 3]),
        "gate activity drift",
    )
    gains = (losses[:, 1:] - losses[:, :1]).transpose(0, 2, 1)
    residual = gains[:, :, 2] - (gains[:, :, 0] + gains[:, :, 1])
    require(not np.any(residual), "gates interacted at a target")
    result = paired(gains.reshape(20, 512, 4).mean(1))
    activity = {}
    for j, name in enumerate(CONTROLS):
        delta = gains[:, :, j]
        result["contrasts"][name]["support"] = _parts(
            delta, support[:, 0], support[:, j + 1], shared_gate=name != "recent"
        )
        if name in PERTURBATIONS:
            mask = (exact, short, exact | short)[j]
            require(
                np.array_equal(support[:, j + 1][~mask], support[:, 0][~mask]),
                "support changed on inactive gate",
            )
            activity[name] = _activity(delta, events, mask)

    confounds = {}
    for name in CONFOUNDS:
        flag = events[name].astype(bool)
        require(not np.any(flag & ~short), "distinct-count effect off short gate")
        confounds[name] = dict(count=int(flag.sum()), contribution=level(gains[:, :, 1] * flag))
    levels = {name: level(losses[:, j]) for j, name in enumerate(LEVELS)}
    return dict(
        levels=levels,
        **result,
        activity=activity,
        confounds=confounds,
        no_gate=int((events["gate"] == -1).sum()),
        audit=dict(
            error=float(error),
            max_interaction=float(np.abs(residual).max()),
            interaction=level(residual),
        ),
    )
