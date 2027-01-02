"""Six unconditional contrasts under a common stratified pair draw."""

import numpy as np

from archive_calibration.stats import level
from remote_value.stats import _parts
from short_report_262 import require
from window_gain import fractions

from . import ACTIONS, CELLS, CHECKS, CONTROLS, GATES, LENGTHS, LEVELS, TOL, decisions
from .observe import EVENT


def paired(matrix):
    require(
        matrix.shape == (20, 6) and matrix.dtype == np.float64 and np.isfinite(matrix).all(),
        "expected six effects on twenty matched pairs",
    )
    rng = np.random.Generator(np.random.PCG64(42))
    boot = (fractions(10, rng) @ matrix[:10] + fractions(10, rng) @ matrix[10:]) / 2
    require(boot.shape == (10000, 6), "wrong draw count")
    errors = np.abs(boot - matrix.mean(0))
    sd = boot.std(0, ddof=1)
    constant = (np.ptp(matrix.reshape(2, 10, 6), axis=1) == 0).all(0)
    sd[constant | (sd <= 1e-15)] = 0.0
    scaled = np.divide(errors, sd, out=np.zeros_like(errors), where=sd > 0)
    critical = float(np.quantile(scaled.max(1), 0.95))
    contrasts = {}
    for j, k in enumerate(CONTROLS):
        x = matrix[:, j]
        positive = int((x > 1e-12).sum())
        excluded = min(positive, 3)
        mu, scale = float(x.mean()), float(sd[j])
        contrasts[k] = dict(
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


def _mass(events, mask, delta):
    """Mass is already discounted by the intact posterior's copy fraction."""
    mass = events["mass"] * mask[..., None]
    charge = mass.sum(2)
    accepted = events["hit"] * mask
    eligible = (events["selected_remote"] > 0) & mask
    require(
        np.array_equal(eligible, charge > 0.0)
        and (accepted <= charge + TOL).all()
        and not np.any(delta[~eligible]),
        "charge or eligibility error",
    )
    r, l = accepted > 0.0, events["local"] > 0.0
    cells = {}
    for k, flag in zip(CELLS, (r & l, r & ~l, ~r & l, ~r & ~l), strict=True):
        active = eligible & flag
        gain = delta * active
        cells[k] = dict(
            count=int(active.sum()),
            contribution=level(gain),
            benefit=float(np.maximum(gain, 0.0).mean()),
            cost=float(np.minimum(gain, 0.0).mean()),
            better=int((gain > 1e-12).sum()),
            worse=int((gain < -1e-12).sum()),
        )
    return dict(
        active=int(mask.sum()),
        eligible=int(eligible.sum()),
        votes=int(events["selected_remote"][mask].sum()),
        per_target=level(charge),
        on_target=level(accepted),
        per_eligible=float(charge[eligible].mean()) if eligible.any() else None,
        by_length={k: level(mass[:, :, i]) for i, k in enumerate(LENGTHS)},
        cells=cells,
    )


def summarize(records):
    require(len(records) == 40, "incomplete panel")
    losses, support, events = (np.stack([r[j] for r in records]) for j in range(3))
    require(
        losses.shape == (40, 7, 256)
        and losses.dtype == np.float64
        and np.isfinite(losses).all()
        and losses.min() >= 0.0
        and support.shape == losses.shape
        and support.dtype == np.bool_
        and events.shape == (40, 256)
        and events.dtype == EVENT
        and np.isin(events["gate"], (-1, 0, 1)).all()
        and all(
            np.isfinite(events[k]).all() and events[k].min() >= 0
            for k in ("mass", "hit", "local", "previous")
        ),
        "invalid observations",
    )
    gates = events["gate"]
    short, exact = gates == 1, gates == 0
    require(
        not np.any(events["mass"][~short, :3])
        and not np.any(events["mass"][~exact, 3])
        and not np.any(events["weight"][~short])
        and np.array_equal(support[:, 0], (events["hit"] + events["local"]) > 0),
        "wrong gate or target support",
    )
    gains = (losses[:, 1:] - losses[:, :1]).transpose(0, 2, 1)
    residual = gains[:, :, 4:] - (gains[:, :, :2] + gains[:, :, 2:4])
    require(not np.any(residual), "cross-gate interaction")
    result = paired(gains.reshape(20, 512, 6).mean(1))
    activity = {}
    for i, (gate, mask) in enumerate(zip(GATES, (short, exact, short | exact), strict=True)):
        eligible = mask & (events["selected_remote"] > 0)
        activity[gate] = _mass(events, mask, gains[:, :, 2 * i])
        for j in (2 * i, 2 * i + 1):
            current = support[:, j + 1]
            delta = gains[:, :, j]
            require(
                not np.any(delta[~eligible])
                and np.array_equal(current[~eligible], support[:, 0][~eligible]),
                "nonzero off-gate change",
            )
            if j % 2 == 0:
                require(
                    np.array_equal(current[eligible], events["local"][eligible] > 0.0)
                    and np.all(delta[events["hit"] == 0.0] <= TOL),
                    "wrong abstention support or miss",
                )
            result["contrasts"][CONTROLS[j]]["support"] = _parts(
                delta, support[:, 0], current, shared_gate=(j % 2 == 1)
            )
    changed = events["weight"]
    previous = events["previous"] - losses[:, 0]
    require(
        np.max(abs(previous[~changed] - gains[:, :, 5][~changed]), initial=0.0) <= TOL,
        "unexpected off-interpolation effect",
    )
    sensitivity = dict(
        count=int(changed.sum()),
        original=level(previous * changed),
        rotate=level(gains[:, :, 1] * changed),
        abstain=level(gains[:, :, 0] * changed),
    )
    require(
        all(
            set(r.audit) == set(CHECKS) and all(0 <= v <= TOL for v in r.audit.values())
            for r in records
        ),
        "failed numerical checks",
    )
    audit = {k: float(max(r.audit[k] for r in records)) for k in CHECKS}
    audit["interaction"] = {
        k: float(np.max(np.abs(residual[:, :, j]))) for j, k in enumerate(ACTIONS)
    }
    levels = {k: level(losses[:, i]) for i, k in enumerate(LEVELS)}
    return dict(levels=levels, **result, activity=activity, sensitivity=sensitivity, audit=audit)
