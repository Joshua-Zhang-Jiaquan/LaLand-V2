"""Use one fixed set of paired bootstrap draws across readers and policies."""

import numpy as np

from calibrated_cache.schema import AUDITS, DIAG, GAINS, WORK, cost
from calibrated_cache.stats import level
from ordinary_backoff import SOURCES, check
from ordinary_backoff.stats import weights
from single_backoff import DRAWS, READERS
from single_backoff.stats import compare

from . import CONTROLS, EFFECTS, PARTS, POLICIES


def control(items):
    """Recreate the published intact projection with the original per-document reductions."""
    check(len(items) == 240, "incomplete F2 evidence")
    names = ("calibrated", "constant", "redistributed")
    means = np.stack([np.stack([r[k] for k in names]).mean(1) for r in items])
    counts = {k: sum(r["work"][k] for r in items) for k in WORK}
    return dict(
        levels={k: level(x) for k, x in zip(CONTROLS, means.T, strict=True)},
        view=dict(
            counts=counts, cost=cost("intact", counts),
            contributions={k: level(np.array([r["gains"][k] for r in items])) for k in GAINS},
            audit=dict(zip(AUDITS, np.array([r["checks"] for r in items]).max(0).tolist(), strict=True)),
        ),
        diagnostic={k: sum(r["diagnostic"][k] for r in items) for k in DIAG},
    )


def joint(x, w):
    check(x.shape == (240, 9) and x.dtype == np.float64 and np.isfinite(x).all()
          and w.shape == (DRAWS, 120), "incomplete paired inputs")
    pairs = x.reshape(120, 2, 9).mean(1)
    boot = w @ pairs
    sd = boot.std(0, ddof=1)
    constant = (np.ptp(pairs.reshape(4, 30, 9), axis=1) == 0).all(0)
    sd[constant | (sd <= 1e-15)] = 0.
    center = pairs.mean(0)
    err = np.abs(boot - center)
    z = np.divide(err, sd, out=np.zeros_like(err), where=sd > 0)
    critical = float(np.quantile(z.max(1), .95, method="linear"))
    effects = {name: {} for name in EFFECTS}
    for j, col in enumerate(pairs.T):
        arm, contrast = divmod(j, len(EFFECTS))
        half = critical * sd[j]
        effects[EFFECTS[contrast]][PARTS[arm]] = dict(
            level(x[:, j]), scale=float(sd[j]),
            band95=[float(center[j] - half), float(center[j] + half)],
            ci95=np.quantile(boot[:, j], (.025, .975), method="linear").tolist(),
            positive=int((col > 1e-12).sum()), negative=int((col < -1e-12).sum()),
            ties=int((np.abs(col) <= 1e-12).sum()),
        )
    return critical, effects


def summarize(records):
    check(len(records) == 240, "missing documents")
    scores = np.stack([[r[k] for k in POLICIES] for r in records])
    votes = np.stack([r["votes"] for r in records])
    checks = np.array([r["checks"] for r in records])
    check(
        scores.shape == (240, 2, 3, 256) and scores.dtype == np.float64
        and np.isfinite(scores).all() and scores.min() >= 0
        and votes.shape == (240, 256) and votes.dtype == np.bool_
        and checks.shape == (240, 3, len(AUDITS)) and np.isfinite(checks).all(),
        "changed paired diagnostics",
    )
    w = weights()
    cells, columns = {}, []
    for name, mask in zip(PARTS, (np.ones_like(votes), votes, ~votes), strict=True):
        # Every contribution uses all targets, including the zero entries.
        per = np.where(mask[:, None, None, :], scores, 0.).mean(-1)
        adaptive, calibrated = per[:, 0], per[:, 1]
        equal = calibrated[:, 0] - calibrated[:, 1]
        columns.extend((equal, calibrated[:, 1] - calibrated[:, 2],
                        equal - (adaptive[:, 0] - adaptive[:, 1])))
        levels = {key: {r: level(row) for r, row in zip(READERS, arr.T, strict=True)}
                  for key, arr in zip(POLICIES, (adaptive, calibrated), strict=True)}
        cells[name] = dict(
            n=int(mask.sum()), by_domain=dict(zip(
                SOURCES, mask.reshape(4, 60, 256).sum((1, 2)).tolist(), strict=True)),
            **levels,
        )
        if name == "all":
            comparison = compare(calibrated, w)["effects"]
    critical, effects = joint(np.stack(columns, axis=1), w)
    return dict(
        cells=cells, critical=critical, effects=effects,
        relative={k: {p: comparison[k][p] for p in ("percent", "percent_ci95")}
                  for k in EFFECTS[:2]},
        audit={r: dict(zip(AUDITS, x.tolist(), strict=True))
               for r, x in zip(READERS, checks.max(0), strict=True)},
    )
