"""Paired losses for one view length, conditional on a single trained seed."""

import numpy as np

from mass_floor import stats
from restart_audit import check
from .reader import Reader, STOP

POLICIES = ("buffer", "cap", "proposal", "line", "projected", "uncapped")
HYPOTHESES = ("buffer", "cap", "proposal", "line", "truncated", "exchanged")


def score(postings, cut, ids, base, old):
    """Observe the same causal history and neural scores as the verified parent."""
    check(len(postings) == len(base) == 256 and len(ids) >= 4096, "wrong horizon")
    out = {k: np.empty(256, np.float64) for k in ("line", "projected")}
    clips = {}
    for name in out:
        r = Reader(line=name == "line")
        stopped, blocked, components = 0, 0, 0
        for i, row in enumerate(postings):
            stopped += r.allowance <= STOP
            p = r.predict(row, cut)
            blocked += p.constraints > 0
            components += p.constraints
            y, nll = int(ids[i - 256]), float(base[i])
            if name == "projected":
                for k, source in (
                    ("uncapped", p.target),
                    ("proposal", p.child),
                    ("buffer", p.child.buffered),
                ):
                    check(source.loss(y, nll) == old[k][i], "prior changed")
            r, out[name][i] = p.observe(y, nll)
        clips[name] = dict(stops=stopped, bounded=blocked, constraints=components)
    for k in POLICIES:
        if k not in out:
            out[k] = old[k]
    return out, clips


def blocked_view(original):
    """On the historical panel the shortened view has no matches outside B."""
    values = dict.fromkeys(POLICIES, original[0]["buffer"])
    clips = {k: dict(stops=0, bounded=0, constraints=0) for k in ("line", "projected")}
    return values, clips


def aggregate(groups, *, development):
    size = 20 if development else 36
    check(
        type(development) is bool
        and len(groups) == 2 * size
        and all(len(x) == 3 for x in groups),
        "missing view",
    )
    loss = {}
    for k in POLICIES:
        x = np.array([[v[0][k] for v in g] for g in groups])
        check(
            x.dtype == np.float64
            and x.shape == (2 * size, 3, 256)
            and np.isfinite(x).all()
            and x.min() >= 0,
            "invalid loss",
        )
        loss[k] = x.reshape(size, 2, 3, 256)
    check(
        np.array_equal(loss["buffer"], np.repeat(loss["buffer"][:, :, :1], 3, axis=2)),
        "different near views",
    )
    estimate = stats._estimator(size)
    levels = {}
    for k, values in loss.items():
        spans = stats._worst(values - loss["buffer"])
        if k != "uncapped":
            check(spans.max() <= stats.LIMIT, "excess in at least one span")
        levels[k] = {}
        for j, view in enumerate(stats.VIEWS):
            peak = spans[:, :, j]
            row = dict(
                nll=float(values[:, :, j].mean()),
                worst=float(peak.max()),
                above=int((peak > stats.LIMIT).sum()),
            )
            if k in ("line", "projected"):
                for field in ("stops", "bounded", "constraints"):
                    count = [g[j][1][k][field] for g in groups]
                    check(
                        all(
                            type(n) is int
                            and 0 <= n <= (1024 if field == "constraints" else 256)
                            for n in count
                        ),
                        "bad count",
                    )
                    row[field] = sum(count)
            levels[k][view] = row

    proposed = loss["projected"]
    differences = {}
    centered = []
    for k in (*HYPOTHESES, "uncapped"):
        other = (
            proposed[:, :, stats.VIEWS.index(k)]
            if k in stats.VIEWS
            else loss[k][:, :, 0]
        )
        delta = (other - proposed[:, :, 0]).mean((1, 2))
        effect, boot = estimate(delta)
        positive = np.flatnonzero(delta > stats.EPS)
        drop = positive[np.argsort(-delta[positive], kind="stable")[:3]]
        effect["removed"] = len(drop)
        effect["without_largest"] = float(np.delete(delta, drop).mean())
        differences[k] = effect
        if k in HYPOTHESES:
            centered.append(np.abs(boot - effect["mean"]))
    margin = float(np.quantile(np.max(centered, axis=0), 0.95))
    for k in HYPOTHESES:
        mean = differences[k]["mean"]
        differences[k]["band"] = [mean - margin, mean + margin]
    wins = [k for k in HYPOTHESES if differences[k]["band"][0] > 0]
    return dict(
        pairs=size,
        targets=size * 512,
        levels=levels,
        contrasts=differences,
        simultaneous_radius=margin,
        criteria=(
            dict(joint=len(wins) == 6, distant={"truncated", "exchanged"} <= set(wins))
            if development
            else None
        ),
    )
