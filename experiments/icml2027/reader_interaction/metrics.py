"""Four-reader contrasts for one authenticated development stop.

One family per panel includes all outcomes and all contrasts at that stop.
Bootstrap SDs are fixed over draws, so these are approximate simultaneous
intervals conditional on this training seed. No adjustment across panels,
widths or analyses. The revision outcomes measure distinct events.
"""

from math import isfinite

import numpy as np
from window_gain import ARMS, DRAWS, STRATA, fractions, paired, require

CONTRASTS = ("flat", "hierarchy", "architecture", "query", "interaction")
PANELS = {"ordinary": "rows", "constructed": "constructed", "revision": "trials"}


def _validate(packets):
    require(type(packets) is dict and set(packets) == set(ARMS), "wrong reader roster")
    cap = packets["F1"]["span"]
    require(type(cap) is int and cap in (65536, 131072, 262144, 524288), "wrong stage")
    for p in packets.values():
        require(
            type(p) is dict and p["split"] == "development" and p["retrieve"] is True
            and type(p["span"]) is int and p["span"] == cap,
            "expected one development stop",
        )
        for key in PANELS.values():
            rows = p[key]
            require(
                type(rows) is list and len(rows) == (256 if key == "rows" else 40),
                "incomplete panel",
            )
            for r in rows:
                require(
                    type(r) is dict and type(r["domain"]) is str
                    and type(r["id"]) is int and type(r["span"]) is int,
                    "invalid document identity",
                )
                if key == "trials":
                    require(
                        all(type(r[k]) is int and r[k] in (0, 1) for k in ("latest", "stale"))
                        and r["latest"] + r["stale"] <= 1,
                        "invalid or overlapping revision outcomes",
                    )
                else:
                    require(type(r["tokens"]) is int, "invalid target count")
                    for field in ("short", "long"):
                        v = r[field]["nll"]
                        require(type(v) is float and isfinite(v) and v > 0, "invalid NLL")
    for key in PANELS.values():
        # Checks ordered stratum/ID inventory, span and source commitments,
        # target suffix/bytes or trial gap, plus binary control flags.
        paired(packets, key, cap)
        rows = packets["F1"][key]
        require(len({r["source"] for r in rows}) == len(rows), "repeated panel source")


def _columns(packets, key):
    def values(get):
        return np.array([[get(r) for r in packets[a][key]] for a in ARMS], dtype=np.float64)

    if key == "trials":
        outcomes = dict(latest=values(lambda r: r["latest"]),
                        avoid_stale=values(lambda r: 1 - r["stale"]))
    else:
        short = values(lambda r: -r["short"]["nll"])
        full = values(lambda r: -r["long"]["nll"])
        outcomes = dict(short=short, full=full, gain=full - short)

    columns = {}
    for outcome, (f1, f2, h1, h2) in outcomes.items():
        flat, hierarchy = f2 - f1, h2 - h1
        contrasts = (flat, hierarchy, ((h1 - f1) + (h2 - f2)) / 2,
                     (flat + hierarchy) / 2, hierarchy - flat)
        for name, x in zip(CONTRASTS, contrasts, strict=True):
            columns[outcome, name] = x
    return columns


def _panel(packets, key):
    domains, n = (STRATA, 64) if key == "rows" else (STRATA[:2], 20)
    size = len(domains) * n
    columns = _columns(packets, key)
    x = np.stack(tuple(columns.values()), axis=1).reshape(len(domains), n, -1)
    means = x.mean(axis=(0, 1))
    strata = x.mean(axis=1)
    # Restore integer multiplicities exactly as in within_width. Reuse each
    # resample for every column, including both widths of each document.
    rng = np.random.Generator(np.random.PCG64(42))
    boot = np.zeros((DRAWS, len(columns)))
    for rows in x:
        counts = np.rint(n * fractions(n, rng))
        require((counts.sum(axis=1) == n).all(), "incomplete resample")
        boot += counts @ rows
    boot /= size
    require(np.isfinite(boot).all() and np.isfinite(means).all(), "nonfinite resample")

    # A contrast may differ by domain yet have exactly zero uncertainty under
    # stratified resampling. Do not standardize floating summation noise.
    fixed = (x == x[:, :1]).all(axis=(0, 1))
    boot[:, fixed] = means[fixed]
    error = boot - means
    sd = error.std(axis=0, ddof=1)
    require(np.isfinite(sd).all() and (sd[~fixed] > 0).all(), "unresolved dispersion")
    z = np.divide(error, sd, out=np.zeros_like(error), where=~fixed)
    critical = float(np.quantile(np.abs(z).max(axis=1), .95, method="linear"))
    band = means[:, None] + sd[:, None] * np.array([-critical, critical])
    ci = np.quantile(boot, [.025, .975], axis=0, method="linear").T
    require(np.isfinite(ci).all() and np.isfinite(band).all(), "invalid interval")

    outcomes = {}
    for j, (outcome, name) in enumerate(columns):
        outcomes.setdefault(outcome, {})[name] = dict(
            mean=float(means[j]),
            by_domain=dict(zip(domains, strata[:, j].tolist(), strict=True)),
            ci95=ci[j].tolist(),
            sd=float(sd[j]),
            simultaneous95=band[j].tolist(),
        )
    return dict(documents=size, critical=critical, outcomes=outcomes)


def compare(packets):
    """Accept one set of four within_width.analysis._read packets. Return aggregates only."""
    try:
        _validate(packets)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return {name: _panel(packets, key) for name, key in PANELS.items()}
    except (KeyError, TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError("invalid paired reader packets") from exc
