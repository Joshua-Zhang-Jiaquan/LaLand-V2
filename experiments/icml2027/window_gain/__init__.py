"""Matched development diagnostics on trainer-generated long-stage reports."""

import hashlib
import json

import numpy as np

ARMS = ("F1", "F2", "H1", "H2")
PAIRS = (("F2", "F1"), ("H2", "H1"), ("H1", "F2"))
STRATA = ("english", "chinese", "math", "qa")
DRAWS = 10000
TRIALS = (
    "candidate_hit",
    "shortlist_hit",
    "hit",
    "region_hit",
    "first",
    "exact",
    "removed",
    "latest",
    "stale",
    "unrelated",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def cases(rows, panel, cap):
    require(panel in ("rows", "constructed", "trials"), "unknown panel")
    ordinary = panel == "rows"
    domains, n = (STRATA, 64) if ordinary else (STRATA[:2], 20)
    fields = (
        ("source", "gap")
        if panel == "trials"
        else ("source", "suffix", "tokens", "bytes")
    )
    require(
        [(r["domain"], r["id"]) for r in rows]
        == [(d, i) for d in domains for i in range(n)],
        "unpaired or reordered cases",
    )
    require(all(r["span"] == (16384 if ordinary else cap) for r in rows), "wrong cap")
    values = []
    for r in rows:
        for key in ("source",) if panel == "trials" else ("source", "suffix"):
            v = r[key]
            require(
                type(v) is str
                and len(v) == 64
                and all(c in "0123456789abcdef" for c in v),
                "wrong commitment",
            )
        if panel == "trials":
            require(
                type(r["gap"]) is int
                and 0 < r["gap"] < cap
                and all(type(r[k]) is int and r[k] in (0, 1) for k in TRIALS),
                "invalid retrieval row",
            )
        else:
            require(
                r["tokens"] == 256 and type(r["bytes"]) is int and r["bytes"] > 0,
                "invalid targets",
            )
        values.append(tuple(r[k] for k in ("domain", "id", "span", *fields)))
    return digest(values)


def paired(reports, panel, cap):
    require(
        set(reports) == set(ARMS) and cap in (65536, 131072, 262144, 524288),
        "wrong arms or span",
    )
    pins = {cases(reports[a][panel], panel, cap) for a in ARMS}
    require(len(pins) == 1, "different cases within comparison")
    return pins.pop()


def fractions(n, rng):
    """One paired set of row frequencies per draw. Bound temporary memory."""
    sample = rng.integers(n, size=(DRAWS, n))
    counts = np.zeros((DRAWS, n), dtype=np.float64)
    np.add.at(counts, (np.arange(DRAWS)[:, None], sample), 1)
    return counts / n


def summary(x, boot, domains):
    interval = np.quantile(boot, (0.025, 0.975))
    return dict(
        mean=float(x.mean()),
        ci95=interval.tolist(),
        by_domain=dict(zip(domains, x.mean(axis=1).tolist(), strict=True)),
    )


def language(reports, panel, cap):
    require(panel in ("rows", "constructed"), "wrong language panel")
    pin = paired(reports, panel, cap)
    domains, n = (STRATA, 64) if panel == "rows" else (STRATA[:2], 20)
    rng = np.random.default_rng(42)
    weights = [fractions(n, rng) for _ in domains]
    methods = {}
    for metric in ("nll", "first", "accuracy", "first_accuracy"):
        # Indices are stratum, document, reader, context. All comparisons pair before sampling.
        x = np.asarray(
            [
                [[r[k][metric] for k in ("short", "long")] for r in reports[a][panel]]
                for a in ARMS
            ],
            dtype=np.float64,
        )
        require(
            np.isfinite(x).all()
            and (x >= 0).all()
            and ((x <= 1).all() if "accuracy" in metric else (x > 0).all()),
            "bad metric",
        )
        x = x.transpose(1, 0, 2).reshape(len(domains), n, 4, 2)
        sign = 1 if "accuracy" in metric else -1
        z = {}
        for i, arm in enumerate(ARMS):
            z[arm + "_4k"] = x[:, :, i, 0]
            z[arm + "_full"] = x[:, :, i, 1]
            z[arm + "_gain"] = sign * (x[:, :, i, 1] - x[:, :, i, 0])
        for left, right in PAIRS:
            prefix = left + "_vs_" + right
            for suffix in ("_4k", "_full", "_gain"):
                z[prefix + suffix] = (1 if suffix == "_gain" else sign) * (
                    z[left + suffix] - z[right + suffix]
                )
        values = np.stack(list(z.values()), axis=-1)
        boot = sum(w @ v for w, v in zip(weights, values, strict=True)) / len(domains)
        methods[metric] = {
            name: summary(column, boot[:, i], domains)
            for i, (name, column) in enumerate(z.items())
        }
    return dict(
        cases=pin,
        targets=digest(
            [
                [r[k] for k in ("domain", "id", "suffix", "tokens", "bytes")]
                for r in reports["F1"][panel]
            ]
        ),
        documents=n * len(domains),
        suffix=256,
        cap=16384 if panel == "rows" else cap,
        metrics=methods,
    )


def retrieval(reports, cap):
    pin = paired(reports, "trials", cap)

    def count(rows):
        counts = {k: sum(r[k] for r in rows) for k in TRIALS}
        require(
            counts["hit"] <= counts["shortlist_hit"] <= counts["candidate_hit"],
            "invalid route",
        )
        return dict(
            **counts,
            n=len(rows),
            min_gap=min(r["gap"] for r in rows),
            net=counts["exact"] - counts["removed"],
        )

    results = {}
    for arm in ARMS:
        items = reports[arm]["trials"]
        results[arm] = dict(
            all=count(items),
            **{d: count([r for r in items if r["domain"] == d]) for d in STRATA[:2]},
        )
    return dict(cases=pin, cap=cap, arms=results)


def analyze(reports, cap):
    return dict(
        constructed=language(reports, "constructed", cap),
        ordinary=language(reports, "rows", cap),
        injected=retrieval(reports, cap),
        draws=DRAWS,
        seed=42,
        contrasts="positive favors left or longer, loss in nats per target, accuracy in fractions",
    )
