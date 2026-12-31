"""Paired comparisons of token losses on the registered 4K development panel.

The caller authenticates the ordered texts, likelihoods and overlay before
aggregation. No model imports or per-document outputs are needed here.
"""

from math import log

import numpy as np

BYTES = dict(english=4479, chinese=3867, math=3721, qa=3245)
READERS = ("F2", "F2_off", "Qwen")
RULES = ("base", "fixed", "static", "posterior")
DRAWS, SEED = 10000, 42


def _panel(meta, terms):
    if (
        not isinstance(meta, list)
        or len(meta) != 16
        or any(
            not isinstance(m, dict)
            or type(m.get("domain")) is not str
            or m["domain"] not in BYTES
            or type(m.get("nbytes")) is not int
            or not 0 < m["nbytes"] <= BYTES[m["domain"]]
            for m in meta
        )
    ):
        raise ValueError("invalid document metadata")
    sizes = np.array([m["nbytes"] for m in meta])
    groups = [[i for i, m in enumerate(meta) if m["domain"] == d] for d in BYTES]
    if any(len(g) != 4 for g in groups) or sizes[groups].sum(1).tolist() != list(
        BYTES.values()
    ):
        raise ValueError("wrong domain counts or byte totals")
    if not isinstance(terms, dict) or set(terms) != set(READERS):
        raise ValueError("wrong reader inventory")
    columns = []
    for reader in READERS:
        methods = terms[reader]
        if not isinstance(methods, dict) or set(methods) != set(RULES):
            raise ValueError("wrong method inventory")
        for rule in RULES:
            x = methods[rule]
            if (
                type(x) is not np.ndarray
                or x.dtype != np.float64
                or x.shape != (16, 256)
                or not np.isfinite(x).all()
                or x.min() < (0.0 if rule == "base" else -1e-12)
            ):
                raise ValueError("invalid per-token losses")
            columns.append(x.mean(axis=1))
    nats = np.column_stack(columns)
    if not (nats > 0).all() or not np.isfinite(nats).all():
        raise ValueError("invalid document totals")
    return np.asarray(groups), sizes, nats


def _estimates(groups, sizes, nats):
    """Keep every model and intervention on exactly the same resampled texts."""
    bits = nats * (256 / log(2))

    def rates(indices):
        return bits[indices].sum(-2) / sizes[indices].sum(-1)[..., None]

    domain = rates(groups)
    omitted = np.stack(
        [np.mean([rates(g[g != i]) for g in groups], axis=0) for i in range(16)]
    )
    slots = np.random.default_rng(SEED).integers(4, size=(DRAWS, 4, 4))
    draws = groups[np.arange(4)[None, :, None], slots]
    sampled = rates(draws).mean(1)
    # Count signs before conversion to bits to preserve exact ties.
    rows = np.vstack((nats, domain, domain.mean(0), omitted, sampled))
    return {
        r: {k: rows[:, i * len(RULES) + j] for j, k in enumerate(RULES)}
        for i, r in enumerate(READERS)
    }


def _signs(x):
    return dict(
        positive=int((x > 0).sum()),
        negative=int((x < 0).sum()),
        ties=int((x == 0).sum()),
    )


def _describe(v):
    docs, domains, mean, omitted, samples = np.split(v, [16, 20, 21, 37])
    return dict(
        mean=float(mean[0]),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        by_domain=dict(zip(BYTES, domains.tolist(), strict=True)),
        **_signs(docs),
        leave_one_out=dict(
            min=float(omitted.min()), max=float(omitted.max()), **_signs(omitted)
        ),
    )


def _table(rows):
    return {k: _describe(v) for k, v in rows.items()}


def _compare(scores):
    gains = {r: {k: v["base"] - v[k] for k in RULES[1:]} for r, v in scores.items()}
    gaps = {k: scores["F2"][k] - scores["Qwen"][k] for k in RULES}
    pointer = {k: scores["F2_off"][k] - scores["F2"][k] for k in RULES}
    narrowing = {k: gains["F2"][k] - gains["Qwen"][k] for k in RULES[1:]}
    changed = {r: v["fixed"] - v["posterior"] for r, v in scores.items()}
    changed["narrowing"] = changed["F2"] - changed["Qwen"]
    # Verify both definitions for every document, domain, omission and draw.
    for k, value in (*narrowing.items(), ("fixed_to_posterior", changed["narrowing"])):
        before, after = (
            ("fixed", "posterior") if k == "fixed_to_posterior" else ("base", k)
        )
        if not np.allclose(value, gaps[before] - gaps[after], atol=1e-12, rtol=1e-12):
            raise ValueError("gain difference disagrees with change in gap")
    effects = _table(narrowing)
    return dict(
        documents=16,
        target_bytes=sum(BYTES.values()),
        method="equal-domain-ratio-of-sums",
        units="bits per UTF-8 target byte",
        draws=DRAWS,
        seed=SEED,
        signs=dict(
            gains="base minus enhanced",
            gaps="F2 minus Qwen, positive favors Qwen",
            narrowing="F2 gain minus Qwen gain, positive favors F2 relative improvement",
            fixed_to_posterior="fixed minus posterior, narrowing is F2 change minus Qwen change",
            pointer_gain="F2_off minus F2, positive favors the trained pointer",
        ),
        scores={r: _table(v) for r, v in scores.items()},
        gains={r: _table(v) for r, v in gains.items()},
        gaps=_table(gaps),
        narrowing=effects,
        fixed_to_posterior=_table(changed),
        pointer_gain=_table(pointer),
        primary="narrowing.posterior",
        evidence_of_narrowing=effects["posterior"]["ci95"][0] > 0,
    )


def summarize(meta, terms):
    """Return paired development statistics without any individual examples."""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _compare(_estimates(*_panel(meta, terms)))
        except FloatingPointError as error:
            raise ValueError("nonfinite arithmetic") from error
