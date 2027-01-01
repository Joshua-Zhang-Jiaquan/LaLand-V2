"""One-reader ordinary development effects. Only summarize() needs NumPy.

Each of the four domains contributes 64 whole documents. All ten arm/width
comparisons and their five long-minus-short changes share resampling indices.
Positive effects are decreases in NLL, in nats per predicted token. Intervals
are paired pointwise percentiles conditional on the panel and training seed.
"""

from math import fsum, isclose, isfinite, ulp

DOMAINS = ("english", "chinese", "math", "qa")
_WIDTHS = ("short", "long")
_PARTS = ("live", "state_only", "bias_only", "neither")
SCORES = _PARTS + tuple(k + "_no_pointer" for k in _PARTS)
# The losses on the left enter positively. Interaction = total - state - bias.
_TERMS = {
    "total": (("neither",), ("live",)),
    "state": (("neither",), ("state_only",)),
    "bias": (("neither",), ("bias_only",)),
    "interaction": (("state_only", "bias_only"), ("neither", "live")),
    "no_pointer": (("neither_no_pointer",), ("live_no_pointer",)),
}
GAINS = tuple(_TERMS)
_GROUPS = (*_WIDTHS, "change")
_BOOT = dict(seed=42, draws=10000, generator="PCG64", per_domain=64)


def _need(ok):
    if not ok:
        raise ValueError("inconsistent paired correction evidence")


def _keys(data, fields):
    _need(
        type(data) is dict
        and data.keys() == set(fields)
        and all(type(k) is str for k in data)
    )


def _number(x):
    _need(type(x) is float and isfinite(x))
    return x


def _equal(a, b, scale=1.0):
    _need(isclose(a, b, rel_tol=1e-12, abs_tol=max(2e-12, 8 * ulp(scale))))


def _pointers(x):
    _need(
        x["live_no_pointer"] == x["state_only_no_pointer"]
        and x["bias_only_no_pointer"] == x["neither_no_pointer"]
    )


def _inputs(rows):
    _need(type(rows) is list and len(rows) == 256)
    for i, row in enumerate(rows):
        _keys(row, ("domain", "id", *_WIDTHS))
        _need(
            type(row["domain"]) is str
            and row["domain"] == DOMAINS[i // 64]
            and type(row["id"]) is int
            and row["id"] == i % 64
        )
        for key in _WIDTHS:
            x = row[key]
            _keys(x, SCORES)
            _need(all(_number(v) > 0 for v in x.values()))
            _pointers(x)


def _effects(row, width, name):
    """Return positive and negative loss terms without pre-averaging."""
    pos, neg = _TERMS[name]
    if width == "change":
        return (
            [row["long"][k] for k in pos] + [row["short"][k] for k in neg],
            [row["long"][k] for k in neg] + [row["short"][k] for k in pos],
        )
    return [row[width][k] for k in pos], [row[width][k] for k in neg]


def _delta(pos, neg):
    return fsum((*pos, *(-v for v in neg)))


def _means(x):
    return dict(
        mean=fsum(x) / 256,
        by_domain={
            d: fsum(x[i * 64 : (i + 1) * 64]) / 64 for i, d in enumerate(DOMAINS)
        },
    )


def _intervals(columns):
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(42))
    data = np.asarray(columns, dtype=np.float64).T
    draws = np.zeros((10000, len(columns)), dtype=np.float64)
    # Build one domain's multiplicities at a time, avoiding a 10000×256×15 cube.
    for i in range(4):
        ids = rng.integers(64, size=(10000, 64))
        weights = np.zeros((10000, 64), dtype=np.float64)
        np.add.at(weights, (np.arange(10000)[:, None], ids), 1 / 256)
        draws += weights @ data[i * 64 : (i + 1) * 64]
        del ids, weights
    return np.quantile(draws, (0.025, 0.975), axis=0, method="linear").T.tolist()


def summarize(rows):
    """Return only aggregate loss levels, paired gains and their paired changes."""
    _inputs(rows)
    losses = {
        w: {k: _means([row[w][k] for row in rows]) for k in SCORES} for w in _WIDTHS
    }
    columns = {
        (w, k): [_delta(*_effects(row, w, k)) for row in rows]
        for w in _GROUPS
        for k in GAINS
    }
    gains = {w: {} for w in _GROUPS}
    for ((w, k), v), ci in zip(
        columns.items(), _intervals(list(columns.values())), strict=True
    ):
        p, n = sum(x > 0 for x in v), sum(x < 0 for x in v)
        gains[w][k] = dict(
            **_means(v), ci95=ci, positive=p, negative=n, tied=256 - p - n
        )
    return check(dict(documents=256, bootstrap=dict(_BOOT), losses=losses, gains=gains))


def _values(row, signed):
    extras = ("positive", "negative", "tied", "ci95") if signed else ()
    _keys(row, ("mean", "by_domain", *extras))
    _keys(row["by_domain"], DOMAINS)
    m = _number(row["mean"])
    domains = [_number(row["by_domain"][k]) for k in DOMAINS]
    _equal(m, fsum(domains) / 4, max(map(abs, domains)))
    if not signed:
        _need(min(m, *domains) > 0)
        return [m, *domains]
    counts = [row[k] for k in extras[:3]]
    _need(all(type(c) is int and 0 <= c <= 256 for c in counts) and sum(counts) == 256)
    ci = row["ci95"]
    _need(type(ci) is list and len(ci) == 2 and _number(ci[0]) <= _number(ci[1]))
    for s, count in zip((1, -1), counts[:2]):
        need = sum(s * v > 0 for v in domains)
        _need(need <= count <= 252 + need)
        if not count:
            _need(all(s * v <= 0 for v in (m, *ci)))
        if count == 256:
            _need(min(s * v for v in (m, *ci)) > 0)
    if not counts[0] or not counts[1]:
        _need((m == 0) == (counts[2] == 256))
    return [m, *domains]


def _support(total, terms):
    """A signed sum needs a supporting document in at least one summand."""
    for a, b in (("positive", "negative"), ("negative", "positive")):
        _need(total[a] <= sum(t[a] for t in terms))
        for t in terms:
            _need(t[a] <= total[a] + sum(other[b] for other in terms if other is not t))


def check(summary):
    """Verify public identities and necessary bounds, returning the validated dict.

    Exact counts, ties, identities of documents and bootstrap quantiles require
    independent reproduction from the original paired rows.
    """
    _keys(summary, ("documents", "bootstrap", "losses", "gains"))
    _need(type(summary["documents"]) is int and summary["documents"] == 256)
    boot = summary["bootstrap"]
    _keys(boot, _BOOT)
    _need(all(type(boot[k]) is type(v) and boot[k] == v for k, v in _BOOT.items()))
    losses, gains = summary["losses"], summary["gains"]
    _keys(losses, _WIDTHS)
    _keys(gains, _GROUPS)
    levels = [{w: {} for w in _WIDTHS} for _ in range(5)]
    for w, column in losses.items():
        _keys(column, SCORES)
        _pointers(column)
        for k, score in column.items():
            for level, value in zip(levels, _values(score, False), strict=True):
                level[w][k] = value
    for w, column in gains.items():
        _keys(column, GAINS)
        for k, score in column.items():
            for level, value in zip(levels, _values(score, True), strict=True):
                pos, neg = _effects(level, w, k)
                _equal(value, _delta(pos, neg), max(*pos, *neg))
            # Each row can appear at most 64 times in a stratified draw.
            pos, neg = _effects(levels[0], w, k)
            lo, hi = score["ci95"]
            _need(-64 * fsum(neg) <= lo <= hi <= 64 * fsum(pos))
        _support(column["total"], [column[k] for k in ("state", "bias", "interaction")])
    for k in GAINS:
        _support(gains["long"][k], [gains["short"][k], gains["change"][k]])
    return summary
