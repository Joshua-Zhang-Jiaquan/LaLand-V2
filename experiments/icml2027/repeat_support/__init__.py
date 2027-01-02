"""Descriptive, paired support decomposition for the four bounded readers against X."""

from math import fsum, isfinite

import numpy as np

READERS = ("L", "S", "F", "R")
DOMAINS = ("English", "Chinese", "math", "QA")
_PARTS = ("both", "sketch_only", "context_only", "neither")
BUCKETS = (*_PARTS, "repeated", "unseen", "total")
_SHAPE = (64, 256)
_N = 64 * 256
_COUNTS = (
    "count",
    "sketch_listed",
    "context_listed",
    "sketch_hits",
    "context_hits",
    "fixed",
    "regressed",
)
_MEANS = ("sketch_nll", "context_nll")
_VALUES = (*_MEANS, "loss_contribution", "net_contribution")
__all__ = ("summarize", "render", "READERS", "DOMAINS", "BUCKETS")


def _need(ok):
    if not ok:
        raise ValueError("inconsistent repeat-support input or summary")


def _near(a, b):
    _need(abs(a - b) <= 1e-12)


def _matrix(x, dtype):
    _need(type(x) is np.ndarray and x.shape == _SHAPE and x.dtype == dtype)
    if dtype == np.float64:
        _need(np.isfinite(x).all() and np.all(x >= 0.0))


def _masks(repeated, sketch, context):
    parts = {
        "both": repeated & sketch & context,
        "sketch_only": repeated & sketch & ~context,
        "context_only": repeated & ~sketch & context,
        "neither": repeated & ~sketch & ~context,
    }
    # Count memberships at every target, including targets outside the partition.
    _need(np.array_equal(np.sum(list(parts.values()), axis=0), repeated))
    return dict(**parts, repeated=repeated, unseen=~repeated, total=np.ones_like(repeated))


def _rows(loss, hit, listed, repeated, reader, ix):
    base, full = loss[reader][ix], loss["X"][ix]
    ok, correct = hit[reader][ix], hit["X"][ix]
    sketch, context = listed[reader][ix], listed["X"][ix]
    gap = base - full
    fixed, regressed = ~ok & correct, ok & ~correct
    rows = {}
    for key, mask in _masks(repeated[ix], sketch, context).items():
        n = int(mask.sum())
        gain, drop = int((fixed & mask).sum()), int((regressed & mask).sum())
        rows[key] = dict(
            count=n,
            sketch_listed=int((sketch & mask).sum()),
            context_listed=int((context & mask).sum()),
            sketch_nll=fsum(base[mask]) / n if n else None,
            context_nll=fsum(full[mask]) / n if n else None,
            loss_contribution=fsum(gap[mask]) / base.size,
            sketch_hits=int((ok & mask).sum()),
            context_hits=int((correct & mask).sum()),
            fixed=gain,
            regressed=drop,
            net_contribution=(gain - drop) / base.size,
        )
    return rows


def _check_row(row, size, key):
    _need(type(row) is dict and set(row) == set(_COUNTS + _VALUES))
    n = row["count"]
    _need(type(n) is int and 0 <= n <= size)
    _need(all(type(row[k]) is int and 0 <= row[k] <= n for k in _COUNTS))
    for k in _VALUES:
        if not n and k in _MEANS:
            _need(row[k] is None)
        else:
            _need(type(row[k]) is float and isfinite(row[k]))
    if key in _PARTS:
        _need(row["sketch_listed"] == (n if key in ("both", "sketch_only") else 0))
        _need(row["context_listed"] == (n if key in ("both", "context_only") else 0))
    if key == "unseen":
        _need(row["context_listed"] == 0)
    original, final = row["sketch_hits"], row["context_hits"]
    stable = original - row["regressed"]
    _need(stable == final - row["fixed"] and 0 <= stable and original + row["fixed"] <= n)
    _need(row["net_contribution"] == (final - original) / size)
    if n:
        _need(min(row["sketch_nll"], row["context_nll"]) >= 0.0)
        _near(row["loss_contribution"], (row["sketch_nll"] - row["context_nll"]) * n / size)
    else:
        _need(row["loss_contribution"] == 0.0)


def _merge(row, parts, divisor=1):
    # Disjoint target buckets add. Four equal-sized domains contribute one fourth each.
    for k in _COUNTS:
        _need(row[k] == sum(p[k] for p in parts))
    if row["count"]:
        for k in _MEANS:
            _near(row[k], fsum(p[k] * p["count"] for p in parts if p["count"]) / row["count"])
    _near(row["loss_contribution"], fsum(p["loss_contribution"] for p in parts) / divisor)
    _need(row["net_contribution"] == fsum(p["net_contribution"] for p in parts) / divisor)


def _check(summary):
    _need(type(summary) is dict and set(summary) == {"targets", "pooled", "domains"})
    _need(type(summary["targets"]) is int and summary["targets"] == _N)
    pooled, domains = summary["pooled"], summary["domains"]
    _need(type(domains) is dict and set(domains) == set(DOMAINS))
    for table, size in [(pooled, _N), *((domains[d], _N // 4) for d in DOMAINS)]:
        _need(type(table) is dict and set(table) == set(READERS))
        for r in READERS:
            rows = table[r]
            _need(type(rows) is dict and set(rows) == set(BUCKETS))
            for key in BUCKETS:
                _check_row(rows[key], size, key)
            _need(rows["total"]["count"] == size)
            _merge(rows["repeated"], [rows[k] for k in _PARTS])
            _merge(rows["total"], [rows["repeated"], rows["unseen"]])
            for key in ("repeated", "unseen", "total"):
                for field in ("count", "context_listed", "context_nll", "context_hits"):
                    _need(rows[key][field] == table["L"][key][field])
    for r in READERS:
        for key in BUCKETS:
            _merge(pooled[r][key], [domains[d][r][key] for d in DOMAINS], 4)


def summarize(loss, hit, listed, repeated):
    """Compare L, S, F and R with X on aligned 64 × 256 arrays in interleaved domain order.

    NLLs are conditional means. Contributions use every target in the scope as
    denominator. Positive values favor X for both NLL and correctness. A listed
    word is an explicit candidate. Hits can occur outside the explicit lists.
    """
    _matrix(repeated, np.bool_)
    for values, dtype in ((loss, np.float64), (hit, np.bool_), (listed, np.bool_)):
        _need(type(values) is dict and set(values) == set((*READERS, "X")))
        for x in values.values():
            _matrix(x, dtype)
    _need(not (listed["X"] & ~repeated).any())

    def scope(ix):
        return {r: _rows(loss, hit, listed, repeated, r, ix) for r in READERS}

    try:
        summary = dict(
            targets=_N,
            pooled=scope(slice(None)),
            domains={d: scope(slice(i, None, 4)) for i, d in enumerate(DOMAINS)},
        )
        _check(summary)
        for r, rows in summary["pooled"].items():
            total = rows["total"]
            _need(
                total["sketch_hits"] == int(hit[r].sum())
                and total["context_hits"] == int(hit["X"].sum())
            )
            _near(total["loss_contribution"], fsum(loss[r].flat) / _N - fsum(loss["X"].flat) / _N)
    except OverflowError as exc:
        raise ValueError("unsafe repeat-support reduction") from exc
    return summary


def render(summary):
    """Render pooled counts and signed contributions from a checked JSON summary."""
    _check(summary)
    lines = [
        "### Repeated-word support across 16,384 next tokens",
        "",
        "X is the full contextual reader. The first four groups partition repeated words "
        "by target membership in the explicit lists. A sketch can also list an unseen word "
        "through its native candidates.",
        "",
        "NLL is conditional on each group. Contributions use all 16,384 targets. Positive "
        "values favor X. A fix changes a wrong sketch answer to a correct X answer. "
        "A regression reverses that change. Hit contributions are in percentage points. "
        "These descriptive comparisons cannot isolate a causal effect of list membership.",
        "",
        "| Sketch | Group | Targets | Listed sketch / X | NLL sketch / X | Nats contributed "
        "| Correct sketch / X | Fixed / regressed | Hit contribution (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in READERS:
        for key in BUCKETS:
            row = summary["pooled"][r][key]

            def counts(a, b):
                return f"{row[a]:,} / {row[b]:,}"

            nll = f"{row['sketch_nll']:.4f} / {row['context_nll']:.4f}" if row["count"] else "—"
            lines.append(
                f"| {r} | {key.replace('_',' ')} | {row['count']:,} | "
                f"{counts('sketch_listed','context_listed')} | {nll} | "
                f"{row['loss_contribution']:+.6f} | {counts('sketch_hits','context_hits')} | "
                f"{counts('fixed','regressed')} | {100*row['net_contribution']:+.4f} |"
            )
    return "\n".join(lines) + "\n"
