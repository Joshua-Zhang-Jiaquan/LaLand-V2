"""Paired loss accounting for bounded lists on the reused development panel.

The upstream projection must check target alignment, the listed IDs and equality
of J, split and X on explicit target hits. Losses and the repeat mask alone cannot
identify which targets were explicitly listed.
"""

from hashlib import sha256
import json
from math import fsum, isfinite

import numpy as np

from width_trial import _bootstrap, _check, _DOMAINS, _DRAWS, _keys, _SEED

READERS = tuple("LSFR")
PATHS = ("X", *(b + suffix for b in READERS for suffix in ("", "_J", "_split", "_C")))
CONTRASTS = ("B-C", "C-X", "dominance", "C-J", "J-split", "split-X", "repeat", "unseen")
LABELS = tuple((b, k) for b in READERS for k in CONTRASTS)
__all__ = ["summarize", "validate", "render", "READERS", "PATHS", "CONTRASTS", "LABELS"]
_GROUPS = ("total", "repeat", "unseen")
_FLOOR = -1e-5
_SPREAD = 1e-10
_META = dict(documents=64, targets=16384, seed=_SEED, draws=_DRAWS, primary="S")


def _matrix(x, dtype):
    _check(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
           and x.shape == (64, 256) and x.dtype == dtype,
           "expected an aligned 64 by 256 float64 loss or Boolean repeat mask")
    x = np.ascontiguousarray(x)
    if dtype == np.float64:
        _check(np.isfinite(x).all() and x.min() >= _FLOOR, "invalid NLL or rounding error")
    return x


def _scope(loss, repeated, ix):
    masks = (np.ones_like(repeated[ix]), repeated[ix], ~repeated[ix])
    result = {}
    for name, panel in loss.items():
        rows = result[name] = {}
        for group, mask in zip(_GROUPS, masks, strict=True):
            y = panel[ix][mask]
            n = int(y.size)
            total = fsum(y)
            rows[group] = dict(count=n, nll=total/n if n else None, contribution=total/mask.size,
                               negative_count=int(np.count_nonzero(y < 0)),
                               minimum=float(y.min()) if n else None)
    return result


def _vectors(loss, repeated):
    x = loss["X"]
    for b in READERS:
        c, j, split = (loss[b + suffix] for suffix in ("_C", "_J", "_split"))
        scoring, residual = loss[b] - c, c - x
        clip, partition, gap = c - j, j - split, split - x
        old, new = np.where(repeated, gap, 0.), np.where(repeated, 0., gap)
        _check(np.array_equal(old + new, gap)
               and np.allclose(scoring + residual, loss[b] - x, rtol=0, atol=2e-12)
               and np.allclose(clip + partition + gap, residual, rtol=0, atol=2e-12),
               "target accounting failed")
        for delta in (scoring, residual, scoring - residual, clip, partition, gap, old, new):
            yield delta.mean(axis=1)


def _decisions(rows):
    def positive(e):
        return (not e["descriptive"] and e["mean"] >= .01
                and e["simultaneous"][0] > 0.)

    result = {}
    for b in READERS:
        effects = {e["contrast"]: e for e in rows if e["reader"] == b}
        score, residual, dom = (effects[k] for k in CONTRASTS[:3])
        priority = "unresolved"
        if not dom["descriptive"]:
            if positive(score) and dom["simultaneous"][0] > 0.:
                priority = "scoring"
            elif positive(residual) and dom["simultaneous"][1] < 0.:
                priority = "coverage"
        retained = not residual["descriptive"] and residual["simultaneous"][1] < .05
        result[b] = dict(priority=priority, approximate_retention=retained)
    return result


def _digest(summary):
    raw = {k: v for k, v in summary.items() if k != "sha256"}
    encoded = json.dumps(raw, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def summarize(loss, repeated):
    """Reduce 17 FP64 NLL arrays and one Boolean mask. Domain index is row modulo four.

    The caller authenticates panel identity and repeat counts. Tiny negative NLLs
    are included unchanged in every point estimate and interval.
    """
    _keys(loss, PATHS)
    rep = _matrix(repeated, np.bool_)
    values = {k: _matrix(loss[k], np.float64) for k in PATHS}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            stacks = np.stack([values[b + "_split"][~rep] for b in READERS])
            spread = float(np.ptp(stacks, axis=0).max(initial=0.))
            _check(spread <= _SPREAD, "split projections disagree on unseen targets")
            groups = dict(pooled=_scope(values, rep, slice(None)),
                          domains={d: _scope(values, rep, slice(i, None, 4))
                                   for i, d in enumerate(_DOMAINS)})
            docs = np.column_stack(tuple(_vectors(values, rep)))
            _check(docs.shape == (64, 32) and np.isfinite(docs).all(), "invalid document effects")
            critical, effects = _bootstrap(docs, len(LABELS))
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("unrepresentable loss or gain") from error
    for (reader, key), row in zip(LABELS, effects, strict=True):
        row.update(reader=reader, contrast=key)
    stats = dict(**_META, groups=groups, unseen_max_spread=spread, critical=critical,
                 effects=effects, decisions=_decisions(effects))
    stats["sha256"] = _digest(stats)
    validate(stats)
    return stats


def _number(x):
    return type(x) is float and isfinite(x)


def _near(x, y):
    _check(abs(x - y) <= 2e-12, "inconsistent group or contrast accounting")


def _merge(row, parts, divisor):
    for k in ("count", "negative_count"):
        _check(row[k] == sum(t[k] for t in parts), "group totals disagree")
    _near(row["contribution"], fsum(t["contribution"] for t in parts)/divisor)
    minima = [p["minimum"] for p in parts if p["count"]]
    _check(row["minimum"] == min(minima, default=None), "inconsistent minimum")


def _validate_scope(scope, size, spread):
    _keys(scope, PATHS)
    for path in PATHS:
        g = scope[path]
        _keys(g, _GROUPS)
        _check(g["total"]["count"] == size, "wrong denominator")
        for key in _GROUPS:
            r = g[key]
            _keys(r, ("count", "nll", "contribution", "negative_count", "minimum"))
            n, bad, low = r["count"], r["negative_count"], r["minimum"]
            _check(type(n) is int and n == scope["X"][key]["count"]
                   and type(bad) is int and 0 <= bad <= n <= size
                   and _number(r["contribution"]), "bad group count or contribution")
            if n:
                _check(_number(low) and _number(r["nll"]) and _FLOOR <= low <= r["nll"] + 2e-12
                       and (bad > 0) == (low < 0), "bad group minimum or NLL")
                _near(r["contribution"], r["nll"] * n / size)
            else:
                _check(low is None and r["nll"] is None and r["contribution"] == 0.,
                       "empty group must contribute zero")
        _merge(g["total"], [g["repeat"], g["unseen"]], 1)
    if scope["X"]["unseen"]["count"]:
        levels = [scope[b + "_split"]["unseen"]["nll"] for b in READERS]
        _check(max(levels) - min(levels) <= spread + 2e-12, "inconsistent unseen projections")


def _expected(scope, b):
    base, c, j, split, x = (scope[k]["total"]["nll"]
                            for k in (b, b + "_C", b + "_J", b + "_split", "X"))
    pieces = [scope[b + "_split"][g]["contribution"] - scope["X"][g]["contribution"]
              for g in ("repeat", "unseen")]
    return (base-c, c-x, (base-c)-(c-x), c-j, j-split, split-x, *pieces)


def _validate(stats):
    _keys(stats, (*_META, "groups", "unseen_max_spread", "critical", "effects", "decisions", "sha256"))
    _check(stats["sha256"] == _digest(stats), "aggregate digest changed")
    _check(all(type(stats[k]) is type(v) and stats[k] == v for k, v in _META.items()),
           "wrong panel or primary reader")
    groups, spread = stats["groups"], stats["unseen_max_spread"]
    _keys(groups, ("pooled", "domains"))
    _keys(groups["domains"], _DOMAINS)
    _check(_number(spread) and 0. <= spread <= _SPREAD
           and (groups["pooled"]["X"]["unseen"]["count"] or spread == 0.), "invalid unseen spread")
    scopes = {None: groups["pooled"], **groups["domains"]}
    for d, scope in scopes.items():
        _validate_scope(scope, 16384 if d is None else 4096, spread)
    for path in PATHS:
        for key in _GROUPS:
            _merge(groups["pooled"][path][key],
                   [groups["domains"][d][path][key] for d in _DOMAINS], 4)
    critical, rows = stats["critical"], stats["effects"]
    _check(type(rows) is list and len(rows) == 32
           and ((critical is None) == all(r["descriptive"] for r in rows))
           and (critical is None or (_number(critical) and critical > 0)), "wrong contrast family")
    for (b, k), r in zip(LABELS, rows, strict=True):
        _keys(r, ("reader", "contrast", "mean", "domains", "pointwise", "simultaneous",
                  "sd", "descriptive"))
        _keys(r["domains"], _DOMAINS)
        _check((r["reader"], r["contrast"]) == (b, k)
               and all(_number(v) for v in (r["mean"], r["sd"], *r["domains"].values()))
               and r["sd"] >= 0 and r["descriptive"] is (r["sd"] == 0.), "bad contrast")
        for field in ("pointwise", "simultaneous"):
            band = r[field]
            _check(type(band) is list and len(band) == 2 and all(map(_number, band))
                   and band[0] <= band[1], "bad interval")
        half = 0. if r["descriptive"] else critical*r["sd"]
        _check(r["simultaneous"] == [r["mean"] - half, r["mean"] + half], "incorrect joint limits")
        _near(r["mean"], fsum(r["domains"].values())/4)
    for d, scope in scopes.items():
        for b in READERS:
            values = [r["mean"] if d is None else r["domains"][d]
                      for r in rows if r["reader"] == b]
            for v, w in zip(values, _expected(scope, b), strict=True):
                _near(v, w)
            score, residual, dominance, clip, split, gap, repeat, unseen = values
            _near(score - residual, dominance)
            _near(clip + split + gap, residual)
            _near(repeat + unseen, gap)
    decisions = stats["decisions"]
    _keys(decisions, READERS)
    for b, expected in _decisions(rows).items():
        _check(decisions[b] == expected and type(decisions[b]["approximate_retention"]) is bool,
               "decision disagrees with joint limits")


def validate(summary):
    """Reconcile denominators, totals, contrast order, signs, bands and decision criteria."""
    try:
        _validate(summary)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError("malformed list projection summary") from error


def _nll(value):
    return "—" if value is None else f"{value:.6f}"


def render(summary):
    """Produce Markdown from validated aggregates only."""
    validate(summary)
    table = summary["groups"]["pooled"]
    decision = summary["decisions"]
    n = table["X"]["repeat"]["count"]
    cv = summary["critical"]
    critical = "undefined for fixed contrasts" if cv is None else f"{cv:.6f}"
    out = [
        "# Loss decomposition on bounded candidate lists", "",
        f"S is the primary reader. Its development priority is **{decision['S']['priority']}**. "
        f"The reused panel contains 64 documents with {n:,} repeated and {16384-n:,} unseen "
        "targets. All paths score the same 16,384 targets.", "",
        "X is the full contextual teacher. B denotes the actual bounded reader on each row. "
        "J assigns X's probabilities to the repeated IDs on B's list and uses the native "
        "conditional distribution over the remaining vocabulary. Split separates the remaining "
        "previously seen IDs from unseen IDs. C clips J's singleton log tilts to [−12, +12]. "
        "The teacher supplies information to these projections. This analysis cannot establish "
        "achievable serving cost or learned quality. It makes no model selection.", "",
        "## Development priorities", "",
        "| Reader | Priority | Approximate retention on this panel |",
        "|---|---|---|",
    ]
    for b in READERS:
        flag = "yes" if decision[b]["approximate_retention"] else "unresolved"
        out.append(f"| {b} | {decision[b]['priority']} | {flag} |")
    out.extend([
        "", "Scoring requires B − C of at least 0.01 nat with positive joint lower limits "
        "for both B − C and dominance. Coverage requires C − X of at least 0.01 nat, a "
        "positive joint lower limit for C − X and a negative joint upper limit for dominance. "
        "Approximate retention requires the joint upper limit for C − X to be below 0.05 nat. "
        "Each required contrast must be nondegenerate. Decisions use unrounded numbers.", "",
        "## Paired effects in nats per target", "",
        "Positive loss differences favor the second path. Dominance subtracts C − X from B − C. "
        "The repeat and unseen rows partition split − X. Each contribution includes zeros "
        "outside its group and uses all targets in the column. The four domain columns show "
        "means over 4,096 targets each.", "",
        "The residual C − X equals (C − J) + (J − split) + (split − X). It includes clipping "
        "and the treatment of unlisted mass. These signed empirical gaps can be negative. "
        "A coverage priority alone cannot identify which listed IDs would help.", "",
        "One simultaneous 95% band covers 32 contrasts. The paired bootstrap uses 20,000 "
        "whole-document draws stratified by domain with PCG64 seed 177313. "
        f"The standardized critical value is {critical}.", "",
        "| Reader | Contrast | Mean | Joint 95% | English | Chinese | math | QA |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["effects"]:
        lo, hi = row["simultaneous"]
        band = "Descriptive" if row["descriptive"] else f"[{lo:+.6f}, {hi:+.6f}]"
        label = row["contrast"].replace("-", " − ")
        cols = " | ".join(f'{row["domains"][d]:+.6f}' for d in _DOMAINS)
        out.append(f'| {row["reader"]} | {label} | {row["mean"]:+.6f} | {band} | {cols} |')
    out.extend([
        "", "## Loss levels and rounding", "",
        "The repeat and unseen NLL columns give conditional means. An em dash marks an empty "
        "group. Source values down to −0.00001 nat remain unchanged. Counts of negative NLL "
        "and minima cover every target on that path.", "",
        "| Path | NLL | Repeat NLL | Unseen NLL | Negative count | Minimum |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for path in PATHS:
        g = table[path]
        total = g["total"]
        values = " | ".join(_nll(g[k]["nll"]) for k in _GROUPS)
        out.append(f'| {path} | {values} | {total["negative_count"]:,} | {total["minimum"]:.9g} |')
    if n < 16384:
        out.extend(["", "The maximum spread of the four split losses at any unseen target "
                    f'is {summary["unseen_max_spread"]:.6g} nat.'])
    out.extend(["", "Only the upstream projection can verify agreement of J, split and X on "
                "explicitly listed target hits. The aggregate panel cannot identify those hits."])
    return "\n".join(out) + "\n"
