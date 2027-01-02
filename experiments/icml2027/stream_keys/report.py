"""Aggregate paired development contrasts for continuation-only local keys."""

from math import fsum, isfinite

import numpy as np

from archive_report.report import _close, _count, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _gain, _interval, _table, _turns
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("summarize", "validate", "render", "PATHS", "PAIRS")
PATHS = ("GL", "GS", "GF", "GR", "S0", "F0", "R0", "C")
PAIRS = (("GL", "R0"), ("GR", "R0"), ("C", "R0"), ("GL", "S0"), ("GS", "S0"),
         ("GL", "F0"), ("GF", "F0"), ("S0", "F0"), ("F0", "R0"))
_SLICES = ("early", "late", "far", "unseen")
_DENOM = dict(early=32, late=224, far=256, unseen=256)
_DOCS = ("wins", "ties", "losses")
_CHANGES = ("fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "descriptive", "pointwise", "simultaneous",
         "domains", "by_domain")
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)


def _checks(rows):
    def gain(i, minimum):
        e = rows[i-1]
        return _positive(e) and e["mean"] >= minimum

    criteria = dict(lexical=gain(1, .010),
                    retention=not rows[1]["descriptive"] and rows[1]["simultaneous"][0] > -.020,
                    calibrated=gain(3, .010), hits=rows[0]["fixed"] >= rows[0]["broken"])
    return dict(**criteria, primary=all(criteria.values()), revision=gain(9, .002))


def _slice(name, select, gain, fixed, broken):
    # Far and unseen keep zero contributions for documents with no matching tokens.
    denom = _DENOM[name]
    value = np.where(select, gain, 0.) if name in GROUPS else gain[select].reshape(64, denom)
    doc = value.mean(1)

    def stats(take):
        v, keep = doc[take], select[take]
        return dict(wins=int((v > 0).sum()), ties=int((v == 0).sum()), losses=int((v < 0).sum()),
                    fixed=int((fixed[take] & keep).sum()), broken=int((broken[take] & keep).sum()),
                    targets=int(keep.sum()), denominator=len(v)*denom)

    parts = {d: stats(slice(i, None, 4)) for i, d in enumerate(_DOMAINS)}
    return dict(left="GL", right="R0", segment=name, by_domain=parts, **stats(slice(None))), doc


def summarize(loss, hit, groups):
    """Use (64, 256) FP64 NLLs, Boolean hits and integer history_profile.bucket labels.

    Each group label is assigned from the full committed prefix after scoring.
    The caller authenticates paired target order and the frozen input histories.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {k: _complete(loss[k], np.float64) for k in PATHS}
    h = {k: _complete(hit[k], np.bool_) for k in PATHS}
    _check(GROUPS == ("inside", "boundary", "far", "unseen") and isinstance(groups, np.ndarray)
           and not np.ma.isMaskedArray(groups) and groups.shape == (64, 256)
           and groups.dtype.kind in "iu" and groups.min() >= 0 and groups.max() <= 3,
           "invalid full-history occurrence labels")
    labels = np.asarray(groups, np.uint8)
    for k in ("S0", "F0", "R0"):
        _check(np.array_equal(x[k][:, 0], x["GL"][:, 0]) and np.array_equal(h[k][:, 0], h["GL"][:, 0]),
               "first prediction differs from GL")

    levels = [_level(k, x[k], h[k]) for k in PATHS]
    items = [_paired(a, b, x, h, labels) for a, b in PAIRS]
    early = np.broadcast_to(np.arange(256) < 32, labels.shape)
    change = x["GL"] - x["R0"], ~h["GL"] & h["R0"], h["GL"] & ~h["R0"]
    for name, mask in zip(_SLICES, (early, ~early, labels == 2, labels == 3), strict=True):
        items.append(_slice(name, mask, *change))
    s = _reduce(levels, items)
    s["checks"] = _checks(s["effects"])
    return validate(s)


def _finite(x):
    return type(x) is float and isfinite(x)


def _band(row, critical):
    sd, fixed = row["sd"], row["descriptive"]
    _check(_finite(sd) and sd >= 0. and fixed is (sd == 0.), "wrong constant indicator")
    for k in ("pointwise", "simultaneous"):
        pair = row[k]
        _check(type(pair) is list and len(pair) == 2 and all(map(_finite, pair))
               and pair[0] <= pair[1], "invalid interval")
    if fixed:
        _check(row["pointwise"] == [row["mean"]]*2, "wrong constant percentiles")
    _check(fixed or critical is not None, "missing critical value")
    half = 0. if fixed else critical * sd
    _close(row["simultaneous"][0], row["mean"] - half)
    _close(row["simultaneous"][1], row["mean"] + half)


def _reconcile(rows, levels, domain):
    docs = 64 if domain is None else 16

    def mean(r):
        return r["mean"] if domain is None else r["domains"][domain]

    def counts(r):
        return r if domain is None else r["by_domain"][domain]

    def hits(k):
        r = levels[k]
        return r["correct"] if domain is None else r["by_domain"][domain]

    anchor = counts(rows[0])
    for i, row in enumerate(rows):
        c = counts(row)
        if i < len(PAIRS):
            a, b = PAIRS[i]
            _close(mean(row), mean(levels[a]) - mean(levels[b]))
            _validate_slice(c, anchor, docs, hits(a), hits(b), mean(row))
        else:
            name = row["segment"]
            n = docs * _DENOM[name]
            _check(sum(_count(c[k], docs) for k in _DOCS) == docs, "incorrect document outcomes")
            _check(_count(c["denominator"], n) == n and
                   sum(_count(c[k], n) for k in _CHANGES) <= _count(c["targets"], n),
                   "incorrect subset counts")
            if name in GROUPS:
                group = anchor["groups"][name]
                _close(mean(row), group["contribution"])
                _check(all(c[k] == group[k] for k in ("targets", *_CHANGES)), "wrong masked change")
            else:
                _check(c["targets"] == n, "wrong continuation window")
                if name == "early":
                    _check(c["fixed"] + c["broken"] <= n - docs, "changed initial hits")

    early, late = rows[9:11]
    _close((32*mean(early) + 224*mean(late)) / 256, mean(rows[0]))
    for k in _CHANGES:
        _check(counts(early)[k] + counts(late)[k] == anchor[k], "window changes disagree")


def _means(row):
    _keys(row["domains"], _DOMAINS)
    _keys(row["by_domain"], _DOMAINS)
    _check(_finite(row["mean"]) and all(map(_finite, row["domains"].values())), "invalid means")
    _close(row["mean"], fsum(row["domains"].values()) / 4)


def _paired_groups(row, parts):
    for c in (row, *parts):
        _keys(c["groups"], GROUPS)
        for g in c["groups"].values():
            _keys(g, ("targets", "gain", "contribution", *_CHANGES))
            _check(_finite(g["contribution"]) and (g["gain"] is None or _finite(g["gain"])),
                   "invalid group measure")
    for name, g in row["groups"].items():
        pieces = [p["groups"][name] for p in parts]
        for k in ("targets", *_CHANGES):
            _check(g[k] == sum(t[k] for t in pieces), "group totals disagree")
        _close(g["contribution"], fsum(t["contribution"] for t in pieces) / 4)


def validate(summary):
    """Reconcile public counts, denominators, signed means, intervals and decisions.

    A fresh check of the first token or the resampling distribution needs paired inputs.
    """
    s = summary
    _keys(s, (*_META, "losses", "effects", "interactions", "critical", "checks"))
    _check(all(type(s[k]) is int and s[k] == v for k, v in _META.items())
           and s["interactions"] == [], "wrong paired family")
    levels, rows = s["losses"], s["effects"]
    _check(type(levels) is list and len(levels) == len(PATHS)
           and type(rows) is list and len(rows) == 13, "incomplete panel")
    for k, level in zip(PATHS, levels, strict=True):
        _keys(level, ("path", "correct", "mean", "domains", "by_domain"))
        _means(level)
        _check(level["path"] == k and _count(level["correct"], 16384)
               == sum(_count(n, 4096) for n in level["by_domain"].values()), "invalid score")
        _check(min(level["domains"].values()) >= 0., "negative NLL")
    critical = s["critical"]
    _check(critical is None or _finite(critical) and critical > 0., "wrong critical value")
    for i, r in enumerate(rows):
        full = i < len(PAIRS)
        totals = _DOCS + _CHANGES + (() if full else ("targets", "denominator"))
        fields = totals + (("groups",) if full else ())
        _keys(r, _BAND + fields + (() if full else ("segment",)))
        _check((r["left"], r["right"]) == (PAIRS[i] if full else PAIRS[0])
               and (full or r["segment"] == _SLICES[i-len(PAIRS)]), "wrong effect order")
        _means(r)
        _band(r, critical)
        parts = list(r["by_domain"].values())
        for p in parts:
            _keys(p, fields)
        for key in totals:
            _check(r[key] == sum(_count(p[key], 4096) for p in parts), "domain totals disagree")
        if full:
            _paired_groups(r, parts)
    _check((critical is None) == all(r["descriptive"] for r in rows), "inconsistent critical value")
    indexed = dict(zip(PATHS, levels, strict=True))
    for d in (None, *_DOMAINS):
        _reconcile(rows, indexed, d)
    _check(s["checks"] == _checks(rows) and all(type(v) is bool for v in s["checks"].values()),
           "incorrect checks")
    return s


def _name(row):
    part = {"early": ", 0–31", "late": ", 32–255", "far": ", far repeats", "unseen": ", first occurrences"}
    return f'{row["left"]} − {row["right"]}' + part.get(row.get("segment"), "")


def render(summary):
    """Deterministic Markdown with both intervals and the registered decision rules."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for all-constant effects" if s["critical"] is None else f'{s["critical"]:.7f}'
    out = [
        "# Starting local search at the continuation", "",
        "Each reader scores the last 256 supplied tokens in 64 familiar 16K histories. "
        "Loss is in nats per target. GL uses global lexical search. GS, GF and GR also "
        "start with 3,840 local prompt keys. S0, F0 and R0 begin with an empty local "
        "index and exactly match GL on the first token. Local counts and lexical evidence "
        "also reset. C is the prior calibrated copy comparison.", "",
        "S uses one search. F adds another probe with the original address. R adds a probe "
        "with a revised address. The scoring heads differ across these policies. The comparisons "
        "cannot isolate the causal effect of revising an address or establish a speedup.", "",
        "## Development decisions", "",
        "R0 is primary. Decisions use unrounded simultaneous lower limits. "
        "A dagger marks a constant loss contrast, which cannot pass a loss criterion. "
        "The revision check is separate.", "",
    ]
    rules = (
        ("lexical", "Gain over GL", "1", "Mean ≥ 0.010 and lower > 0"),
        ("retention", "Retention versus GR", "2", "Lower > −0.020"),
        ("calibrated", "Gain over C", "3", "Mean ≥ 0.010 and lower > 0"),
        ("hits", "Greedy hits", "1", "R0 at least GL"),
        ("primary", "R0", "1–3", "All four preceding checks"),
        ("revision", "R0 versus F0", "9", "Mean ≥ 0.002 and lower > 0"),
    )
    _table(out, ("Check", "Rows", "Requirement", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][key] else "No") for key, label, idx, rule in rules))
    out.extend(["## Scores and greedy hits", "",
                "The pooled score covers 16,384 predictions. Each domain column gives mean "
                "loss and correct predictions out of 4,096.", ""])
    _table(out, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((v["path"], f'{v["mean"]:.6f}', f'{v["correct"]:,}', f'{v["correct"]/16384:.3%}',
             *(f'{v["domains"][d]:.6f} · {v["by_domain"][d]:,}' for d in _DOMAINS))
            for v in s["losses"]))

    far, unseen = rows[11:]
    out.extend(["## Paired loss contrasts", "",
                "Positive differences favor the right reader. W/T/L counts histories by the "
                "sign of each difference. Fixed / lost counts changes in greedy correctness.", "",
                "Rows 10 and 11 average over 32 and 224 targets per history. Rows 12 and 13 "
                f"give contributions from {far['targets']:,} far repeats and {unseen['targets']:,} "
                "first occurrences, each divided by all 16,384 targets. A far repeat last occurred "
                "more than 4,096 tokens earlier. A first occurrence has no match in the full "
                "accepted prefix. Both groups are assigned after prediction.", "",
                "All 13 effects share 20,000 paired whole-history draws within domains "
                "(PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use the "
                f"95th percentile of the maximum absolute standardized deviation, {q}. "
                "Intervals describe this reused development panel.", ""])
    _table(out, ("Row", "Contrast", "Gain", "Pointwise 95%", "Joint 95%", "W/T/L", "Fixed / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(rows, 1)))
    out.extend(["## Loss gains and changed hits by domain", "",
                "Each cell gives loss gain and fixed / lost predictions.", ""])
    _table(out, ("Contrast", *_DOMAINS),
           ((_name(r), *(f'{_gain(r["domains"][d])} · {_turns(r["by_domain"][d])}' for d in _DOMAINS))
            for r in rows))
    return "\n".join(out)
