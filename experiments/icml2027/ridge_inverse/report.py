"""Matched development losses for online ridge inverse updates."""

import numpy as np

from archive_report.report import _close, _count, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _name, _table, _turns
from history_profile import GROUPS
from stream_keys.report import _band, _finite, _means, _paired_groups
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")
PATHS = ("C2", "C4", "E", "I0", "I1")
PAIRS = (("C2", "I1"), ("C4", "I1"), ("I1", "E"), ("I0", "I1"), ("I0", "E"))
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)
_COUNTS = ("wins", "ties", "losses", "fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "pointwise", "simultaneous", "descriptive",
         "domains", "by_domain")


def _checks(rows):
    gain, _, gap, correction, _ = rows
    criteria = dict(gain=_positive(gain) and gain["mean"] >= .003,
                    gap=not gap["descriptive"] and gap["simultaneous"][1] < .0001,
                    hits=abs(gap["fixed"] - gap["broken"]) <= 2)
    return dict(**criteria, numerical=all(criteria.values()), correction=_positive(correction))


def summarize(loss, hit, groups):
    """Reduce paired 64 × 256 FP64 losses, Boolean hits and integer occurrence labels.

    Authenticate aligned forecasts and the fixed E head upstream. Assign
    history_profile.bucket groups from the full prefix only after scoring.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {p: _complete(loss[p], np.float64) for p in PATHS}
    h = {p: _complete(hit[p], np.bool_) for p in PATHS}
    _check(GROUPS == ("inside", "boundary", "far", "unseen") and isinstance(groups, np.ndarray)
           and not np.ma.isMaskedArray(groups) and groups.shape == (64, 256)
           and groups.dtype.kind in "iu" and groups.min() >= 0 and groups.max() < len(GROUPS),
           "invalid full-prefix occurrence groups")
    labels = np.asarray(groups, dtype=np.uint8)
    levels = [_level(p, x[p], h[p]) for p in PATHS]
    effects = [_paired(a, b, x, h, labels) for a, b in PAIRS]
    s = _reduce(levels, effects)
    s["checks"] = _checks(s["effects"])
    return validate(s)


def _reconcile(rows, levels, domain):
    docs = 64 if domain is None else 16

    def counts(r):
        return r if domain is None else r["by_domain"][domain]

    def mean(r):
        return r["mean"] if domain is None else r["domains"][domain]

    def hits(p):
        r = levels[p]
        return r["correct"] if domain is None else r["by_domain"][domain]

    for (a, b), r in zip(PAIRS, rows, strict=True):
        _close(mean(r), mean(levels[a]) - mean(levels[b]))
        c = counts(r)
        _validate_slice(c, counts(rows[0]), docs, hits(a), hits(b), mean(r))
        _check((mean(r) <= 0. or c["wins"]) and (mean(r) >= 0. or c["losses"]),
               "document outcomes contradict paired loss")

    # I0 to E must agree with the route through I1 in each occurrence group.
    # A fixed prediction on one leg may be lost on the other and vice versa.
    for group in GROUPS:
        a, b, direct = (counts(rows[i])["groups"][group] for i in (3, 2, 4))
        _close(a["contribution"] + b["contribution"], direct["contribution"])
        cancelled = a["fixed"] + b["fixed"] - direct["fixed"]
        limit = min(a["fixed"], b["broken"]) + min(a["broken"], b["fixed"])
        _check(cancelled == a["broken"] + b["broken"] - direct["broken"]
               and 0 <= cancelled <= limit
               and direct["fixed"] + direct["broken"] + cancelled <= direct["targets"],
               "inconsistent grouped hit transitions")


def validate(summary):
    """Check public aggregates and decisions. Bootstrap replay needs the paired arrays."""
    s = summary
    _keys(s, (*_META, "losses", "effects", "critical", "interactions", "checks"))
    _check(all(type(s[k]) is int and s[k] == v for k, v in _META.items())
           and s["interactions"] == [], "wrong development family")
    levels, rows = s["losses"], s["effects"]
    _check(type(levels) is list and len(levels) == len(PATHS)
           and type(rows) is list and len(rows) == len(PAIRS), "incomplete panel")
    for p, r in zip(PATHS, levels, strict=True):
        _keys(r, ("path", "mean", "domains", "correct", "by_domain"))
        _means(r)
        _check(r["path"] == p and r["mean"] >= 0. and min(r["domains"].values()) >= 0.
               and _count(r["correct"], 16384) == sum(_count(n, 4096) for n in r["by_domain"].values()),
               "incorrect reader level")
    critical = s["critical"]
    _check(critical is None or _finite(critical) and critical > 0., "invalid critical value")
    for pair, r in zip(PAIRS, rows, strict=True):
        _keys(r, (*_BAND, *_COUNTS, "groups"))
        _check((r["left"], r["right"]) == pair, "wrong contrast order")
        _means(r)
        _band(r, critical)
        # The public floats round-trip exactly. Even one unit in the last
        # place can change a strict threshold decision at zero or 0.0001.
        radius = 0. if r["descriptive"] else critical * r["sd"]
        _check(r["simultaneous"] == [r["mean"] - radius, r["mean"] + radius],
               "changed simultaneous limit")
        parts = list(r["by_domain"].values())
        for part in parts:
            _keys(part, (*_COUNTS, "groups"))
        for k in _COUNTS:
            _check(r[k] == sum(_count(p[k], 4096) for p in parts), "domain counts disagree")
        for part in (r, *parts):
            _keys(part["groups"], GROUPS)
            for g in part["groups"].values():
                _keys(g, ("targets", "fixed", "broken", "gain", "contribution"))
                for k in ("targets", "fixed", "broken"):
                    _count(g[k], 16384)
        _paired_groups(r, parts)
    _check((critical is None) == all(r["descriptive"] for r in rows), "wrong constant family")
    indexed = dict(zip(PATHS, levels, strict=True))
    for domain in (None, *_DOMAINS):
        _reconcile(rows, indexed, domain)
    _check(s["checks"] == _checks(rows) and all(type(v) is bool for v in s["checks"].values()),
           "inconsistent decisions")
    return s


def render(summary):
    """Render all five contrasts, retaining small differences with significant digits."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for constant effects" if s["critical"] is None else f'{s["critical"]:.7f}'

    def span(pair):
        return f"[{pair[0]:+.8g}, {pair[1]:+.8g}]"

    lines = [
        "# Updating the ridge inverse", "",
        "All five readers use E's original scoring head on the same 16,384 targets. "
        "C2 and C4 take two and four conjugate gradient steps. E solves directly. "
        "I0 updates the inverse online by rank one with regularization fixed at the "
        "prompt value. I1 adds one correction for the change in regularization.", "",
        "## Development decisions", "",
        "Only I1 enters the numerical assessment. The correction has its own check. "
        "Loss checks use unrounded simultaneous limits and exclude constant contrasts (†).", "",
    ]
    rules = (
        ("gain", "C2 − I1", "Mean ≥ 0.003 and lower > 0"),
        ("gap", "I1 − E", "Upper < 0.0001"),
        ("hits", "I1 and E top-one totals", "Absolute difference ≤ 2"),
        ("numerical", "I1 numerical assessment", "All three preceding checks"),
        ("correction", "I0 − I1", "Lower > 0"),
    )
    _table(lines, ("Check", "Requirement", "Met"),
           ((label, rule, "Yes" if s["checks"][k] else "No") for k, label, rule in rules))
    lines.extend(["## Paired loss differences", "",
                  "Positive gains favor the right reader. Wins, ties and losses compare mean "
                  "loss per history. Fixed / lost counts changes in greedy correctness.", "",
                  "All five effects share 20,000 draws of whole histories within domains "
                  "(PCG64 seed 177313). Pointwise limits use percentiles. Joint limits use "
                  f"the 95th percentile of the largest absolute standardized deviation, {q}. "
                  "Intervals describe this reused 64-history development panel.", ""])
    _table(lines, ("Left − right", "Nats per target", "Pointwise 95%", "Joint 95%",
                   "Wins / ties / losses", "Fixed / lost"),
           ((_name(r) + (" †" if r["descriptive"] else ""), f'{r["mean"]:+.8g}',
             span(r["pointwise"]), span(r["simultaneous"]), _outcomes(r), _turns(r)) for r in rows))
    lines.extend(["## Reader scores", "",
                  "Each domain cell gives mean loss and correct predictions out of 4,096.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f'{r["mean"]:.9f}', f'{r["correct"]:,}', f'{r["correct"]/16384:.3%}',
             *(f'{r["domains"][d]:.9f} · {r["by_domain"][d]:,}' for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Loss gains and greedy changes by domain", "",
                  "Each cell gives loss gain and fixed / lost predictions.", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(f'{r["domains"][d]:+.8g} · {_turns(r["by_domain"][d])}' for d in _DOMAINS))
            for r in rows))
    return "\n".join(lines)
