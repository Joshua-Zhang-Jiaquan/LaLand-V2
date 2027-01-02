"""Whole-history comparisons for the fixed-weight ridge binding study."""

import numpy as np

from archive_report.report import _close, _count, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _gain, _interval, _table, _turns
from history_profile import GROUPS
from stream_keys.report import _band, _finite, _means, _paired_groups
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("summarize", "validate", "render", "PATHS", "PAIRS")
PATHS = ("O", "D", "T", "C1", "C2", "C4", "C8", "E", "P", "L", "R")
PAIRS = (("O", "E"), ("D", "E"), ("T", "E"), ("C1", "E"), ("C2", "E"),
         ("C4", "E"), ("C8", "E"), ("C2", "C4"), ("P", "E"), ("L", "E"), ("R", "E"))
_FAR = PAIRS[-3:]
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)
_COUNTS = ("wins", "ties", "losses", "fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "pointwise", "simultaneous", "descriptive",
         "domains", "by_domain")


def _checks(rows):
    def material(i, threshold):
        return _positive(rows[i-1]) and rows[i-1]["mean"] >= threshold

    align = {p: material(i, .010) for i, (p, _) in enumerate(_FAR, 9)}
    align.update({p + "_far": _positive(rows[i-1]) for i, (p, _) in enumerate(_FAR, 12)})
    tight = not rows[5]["descriptive"] and rows[5]["simultaneous"][1] < .002
    gain = material(8, .002)
    return dict(**align, older_binding=all(align.values()), C4_retains=tight,
                C4_improves=gain, four_step=tight and gain)


def _far(row, diff, mask):
    """Weighted contribution to all targets. Histories with no far repeats contribute zero."""
    doc = np.where(mask, diff, 0.).mean(1)

    def counts(src, v):
        g = src["groups"]["far"]
        return dict(wins=int((v > 0).sum()), ties=int((v == 0).sum()), losses=int((v < 0).sum()),
                    targets=g["targets"], denominator=256*len(v), fixed=g["fixed"], broken=g["broken"])

    parts = {d: counts(row["by_domain"][d], doc[i::4]) for i, d in enumerate(_DOMAINS)}
    return dict(left=row["left"], right=row["right"], group="far", by_domain=parts,
                **counts(row, doc)), doc


def summarize(loss, hit, groups):
    """Reduce paired FP64 losses, Boolean hits and integer labels on 64 x 256 targets.

    Supply full-prefix history_profile.bucket labels after all forecasts. The
    caller authenticates the history order, frozen parameters and predictions.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {p: _complete(loss[p], np.float64) for p in PATHS}
    h = {p: _complete(hit[p], np.bool_) for p in PATHS}
    _check(GROUPS == ("inside", "boundary", "far", "unseen") and isinstance(groups, np.ndarray)
           and not np.ma.isMaskedArray(groups) and groups.shape == (64, 256)
           and groups.dtype.kind in "iu" and groups.min() >= 0 and groups.max() < 4,
           "invalid full-prefix occurrence groups")
    labels = np.asarray(groups, dtype=np.uint8)
    levels = [_level(p, x[p], h[p]) for p in PATHS]
    items = [_paired(a, b, x, h, labels) for a, b in PAIRS]
    mask = labels == 2
    for (a, b), (row, _) in zip(_FAR, items[-3:], strict=True):
        items.append(_far(row, x[a] - x[b], mask))
    s = _reduce(levels, items)
    s["checks"] = _checks(s["effects"])
    return validate(s)


def _reconcile(rows, levels, domain):
    docs = 64 if domain is None else 16

    def counts(r):
        return r if domain is None else r["by_domain"][domain]

    def mean(r):
        return r["mean"] if domain is None else r["domains"][domain]

    def hits(r):
        return r["correct"] if domain is None else r["by_domain"][domain]

    for (a, b), row in zip(PAIRS, rows[:11], strict=True):
        _close(mean(row), mean(levels[a]) - mean(levels[b]))
        _validate_slice(counts(row), counts(rows[0]), docs, hits(levels[a]), hits(levels[b]), mean(row))
    for direct, row in zip(rows[8:11], rows[11:], strict=True):
        g, c = counts(direct)["groups"]["far"], counts(row)
        _close(mean(row), g["contribution"])
        _check(_count(c["denominator"], docs*256) == 256*docs, "incorrect far denominator")
        _check(all(_count(c[k], docs*256) == g[k] for k in ("targets", "fixed", "broken")),
               "far-repeat changes disagree")
        _check(sum(_count(c[k], docs) for k in ("wins", "ties", "losses")) == docs
               and c["wins"] + c["losses"] <= c["targets"], "invalid far-repeat document outcomes")


def validate(summary):
    """Verify directions, sample denominators, grouped counts and unrounded decisions."""
    s = summary
    _keys(s, (*_META, "losses", "effects", "critical", "interactions", "checks"))
    _check(all(type(s[k]) is int and s[k] == v for k, v in _META.items())
           and s["interactions"] == [], "incorrect family metadata")
    levels, rows = s["losses"], s["effects"]
    _check(type(levels) is list and len(levels) == len(PATHS)
           and type(rows) is list and len(rows) == 14, "incomplete panel")
    for p, r in zip(PATHS, levels, strict=True):
        _keys(r, ("path", "mean", "domains", "correct", "by_domain"))
        _means(r)
        _check(r["path"] == p and min(r["domains"].values()) >= 0
               and _count(r["correct"], 16384) == sum(_count(n, 4096) for n in r["by_domain"].values()),
               "invalid reader level")
    critical = s["critical"]
    _check(critical is None or _finite(critical) and critical > 0., "wrong critical value")
    for i, (pair, r) in enumerate(zip(PAIRS + _FAR, rows, strict=True)):
        direct = i < len(PAIRS)
        fields = _COUNTS + (("groups",) if direct else ("targets", "denominator"))
        _keys(r, _BAND + fields + (() if direct else ("group",)))
        _check((r["left"], r["right"]) == pair and (direct or r["group"] == "far"), "wrong contrast")
        _means(r)
        _band(r, critical)
        parts = list(r["by_domain"].values())
        for part in parts:
            _keys(part, fields)
        for k in _COUNTS:
            _check(r[k] == sum(_count(p[k], 4096) for p in parts), "domain totals disagree")
        if direct:
            _paired_groups(r, parts)
    _check((critical is None) == all(r["descriptive"] for r in rows), "wrong constant family")
    indexed = dict(zip(PATHS, levels, strict=True))
    for d in (None, *_DOMAINS):
        _reconcile(rows, indexed, d)
    _check(s["checks"] == _checks(rows) and all(type(v) is bool for v in s["checks"].values()),
           "inconsistent decisions")
    return s


def _name(r):
    return f'{r["left"]} − {r["right"]}' + (" · far" if "group" in r else "")


def render(summary):
    """Render the paired loss family and descriptive top-one transitions."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for an all-constant family" if s["critical"] is None else f'{s["critical"]:.7f}'
    lines = [
        "# Reading older key–word associations", "",
        "The 11 readers score the same 256 supplied tokens in each of 64 familiar 16K histories. "
        "O is the original one-update reader. D calibrates existing features. T and E use "
        "separately fitted scores from a two-step and an exact solve, respectively. "
        "C1, C2, C4 and C8 use E's coefficients with one, two, "
        "four and eight conjugate gradient iterations respectively.", "",
        "P, L and R use E's coefficients and the exact solve. P starts the additional memory "
        "at position 12,288. L and R rotate the first 12,288 keys by 4,096 positions in "
        "opposite directions while keeping words fixed. These interventions concern the "
        "additional memory. They do not establish inference speed or reliable factual recall.", "",
        "## Development decisions", "",
        "All thresholds use unrounded simultaneous intervals. Constant contrasts (†) "
        "cannot pass. The older binding and four-step checks are separate.", "",
    ]
    rules = [
        *((p, f"{p} − E", str(i), "Mean ≥ 0.010 and lower > 0") for i, (p, _) in enumerate(_FAR, 9)),
        *((p+"_far", f"{p} − E · far", str(i), "Lower > 0") for i, (p, _) in enumerate(_FAR, 12)),
        ("older_binding", "Older binding", "9–14", "All six tests above"),
        ("C4_retains", "C4 gap to E", "6", "Upper < 0.002"),
        ("C4_improves", "C4 gain over C2", "8", "Mean ≥ 0.002 and lower > 0"),
        ("four_step", "Four-step approximation", "6 and 8", "Both tests above"),
    ]
    _table(lines, ("Check", "Rows", "Requirement", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][k] else "No") for k, label, idx, rule in rules))

    lines.extend(["## Paired loss contrasts", "",
                  "Positive gains favor the right reader. Wins, ties and losses compare "
                  "document means. Fixed / lost counts changes in greedy correctness. "
                  f"Rows 12–14 include only the {rows[11]['targets']:,} targets whose last "
                  "occurrence was more than 4,096 positions back. Their loss contributions "
                  "divide by all 16,384 targets. Documents without far repeats contribute zero.", "",
                  "All 14 contrasts share 20,000 paired bootstrap draws of whole histories "
                  "within domains, PCG64 seed 177313. Pointwise intervals use percentiles. "
                  "Joint intervals use the 95th percentile of the maximum absolute standardized "
                  f"deviation, {q}. Rows 1–3 replay earlier contrasts descriptively. Their "
                  "intervals can differ under this joint family. These intervals describe "
                  "the reused development panel at one training seed.", ""])
    _table(lines, ("Row", "Left − right", "Nats per target", "Pointwise 95%", "Joint 95%",
                   "Wins / ties / losses", "Fixed / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(rows, 1)))
    lines.extend(["## Matched scores", "",
                  "Each domain cell gives mean loss in nats per target and hits out of 4,096.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((v["path"], f'{v["mean"]:.6f}', f'{v["correct"]:,}', f'{v["correct"]/16384:.3%}',
             *(f'{v["domains"][d]:.6f} · {v["by_domain"][d]:,}' for d in _DOMAINS))
            for v in s["losses"]))
    lines.extend(["## Loss gains and greedy changes by domain", "",
                  "Each cell gives loss gain and fixed / lost predictions.", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(f'{_gain(r["domains"][d])} · {_turns(r["by_domain"][d])}' for d in _DOMAINS))
            for r in rows))
    return "\n".join(lines)
