"""Paired development losses for signed error memory on a fixed candidate list."""

import numpy as np

from archive_report.report import _close, _count, _group_tables, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _name, _table, _turns
from history_profile import GROUPS
from stream_keys.report import _band, _finite, _means, _paired_groups
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")
PATHS = tuple("EDLWYPMA")
PAIRS = (("E", "M"), ("D", "M"), ("L", "M"), ("W", "M"), ("Y", "M"), ("P", "M"),
         ("A", "M"), ("E", "L"), ("E", "W"), ("E", "Y"), ("E", "D"))
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)
_COUNTS = ("wins", "ties", "losses", "fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "pointwise", "simultaneous", "descriptive",
         "domains", "by_domain")


def _checks(rows):
    practical = (all(_positive(r) and r["mean"] >= .010 for r in rows[:3])
                 and rows[0]["fixed"] >= rows[0]["broken"])
    signed = all(_positive(r) for r in rows[3:5])
    pairing = all(_positive(r) for r in rows[5:7]) and rows[5]["mean"] >= .005
    below = not rows[2]["descriptive"] and rows[2]["simultaneous"][1] < .010
    return dict(practical=practical, signed=signed, pairing=pairing,
                advance=practical and signed and pairing, below_target=below)


def summarize(loss, hit, groups):
    """Reduce paired 64 × 256 FP64 losses, Boolean hits and integer occurrence labels.

    Authenticate the aligned forecasts, writes and coefficients upstream. Assign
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

    # Reconcile E to M along each two-step route, including predictions
    # corrected in one step and lost in the other.
    grouped = {pair: counts(r)["groups"] for pair, r in zip(PAIRS, rows, strict=True)}
    for middle in ("D", "L", "W", "Y"):
        for name, direct in grouped["E", "M"].items():
            a, b = grouped["E", middle][name], grouped[middle, "M"][name]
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
           and type(s["interactions"]) is list and not s["interactions"], "wrong development family")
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
        _check(r["descriptive"] or r["ties"] != 64, "all-tie contrast must be constant")
        # The public floats round-trip exactly. Even one unit in the last
        # place can change a strict decision at zero or 0.010.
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
    """Render the full loss family and descriptive occurrence groups."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for constant effects" if s["critical"] is None else f'{s["critical"]:.7f}'

    def span(pair):
        return f"[{pair[0]:+.8g}, {pair[1]:+.8g}]"

    lines = [
        "# Remembering signed prediction errors", "",
        "All eight readers score the same final 256 tokens of 64 familiar 16K histories "
        "with F2 at step 11,778. E is the frozen exact ridge reader on the original "
        "single-search candidate list. D adds calibration. L tracks the signed sum, "
        "variance and latest error for each word.", "",
        "For an offered word i with probability p and accepted word y, W writes −p, "
        "Y writes 1[y = i] and M writes the aligned error 1[y = i] − p to vector memory. "
        "P cyclically shifts errors among earlier offers of the same word. A uses P's "
        "shifted errors with M's coefficients. Error memory starts empty at the suffix. "
        "All variance updates use p(1 − p). D, L, W, Y, P and M each fit 56 parameters.", "",
        "## Development decisions", "",
        "Loss criteria use unrounded simultaneous limits. Constant effects (†) cannot pass "
        "an interval check. The separate upper-limit check assesses whether the gain over "
        "the scalar reader falls short of the target.", "",
    ]
    rules = (
        ("practical", "Practical", "1–3", "Each mean ≥ 0.010 and lower > 0, M hits ≥ E hits"),
        ("signed", "Signed writes", "4–5", "Both lower limits > 0"),
        ("pairing", "Error pairing", "6–7", "Both lower limits > 0 and row 6 mean ≥ 0.005"),
        ("advance", "Advance M", "1–7", "All three preceding checks"),
        ("below_target", "Below target", "3", "Upper < 0.010"),
    )
    _table(lines, ("Check", "Rows", "Requirement", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][k] else "No") for k, label, idx, rule in rules))
    lines.extend(["## Paired loss differences", "",
                  "Positive values favor the right reader. Wins, ties and losses compare mean "
                  "loss per history. Corrections and regressions count changes in top-one "
                  "correctness. All 11 effects share 20,000 draws of 16 whole histories per "
                  "domain with replacement (PCG64 seed 177313). Pointwise limits use "
                  "percentiles. Joint limits use the 95th percentile of the largest absolute "
                  f"standardized deviation, {q}.", ""])
    _table(lines, ("Row", "Left − right", "Nats per target", "Pointwise 95%", "Joint 95%",
                   "Wins / ties / losses", "Corrections / regressions"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), f'{r["mean"]:+.8g}',
             span(r["pointwise"]), span(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(rows, 1)))
    lines.extend(["## Reader scores", "",
                  "Each domain cell gives mean loss and correct predictions out of 4,096.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f'{r["mean"]:.9f}', f'{r["correct"]:,}', f'{r["correct"]/16384:.3%}',
             *(f'{r["domains"][d]:.9f} · {r["by_domain"][d]:,}' for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Paired gains by domain", "",
                  "Each cell gives loss gain and corrections / regressions.", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(f'{r["domains"][d]:+.8g} · {_turns(r["by_domain"][d])}' for d in _DOMAINS))
            for r in rows))
    lines.extend(["## Groups by previous occurrence", "",
                  "After scoring, the last match in the full prefix determines the group. "
                  "Inside means within the final 4K crop. Boundary means outside the crop but "
                  "at most 4,096 positions back. Far means more than 4,096 back. Unseen "
                  "marks first mentions. Contributions divide by all 16,384 targets and sum "
                  "to each overall gain before rounding. Within-group means use the counts "
                  "in the headings. A dash marks an empty group.", ""])
    _group_tables(lines, rows)
    lines.extend(["These intervals describe one reused development panel. Group gains cannot "
                  "establish reliance on distant evidence or performance on independent text.", ""])
    return "\n".join(lines)
