"""Paired language quality for prompt codes inferred from committed tokens."""

import numpy as np

from archive_report.report import _close, _count, _group_tables, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _name, _table, _turns
from history_profile import GROUPS
from stream_keys.report import _band, _finite, _means, _paired_groups
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")
PATHS = ("GL", "GS", "GR", "P1", "PS", "B", "PF", "PR", "A")
PAIRS = (("GL", "PS"), ("GS", "PS"), ("P1", "PS"), ("B", "PS"), ("PS", "PF"),
         ("PF", "PR"), ("A", "PR"), ("GL", "PR"), ("GR", "PR"))
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)
_COUNTS = ("wins", "ties", "losses", "fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "pointwise", "simultaneous", "descriptive",
         "domains", "by_domain")


def _checks(rows):
    def gain(i, threshold):
        return _positive(rows[i]) and rows[i]["mean"] >= threshold

    primary = dict(lexical=gain(0, .010),
                   retention=not rows[1]["descriptive"] and rows[1]["simultaneous"][0] > -.020,
                   hits=rows[0]["fixed"] >= rows[0]["broken"])
    return dict(**primary, primary=all(primary.values()), history=_positive(rows[2]),
                alignment=gain(3, .005), refinement=gain(5, .002) and gain(6, .002))


def summarize(loss, hit, groups):
    """Reduce paired 64 × 256 FP64 losses, Boolean hits and integer occurrence labels.

    Authenticate aligned forecasts, code sources and readouts upstream. Assign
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

    # GL to PR must agree with GL to PS to PF to PR within each group.
    # Around this four-reader cycle a token can change correctness 0, 2
    # or 4 times. Subtracting twice any one edge leaves either 0 or 2.
    min_hits, max_hits = 0, 0
    for name in GROUPS:
        group = [counts(r)["groups"][name] for r in rows]
        steps = [group[i] for i in (0, 4, 5, 7)]
        direct = steps[-1]
        _close(sum(g["contribution"] for g in steps[:-1]), direct["contribution"])
        net = [g["fixed"] - g["broken"] for g in steps]
        changes = [g["fixed"] + g["broken"] for g in steps]
        n = direct["targets"]
        _check(sum(net[:-1]) == net[-1]
               and all(0 <= sum(changes) - 2*x <= 2*n for x in changes),
               "inconsistent grouped hit transitions")

        # Each correction requires a hit on the right and each regression
        # requires a miss. Translate every row to bounds on the same PS total.
        delta = net[1] + net[2]  # PR hits minus PS hits through PF
        bounds = [(g["fixed"], n - g["broken"]) for g in group[:4]]
        bounds.append((group[4]["broken"], n - group[4]["fixed"]))
        bounds.extend((g["fixed"] - delta, n - g["broken"] - delta) for g in group[5:])
        lo, hi = max(a for a, _ in bounds), min(b for _, b in bounds)
        _check(lo <= hi, "incompatible grouped PS hit counts")
        min_hits += lo
        max_hits += hi
    _check(min_hits <= hits("PS") <= max_hits, "group bounds contradict PS total")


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
        # place can change a strict decision at zero or −0.020.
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
        "# Inferring local prompt codes from earlier tokens", "",
        "All nine readers score the last 256 tokens of the same 64 familiar 16K histories "
        "with F2 at step 11,778. They share the 4K decoder, committed tokens and 16K lexical "
        "index. GL uses lexical lookup alone. GS and GR add a sparse correction over the "
        "local 4K window with 3,840 neural prompt codes.", "",
        "S makes one local lookup. F adds a second lookup with the same query. R uses "
        "feedback to revise the second query. PS replaces only the 3,840 local prompt codes "
        "in GS with linear predictions from tokens at lags 1, 2–4 and 5–16. P1 uses only "
        "the previous token. B rotates the PS prompt bits by 16 positions while keeping "
        "the active query fixed.", "",
        "PF and PR use the PS prompt codes with the F and R policies. A uses F lookup "
        "with R scoring weights. A − PR isolates query revision at a fixed readout.", "",
        "## Development decisions", "",
        "The primary decision concerns PS. The history, alignment and refinement checks "
        "are separate and cannot replace a missed primary requirement. Loss checks use "
        "unrounded simultaneous limits and exclude constant effects (†).", "",
    ]
    rules = (
        ("lexical", "Gain over GL", "1", "Mean ≥ 0.010 and lower > 0"),
        ("retention", "Retention against GS", "2", "Lower > −0.020"),
        ("hits", "Greedy hits", "1", "PS hits ≥ GL hits"),
        ("primary", "PS quality", "1–2", "All three preceding checks"),
        ("history", "More than one prior token", "3", "Lower > 0"),
        ("alignment", "Prompt bit alignment", "4", "Mean ≥ 0.005 and lower > 0"),
        ("refinement", "Query refinement", "6–7", "Both means ≥ 0.002 and both lower limits > 0"),
    )
    _table(lines, ("Check", "Rows", "Requirement", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][k] else "No") for k, label, idx, rule in rules))
    lines.extend(["## Paired loss differences", "",
                  "Positive values favor the right reader. Wins, ties and losses compare mean "
                  "loss per history. Corrections and regressions count changes in top-one "
                  "correctness. All nine effects share 20,000 draws of 16 whole histories per "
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
    lines.extend(["These estimates describe a reused development panel. They cannot establish "
                  "reliance on distant evidence, a speedup or gains on independent text.", ""])
    return "\n".join(lines)
