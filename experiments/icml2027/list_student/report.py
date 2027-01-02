"""Paired development losses and greedy changes for fixed-list distillation."""

import numpy as np

from archive_report.report import _close, _count, _group_tables, _outcomes, _validate_slice
from crossed_history import _complete, _level, _paired
from crossed_history.report import _gain, _interval, _table, _turns
from history_profile import GROUPS
from stream_keys.report import _band, _finite, _means, _paired_groups
from width_trial import _check, _DOMAINS, _keys, _positive, _reduce

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")
PATHS = ("S", "N", "A", "M", "Q", "O", "X")
PAIRS = (("S", "M"), ("N", "M"), ("A", "M"), ("S", "A"), ("S", "N"),
         ("S", "Q"), ("Q", "M"), ("O", "M"), ("M", "X"))
_MASKS = ("far", "unseen")
_META = dict(documents=64, targets=16384, seed=177313, draws=20000)
_DOCS = ("wins", "ties", "losses")
_CHANGES = ("fixed", "broken")
_BAND = ("left", "right", "mean", "sd", "pointwise", "simultaneous", "descriptive",
         "domains", "by_domain")


def _checks(rows):
    def gain(row, minimum):
        return _positive(row) and row["mean"] >= minimum

    primary = dict(over_S=gain(rows[0], .010), over_N=gain(rows[1], .010),
                   hits=rows[0]["fixed"] >= rows[0]["broken"])
    return dict(**primary, advance=all(primary.values()), specific=gain(rows[2], .005))


def _masked(row, name, diff, mask):
    # Keep every history in the bootstrap, even when the mask is empty.
    doc = np.where(mask, diff, 0.).mean(axis=1)

    def counts(source, values):
        group = source["groups"][name]
        return dict(wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                    losses=int((values < 0).sum()), denominator=256 * len(values),
                    targets=group["targets"], fixed=group["fixed"], broken=group["broken"])

    parts = {d: counts(row["by_domain"][d], doc[i::4]) for i, d in enumerate(_DOMAINS)}
    return dict(left=row["left"], right=row["right"], group=name, by_domain=parts,
                **counts(row, doc)), doc


def summarize(loss, hit, groups):
    """Aggregate 64 × 256 FP64 losses, Boolean hits and integer occurrence labels.

    The caller verifies alignment and frozen fits. Assign history_profile.bucket
    labels from full prefixes after scoring. Histories rotate by domain.
    """
    _keys(loss, PATHS)
    _keys(hit, PATHS)
    x = {p: _complete(loss[p], np.float64) for p in PATHS}
    h = {p: _complete(hit[p], np.bool_) for p in PATHS}
    _check(GROUPS == ("inside", "boundary", "far", "unseen") and isinstance(groups, np.ndarray)
           and not np.ma.isMaskedArray(groups) and groups.shape == (64, 256)
           and groups.dtype.kind in "iu" and groups.min() >= 0 and groups.max() < len(GROUPS),
           "invalid full-prefix occurrence labels")
    labels = np.asarray(groups, dtype=np.uint8)
    levels = [_level(p, x[p], h[p]) for p in PATHS]
    items = [_paired(a, b, x, h, labels) for a, b in PAIRS]
    diff = x["S"] - x["M"]
    for name in _MASKS:
        items.append(_masked(items[0][0], name, diff, labels == GROUPS.index(name)))
    s = _reduce(levels, items)
    s["checks"] = _checks(s["effects"])
    return validate(s)


def _reconcile(rows, levels, domain):
    docs = 64 if domain is None else 16
    n = docs * 256

    def counts(row):
        return row if domain is None else row["by_domain"][domain]

    def mean(row):
        return row["mean"] if domain is None else row["domains"][domain]

    def hits(path):
        level = levels[path]
        return level["correct"] if domain is None else level["by_domain"][domain]

    direct = rows[:len(PAIRS)]
    anchor = counts(direct[0])
    by_pair = {}
    for (a, b), row in zip(PAIRS, direct, strict=True):
        _close(mean(row), mean(levels[a]) - mean(levels[b]))
        _validate_slice(counts(row), anchor, docs, hits(a), hits(b), mean(row))
        by_pair[a, b] = counts(row)["groups"]

    # Every route through another student must recover S to M within each
    # occurrence group. A correction on one leg can be undone on the other.
    for middle in ("N", "A", "Q"):
        for name, target in anchor["groups"].items():
            first, second = by_pair["S", middle][name], by_pair[middle, "M"][name]
            _close(target["contribution"], first["contribution"] + second["contribution"])
            cancelled = first["fixed"] + second["fixed"] - target["fixed"]
            limit = min(first["fixed"], second["broken"]) + min(first["broken"], second["fixed"])
            _check(cancelled == first["broken"] + second["broken"] - target["broken"]
                   and 0 <= cancelled <= limit
                   and target["fixed"] + target["broken"] + cancelled <= target["targets"],
                   "inconsistent grouped hit transitions")

    for name, row in zip(_MASKS, rows[len(PAIRS):], strict=True):
        g, c = anchor["groups"][name], counts(row)
        _close(mean(row), g["contribution"])
        _check(_count(c["denominator"], n) == n, "incorrect masked denominator")
        _check(all(_count(c[k], n) == g[k] for k in ("targets", *_CHANGES)),
               "masked counts disagree with S to M")
        _check(sum(_count(c[k], docs) for k in _DOCS) == docs
               and c["wins"] + c["losses"] <= c["targets"], "impossible masked outcomes")

    for row in rows:
        c = counts(row)
        _check((mean(row) <= 0. or c["wins"] > 0) and (mean(row) >= 0. or c["losses"] > 0),
               "document outcomes contradict the mean")
        if domain is None and c["ties"] == docs:
            _check(row["descriptive"], "all-tie contrast must be constant")


def validate(summary):
    """Reconcile the aggregate panel. Replaying percentiles requires the paired inputs."""
    s = summary
    _keys(s, (*_META, "losses", "effects", "critical", "interactions", "checks"))
    _check(all(type(s[k]) is int and s[k] == v for k, v in _META.items())
           and s["interactions"] == [], "incorrect development family")
    levels, rows = s["losses"], s["effects"]
    _check(type(levels) is list and len(levels) == len(PATHS)
           and type(rows) is list and len(rows) == len(PAIRS) + len(_MASKS), "incomplete panel")
    for p, r in zip(PATHS, levels, strict=True):
        _keys(r, ("path", "mean", "domains", "correct", "by_domain"))
        _means(r)
        _check(r["path"] == p and r["mean"] >= 0. and min(r["domains"].values()) >= 0.
               and _count(r["correct"], 16384) == sum(_count(n, 4096) for n in r["by_domain"].values()),
               "incorrect reader level")
    critical = s["critical"]
    _check(critical is None or _finite(critical) and critical > 0., "invalid critical value")
    for i, r in enumerate(rows):
        full = i < len(PAIRS)
        totals = _DOCS + _CHANGES + (() if full else ("targets", "denominator"))
        fields = totals + (("groups",) if full else ())
        _keys(r, _BAND + fields + (() if full else ("group",)))
        _check((r["left"], r["right"]) == (PAIRS[i] if full else PAIRS[0])
               and (full or r["group"] == _MASKS[i-len(PAIRS)]), "incorrect contrast order")
        _means(r)
        _band(r, critical)
        parts = list(r["by_domain"].values())
        for part in parts:
            _keys(part, fields)
        for k in totals:
            _check(r[k] == sum(_count(p[k], 4096) for p in parts), "domain counts disagree")
        if full:
            for part in (r, *parts):
                _keys(part["groups"], GROUPS)
                for g in part["groups"].values():
                    _keys(g, ("targets", "gain", "contribution", *_CHANGES))
                    for k in ("targets", *_CHANGES):
                        _count(g[k], 16384)
            _paired_groups(r, parts)
    _check((critical is None) == all(r["descriptive"] for r in rows), "wrong constant family")
    indexed = dict(zip(PATHS, levels, strict=True))
    for domain in (None, *_DOMAINS):
        _reconcile(rows, indexed, domain)
    _check(s["checks"] == _checks(rows) and all(type(v) is bool for v in s["checks"].values()),
           "inconsistent decisions")
    return s


def _name(row):
    suffix = {"far": " · far repeats", "unseen": " · first mentions"}
    return f'{row["left"]} − {row["right"]}' + suffix.get(row.get("group"), "")


def render(summary):
    """Render the prespecified family and the two separate development decisions."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for constant effects" if s["critical"] is None else f'{s["critical"]:.7f}'
    lines = [
        "# Distilling contextual scores onto a fixed candidate list", "",
        "All seven readers score the same final 256 tokens in 64 reused 16K development histories "
        "with F2 at step 11,778. Loss is in nats per target.", "",
        "S uses hard labels. N, A and M mix equal parts hard and soft supervision. "
        "N uses native probabilities. A transfers the teacher's total mass on listed repeats "
        "while preserving their native odds. M transfers candidate-specific teacher scores. "
        "Q uses only the soft targets from M. Each uses one S search. O is the earlier "
        "one-update reader and X is the full contextual teacher.", "",
        "## Development decisions", "",
        "M is the designated student. The candidate-specific check is separate from the "
        "decision to advance M. Both use unrounded simultaneous limits. Constant contrasts "
        "(†) cannot pass a loss check.", "",
    ]
    rules = (
        ("over_S", "M over S", "1", "Mean ≥ 0.010 and lower > 0"),
        ("over_N", "M over N", "2", "Mean ≥ 0.010 and lower > 0"),
        ("hits", "Greedy hits", "1", "At least as many correct for M as for S"),
        ("advance", "Advance M", "1 and 2", "All three preceding checks"),
        ("specific", "Candidate-specific transfer", "3", "Mean ≥ 0.005 and lower > 0"),
    )
    _table(lines, ("Check", "Rows", "Criterion", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][key] else "No") for key, label, idx, rule in rules))
    lines.extend(["## Paired loss contrasts", "",
                  "Positive differences favor the right reader. Wins, ties and losses compare "
                  "document means. Fixed / lost counts changes in greedy correctness. Rows 10 "
                  f"and 11 sum gains on {rows[9]['targets']:,} far repeats and {rows[10]['targets']:,} "
                  "first mentions respectively. Each divides by all 16,384 targets. A history "
                  "without a matching target contributes zero.", "",
                  "All 11 effects share 20,000 paired draws of whole documents within domains "
                  "(PCG64 seed 177313). Pointwise intervals use percentiles. Joint intervals use "
                  f"the 95th percentile of the largest absolute standardized deviation, {q}. "
                  "These intervals describe a reused panel at one training seed. They cannot "
                  "establish independent gains, a mechanism or performance at longer lengths.", ""])
    _table(lines, ("Row", "Left − right", "Gain", "Pointwise 95%", "Joint 95%",
                   "Wins / ties / losses", "Fixed / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(rows, 1)))
    lines.extend(["## Reader scores", "",
                  "Each domain cell gives mean loss and correct predictions out of 4,096.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f'{r["mean"]:.6f}', f'{r["correct"]:,}', f'{r["correct"]/16384:.3%}',
             *(f'{r["domains"][d]:.6f} · {r["by_domain"][d]:,}' for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Gains and greedy changes by domain", "",
                  "Each cell gives loss gain and fixed / lost predictions. Rows 10 and 11 "
                  "use all 4,096 targets in that domain as the denominator.", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(f'{_gain(r["domains"][d])} · {_turns(r["by_domain"][d])}' for d in _DOMAINS))
            for r in rows))
    lines.extend(["## Groups by previous occurrence", "",
                  "After scoring, the last match in the full prefix determines each group. "
                  "Inside means within the final 4K crop. Boundary means outside that crop "
                  "but at most 4,096 tokens back. Far means more than 4,096 tokens back. "
                  "Unseen marks first mentions. Gains in a group cannot establish reliance "
                  "on older evidence.", "",
                  "The four contributions sum to each overall gain before rounding. "
                  "Within-group means divide by the indicated counts. A dash marks an empty group.", ""])
    _group_tables(lines, rows[:len(PAIRS)])
    return "\n".join(lines)
