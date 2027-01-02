"""Ten paired loss contrasts for the ordinary and packed region-trust panels."""

from math import fsum

import numpy as np

from confirmation_training.binding import bind
from crossed_history.report import _table
from short_report_262 import count, interval, keys, near, number, require
from vote_state import DRAWS, SCOPES, SEED, stats

__all__ = ("LEVELS", "DIFFS", "decisions", "summarize", "validate", "render")

LEVELS = ("region", "stripe", "pooled", "keep", "return", "half", "safe", "recent",
          "native", "exchange_region", "exchange_pooled")
DIFFS = tuple((left, "region") for left in (
    "pooled", "stripe", "safe", "half", "return", "keep", "recent", "exchange_region", "native"
)) + (("exchange_pooled", "exchange_region"),)


def decisions(effects):
    """Apply the two separate criteria before rounding any means or limits."""
    def positive(name):
        e = effects[name]
        return e["scale"] > 0. and e["band"][0] > 0.

    location = (positive("pooled") and positive("stripe")
                and effects["pooled"]["mean"] >= .002)
    distance = all(positive(k) and effects[k]["trimmed"] > 0.
                   for k in ("recent", "exchange_region"))
    return dict(location=location, distance=distance)


# Retain vote_state's paired reduction and independent numerical check. These
# private bindings leave the original contrasts and decision rules untouched.
_contrasts = bind(stats.contrasts, DIFFS=DIFFS, decisions=decisions,
                  _draws=bind(stats._draws, DIFFS=DIFFS))


def _scope(panel):
    require(type(panel) is str and panel in SCOPES, "unknown development panel")
    _, _, n, groups = SCOPES[panel]
    return n * len(groups), groups


def summarize(panel, records):
    """Reduce per-history NLLs in contiguous domain blocks with adjacent partners.

    The caller checks the original history order, score provenance and state
    diagnostics. Each record maps all eleven names directly to scalar means.
    """
    pairs, groups = _scope(panel)
    require(type(records) is list and len(records) == 2 * pairs, "incomplete paired panel")
    for rec in records:
        keys(rec, LEVELS)
        for x in rec.values():
            require(isinstance(x, (int, float, np.integer, np.floating))
                    and not isinstance(x, bool) and 0. <= x <= 1.e40, "invalid history NLL")
    scores = {k: np.array([r[k] for r in records], dtype=np.float64) for k in LEVELS}
    levels = {k: stats._level(scores[k], groups) for k in LEVELS}
    matrix = np.column_stack([scores[a] - scores[b] for a, b in DIFFS])
    return validate(panel, dict(levels=levels, **_contrasts(panel, matrix)))


def _parts(row, groups, floor=-1.e40):
    keys(row["by_domain"], groups)
    total = number(row["mean"], floor)
    parts = [number(row["by_domain"][k], floor) for k in groups]
    require(near(total, fsum(parts) / len(groups)), "incorrect domain pooling")
    return [total, *parts]


def _signs(e, n, left_mean):
    good, bad, ties = (count(e[k], n) for k in ("better", "worse", "ties"))
    mu = e["mean"]
    require(good + bad + ties == n and (good or mu <= 1.e-12) and (bad or mu >= -1.e-12),
            "inconsistent pair signs")
    for sign, observed in ((1, good), (-1, bad)):
        required = sum(sign * v > 1.e-12 + 1.e-24 for v in e["by_domain"].values())
        require(required <= observed, "pair signs contradict domain means")
    removed = count(e["removed"], 3)
    trimmed = number(e["trimmed"])
    require(removed == min(good, 3) and (trimmed <= mu or near(trimmed, mu))
            and (removed or near(trimmed, mu)), "incorrect sensitivity")
    # The removed gains cannot exceed the total left loss. Their average
    # is at least the largest domain mean, since each domain has ≥10 pairs.
    total = n * mu - (n - removed) * trimmed
    lower = removed * max(0., *e["by_domain"].values())
    require((total <= n * left_mean or near(total, n * left_mean))
            and (total >= lower or near(total, lower)), "impossible removed gains")
    if good == removed:
        require(trimmed <= 1.e-12, "positive pairs remain after trimming")
    if good == n:
        require(trimmed >= 1.e-12 - 1.e-24, "lost positive pairs after trimming")


def validate(panel, summary):
    """Reconcile aggregate levels, signs, sensitivity, bands and both decisions."""
    n, groups = _scope(panel)
    s = summary
    keys(s, ("levels", "effects", "critical", "resample_error", "decisions"))
    require(number(s["resample_error"], 0.) < 1.e-12, "bootstrap reductions disagree")
    critical = number(s["critical"], 0.)
    keys(s["levels"], LEVELS)
    values = {}
    for name, level in s["levels"].items():
        keys(level, ("mean", "by_domain"))
        values[name] = _parts(level, groups, 0.)

    effects = s["effects"]
    keys(effects, [a for a, _ in DIFFS])
    for left, right in DIFFS:
        e = effects[left]
        keys(e, ("mean", "by_domain", "better", "worse", "ties", "scale",
                 "band", "pointwise", "removed", "trimmed"))
        for a, b, change in zip(values[left], values[right], _parts(e, groups), strict=True):
            require(near(a - b, change), "incorrect paired contrast")
        _signs(e, n, values[left][0])
        scale = number(e["scale"], 0.)
        mu, radius = e["mean"], critical * scale
        require(interval(e["band"]) == [mu - radius, mu + radius]
                and (scale == 0. or scale > 1.e-15), "incorrect simultaneous band")
        pointwise = interval(e["pointwise"])
        if scale == 0.:
            require(all(near(x, mu) for x in pointwise), "constant effect drift")
    require((critical > 0.) == any(e["scale"] > 0. for e in effects.values()),
            "incorrect family critical value")
    keys(s["decisions"], ("location", "distance"))
    require(all(type(v) is bool for v in s["decisions"].values())
            and s["decisions"] == decisions(effects), "incorrect decisions")
    return s


def render(panel, summary):
    """Return deterministic Markdown containing aggregate development results only."""
    s = validate(panel, summary)
    n, groups = _scope(panel)
    effects = s["effects"]

    def outcome(key):
        return "Passed" if s["decisions"][key] else "Did not pass"

    def span(bounds):
        return f"[{bounds[0]:+.7f}, {bounds[1]:+.7f}]"

    def contrast(a, b):
        return f"{a} − {b}" + (" †" if effects[a]["scale"] == 0. else "")

    out = [
        f"# Region trust on {panel} histories", "",
        f"The {2*n} histories form {n} reciprocal pairs, {n // len(groups)} per domain. "
        "Each contrast averages the two directions of a pair. Positive differences in "
        "nats per target favor the reader on the right. Only the last row compares "
        "two readers that both received exchanged openings.", "",
        "## Development decisions", "",
        "Both decisions use unrounded means and simultaneous lower limits. A dagger "
        "marks a zero-scale contrast, which cannot support either decision.", "",
    ]
    _table(out, ("Criterion", "Requirements", "Result"), (
        ("Location", "Positive lower limits against pooled and stripe, mean gain over pooled ≥ 0.002",
         outcome("location")),
        ("Distance", "Positive lower limits and positive trimmed gains against recent and exchange_region",
         outcome("distance")),
    ))
    out.extend(["## Paired loss differences", "",
                f"All ten contrasts share {DRAWS:,} draws of pairs within each domain "
                f"(PCG64 seed {SEED}). The simultaneous bands use the 97.5th percentile "
                f"of the maximum absolute standardized deviation, {s['critical']:.7f}. "
                "The two panels are assessed separately. Pointwise limits use the "
                "2.5th and 97.5th percentiles.", "",
                "Wins and losses refer to the right reader. Absolute gains at most 10⁻¹² "
                "count as ties. The sensitivity calculation drops the three largest "
                "positive pair gains or all positive pairs if fewer than three.", ""])
    rows = []
    for a, b in DIFFS:
        e = effects[a]
        signs = f'{e["better"]} / {e["worse"]} / {e["ties"]}'
        rows.append((contrast(a, b), f'{e["mean"]:+.7f}', span(e["band"]), span(e["pointwise"]),
                     signs, e["removed"], f'{e["trimmed"]:+.7f}'))
    _table(out, ("Left − right", "Gain", "Joint 97.5%", "Pointwise 95%", "Wins / losses / ties",
                 "Removed", "Trimmed gain"), rows)

    labels = tuple(k.title() if k != "qa" else "QA" for k in groups)
    out.extend(["## Paired gains by domain", ""])
    _table(out, ("Left − right", *labels),
           ((contrast(a, b), *(f'{effects[a]["by_domain"][k]:+.7f}' for k in groups))
            for a, b in DIFFS))
    out.extend(["## Negative log likelihood in nats per target", ""])
    _table(out, ("Reader", "Overall", *labels),
           ((p, *(f"{v:.7f}" for v in _parts(s["levels"][p], groups))) for p in LEVELS))
    out.extend(["These comparisons reuse development histories. They cannot establish an "
                "independent gain or show which earlier words a reader relied on.", ""])
    return "\n".join(out)
