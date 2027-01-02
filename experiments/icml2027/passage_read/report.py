"""Seven paired comparisons of passage reads on each development panel."""

import numpy as np

from confirmation_training.binding import bind
from crossed_history.report import _table
from region_trust.report import _parts, _scope, _signs
from short_report_262 import at_most, interval, keys, near, number, require
from vote_state import DRAWS, SCOPES, SEED, stats

__all__ = ("LEVELS", "DIFFS", "decisions", "summarize", "validate", "render")

LEVELS = ("read", "safe", "rotate", "donor", "recent", "exchange", "native", "flat")
DIFFS = tuple((name, "read") for name in LEVELS[1:])


def decisions(effects):
    """Apply unrounded criteria. Weighting is a separate diagnostic."""
    def robust(name):
        e = effects[name]
        return e["scale"] > 0. and e["band"][0] > 0. and e["trimmed"] > 0.

    association = (all(robust(k) for k in ("safe", "rotate", "donor"))
                   and effects["safe"]["mean"] >= .002)
    distance = robust("recent") and robust("exchange")
    return dict(association=association, distance=distance, weighting=robust("flat"),
                advance=association and distance)


# vote_state.contrasts fixes ten columns. Only its draw routine is generic,
# including the check against a second reduction by direct indexing.
_draws = bind(stats._draws, DIFFS=DIFFS)


def _contrasts(matrix, groups):
    pairs = matrix.reshape(-1, 2, len(DIFFS)).mean(1)
    strata = pairs.reshape(len(groups), -1, len(DIFFS))
    samples, error = _draws(pairs, strata.shape[1])
    constant = (np.ptp(strata, axis=1) == 0.).all(0)
    scale = samples.std(0, ddof=1)
    scale[constant | (scale <= 1.e-15)] = 0.
    standardized = np.divide(np.abs(samples - pairs.mean(0)), scale,
                             out=np.zeros_like(samples), where=scale > 0.)
    critical = float(np.quantile(standardized.max(1), .975, method="linear"))
    effects = {}
    for j, (name, _) in enumerate(DIFFS):
        gains = pairs[:, j]
        better = int(np.sum(gains > 1.e-12))
        worse = int(np.sum(gains < -1.e-12))
        removed = min(better, 3)
        level = stats._level(gains, groups)
        mu, radius = level["mean"], critical * float(scale[j])
        effects[name] = dict(level, better=better, worse=worse, ties=len(gains) - better - worse,
                             scale=float(scale[j]), band=[mu - radius, mu + radius],
                             pointwise=np.quantile(samples[:, j], [.025, .975]).tolist(),
                             removed=removed, trimmed=float(np.sort(gains)[:len(gains)-removed].mean()))
    return dict(critical=critical, resample_error=error, effects=effects,
                decisions=decisions(effects))


def summarize(panel, records):
    """Reduce adjacent reciprocal histories within contiguous domain blocks.

    The caller verifies history order and supplies eight mean NLLs per history.
    """
    n, groups = _scope(panel)
    require(type(records) is list and len(records) == 2 * n, "incomplete paired panel")
    for rec in records:
        keys(rec, LEVELS)
        for x in rec.values():
            require(isinstance(x, (int, float, np.integer, np.floating))
                    and not isinstance(x, (bool, np.timedelta64)) and 0. <= x <= 1.e40,
                    "invalid history NLL")
    scores = {k: np.array([r[k] for r in records], dtype=np.float64) for k in LEVELS}
    levels = {k: stats._level(scores[k], groups) for k in LEVELS}
    matrix = np.column_stack([scores[a] - scores[b] for a, b in DIFFS])
    return validate(panel, dict(levels=levels, **_contrasts(matrix, groups)))


def validate(panel, summary):
    """Reconcile pooled and domain losses, paired signs, limits and decisions."""
    n, groups = _scope(panel)
    s = summary
    keys(s, ("levels", "effects", "critical", "resample_error", "decisions"))
    require(number(s["resample_error"], 0.) < 1.e-12, "bootstrap reductions disagree")
    critical = number(s["critical"], 0.)
    keys(s["levels"], LEVELS)
    values = {}
    for k, item in s["levels"].items():
        keys(item, ("mean", "by_domain"))
        values[k] = _parts(item, groups, 0.)

    effects = s["effects"]
    keys(effects, LEVELS[1:])
    for left, right in DIFFS:
        e = effects[left]
        keys(e, ("mean", "by_domain", "better", "worse", "ties", "scale",
                 "band", "pointwise", "removed", "trimmed"))
        for a, b, gain in zip(values[left], values[right], _parts(e, groups), strict=True):
            require(near(a - b, gain), "incorrect paired contrast")
        _signs(e, n, values[left][0])
        scale = number(e["scale"], 0.)
        mu, radius = e["mean"], critical * scale
        require(interval(e["band"]) == [mu - radius, mu + radius]
                and (scale == 0. or scale > 1.e-15), "incorrect simultaneous band")
        # The maximum absolute standardized deviation bounds both tails
        # of every pointwise interval under the same draws.
        lo, hi = interval(e["pointwise"])
        at_most(mu - radius, lo)
        at_most(hi, mu + radius)
    require((critical > 0.) == any(e["scale"] > 0. for e in effects.values()),
            "incorrect family critical value")
    expected = decisions(effects)
    keys(s["decisions"], expected)
    require(all(type(v) is bool for v in s["decisions"].values())
            and s["decisions"] == expected, "incorrect decisions")
    return s


def render(panel, summary):
    """Return deterministic Markdown with aggregate development results only."""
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
        f"# Passage reads on {panel} histories", "",
        f"The {2*n} histories of {SCOPES[panel][0]:,} tokens form {n} reciprocal pairs, "
        f"{n // len(groups)} per domain. "
        "Each contrast averages both directions of a pair. Positive differences in "
        "nats per target favor `read`.", "",
        "`read` mixes the unchanged `safe` distribution with a token histogram from four "
        "retrieved passages. `flat` averages the same four value blocks uniformly. "
        "`rotate` shifts the selected values by half the opening blocks while keeping "
        "the ranks fixed. `donor` takes only the histogram from the partner’s opening. "
        "`exchange` uses the partner’s opening for both `safe` and the histogram. "
        "`recent` is the calibrated reader on the cropped history. `native` is the base model.", "",
        "## Development decisions", "",
        "A robust gain requires positive scale, a positive simultaneous lower limit "
        "and a positive trimmed gain. A dagger marks a zero-scale contrast. "
        "All decisions use unrounded estimates.", "",
    ]
    _table(out, ("Criterion", "Requirements", "Result"), (
        ("Association", "Robust gains over safe, rotate and donor, mean gain over safe ≥ 0.002",
         outcome("association")),
        ("Distance", "Robust gains over recent and exchange", outcome("distance")),
        ("Weighting", "Robust gain over flat, diagnostic only", outcome("weighting")),
        ("Advance", "Both association and distance pass", outcome("advance")),
    ))
    out.extend(["## Paired loss differences", "",
                f"All seven contrasts share {DRAWS:,} draws of pairs within each domain "
                f"(PCG64 seed {SEED}). Each panel uses its own 97.5th percentile of "
                "the maximum absolute standardized deviation for simultaneous bands. "
                f"The critical value here is {s['critical']:.7f}. Pointwise limits use "
                "the 2.5th and 97.5th percentiles.", "",
                "Wins and losses refer to `read`. Absolute gains at most 10⁻¹² count as ties. "
                "Trimming removes the three largest positive pair gains or all positive "
                "pairs if fewer than three.", ""])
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
    out.extend(["These comparisons reuse development histories. They cannot establish "
                "a gain on an independent population.", ""])
    return "\n".join(out)
