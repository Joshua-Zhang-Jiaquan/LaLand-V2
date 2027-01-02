"""Paired development comparisons of bit allocation in the earlier-key archive."""

import numpy as np

import archive_report
from archive_report.report import _close, _group_tables, _outcomes
from confirmation_training.binding import bind
from crossed_history.report import _gain, _interval, _name, _table, _turns
from dot_code import report as dot
from history_profile import GROUPS
from width_trial import _check, _DOMAINS, _positive

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")
PATHS = ("RL", "RA", "R16", "Q", "C2", "M", "D4", "D2", "Raw", "Z", "T", "H")
PAIRS = (
    ("RL", "M"), ("M", "RA"), ("M", "Q"), ("C2", "M"), ("T", "M"),
    ("M", "Z"), ("Z", "Q"), ("D4", "M"), ("D2", "M"), ("Raw", "M"),
    ("H", "M"), ("M", "R16"), ("H", "Q"), ("D2", "Raw"),
)
_RULES = (
    *dot._RULES[:3],
    ("recovery", "Gain over C2", "4", "Mean ≥ 0.010 and lower > 0"),
    ("alignment", "Gain over rotated codes", "5", "Mean ≥ 0.005 and lower > 0"),
)


def _checks(effects):
    def gain(i, threshold):
        return _positive(effects[i]) and effects[i]["mean"] >= threshold

    def gap(i):
        return not effects[i]["descriptive"] and effects[i]["simultaneous"][1] < .020

    return dict(improves=gain(0, .010), retains=gap(1), address=gap(2),
                recovery=gain(3, .010), alignment=gain(4, .005))


# Bind the frozen archive reducer and its verifier without changing either study.
_validate_archive = bind(archive_report.validate, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks)


def _bounds(cells):
    """Bound M's unreported hits in one domain and occurrence group."""
    n = cells["RL", "M"]["targets"]
    # Orient every incident contrast as M minus the other path. Corrections
    # then require misses by M, and regressions require hits by M.
    changes = {}
    for (a, b), c in cells.items():
        if a == "M":
            changes[b] = c["fixed"], c["broken"], 1
        elif b == "M":
            changes[a] = c["broken"], c["fixed"], -1
    lo = max(broken for _, broken, _ in changes.values())
    hi = n - max(fixed for fixed, _, _ in changes.values())
    for (a, b), direct in cells.items():
        if "M" in (a, b):
            continue
        # All three extra edges must agree with the path via M in this group.
        fa, ba, sa = changes[a]
        fb, bb, sb = changes[b]
        left = cells["M", a] if sa == 1 else cells[a, "M"]
        right = cells["M", b] if sb == 1 else cells[b, "M"]
        for key in (("contribution", "gain") if n else ("contribution",)):
            _close(direct[key], sb * right[key] - sa * left[key])

        # Both paths may correct the same miss by M or break the same hit.
        # Those shared changes disappear from the direct A-to-B contrast.
        shared = ba + fb - direct["fixed"]
        _check(shared == fa + bb - direct["broken"]
               and max(0, fa + fb + ba + bb - n) <= shared <= min(fa, fb) + min(ba, bb),
               "inconsistent grouped corrections through M")
        lo = max(lo, ba + bb - shared)
        hi = min(hi, n - fa - fb + shared)
    _check(lo <= hi, "contradictory M group hits")
    return lo, hi


def _consistency(s):
    level = next(x for x in s["losses"] if x["path"] == "M")
    for row in s["effects"]:
        if row["descriptive"]:
            for value in row["pointwise"]:
                _close(value, row["mean"])
        else:
            _check(row["ties"] < 64, "all ties require a descriptive contrast")
        radius = 0. if row["descriptive"] else row["sd"] * s["critical"]
        _check(row["simultaneous"] == [row["mean"] - radius, row["mean"] + radius],
               "changed joint interval")
    for domain in (None, *_DOMAINS):
        grouped = {}
        for pair, r in zip(PAIRS, s["effects"], strict=True):
            part = r if domain is None else r["by_domain"][domain]
            mean = r["mean"] if domain is None else r["domains"][domain]
            _check((mean <= 0 or part["wins"]) and (mean >= 0 or part["losses"]),
                   "paired mean contradicts history outcomes")
            grouped[pair] = part["groups"]
        hits = level["correct"] if domain is None else level["by_domain"][domain]
        bounds = [_bounds({pair: g[name] for pair, g in grouped.items()}) for name in GROUPS]
        _check(sum(a for a, _ in bounds) <= hits <= sum(b for _, b in bounds),
               "grouped corrections contradict M hit total")


def validate(summary):
    """Reconcile the released aggregate. Replaying the bootstrap requires the histories."""
    try:
        dot._shape(summary)
        _validate_archive(summary)
        _consistency(summary)
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed archive summary") from exc
    return summary


_summarize = bind(archive_report.summarize, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks,
                  validate=validate)


def summarize(loss, hit, membership):
    """Reduce aligned 64 × 256 FP64 losses, Boolean hits and uint8 occurrence groups.

    Rows repeat English, Chinese, math and QA. Verify alignment upstream and
    derive membership from the complete 16K histories only after scoring.
    """
    _check(type(loss) is dict and type(hit) is dict and type(membership) is np.ndarray
           and all(type(x) is np.ndarray for x in (*loss.values(), *hit.values())),
           "expected ordinary arrays")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _summarize(loss, hit, membership)
    except FloatingPointError as exc:
        raise ValueError("unrepresentable archive statistics") from exc


def render(summary):
    """Return Markdown with all paired effects, decisions and group diagnostics."""
    s = validate(summary)
    effects = s["effects"]
    critical = ("undefined for constant contrasts" if s["critical"] is None
                else f'{s["critical"]:.7f}')
    lines = [
        "# MAIN-RATE-ARCHIVE development comparison", "",
        "All 12 paths score the same final 256 tokens of 64 reused 16K development histories "
        "with F2 at step 11,778. Each gain is left minus right loss in nats per target. "
        "Positive values favor the right path. W / T / L counts histories with lower, tied "
        "and higher loss on the right. Corrected / lost counts changes in greedy correctness.", "",
        "## Reader definitions", "",
        "R16 uses the full 16K neural input. All other paths use a 4K neural window and "
        "16K lexical history. RL uses local keys. RA adds 12,288 aligned earlier keys and "
        "uses global opportunity estimates. Q uses exact earlier dot products, local "
        "opportunity estimates and one byte of write surprise per earlier event. The coded "
        "paths and Z retain Q’s local estimates and surprise byte.", "",
        "M assigns four bits to the first 160 principal coordinates and two bits to the next "
        "320. D4 uses four bits for each of the first 320 coordinates. D2 uses two bits on "
        "all 640. Raw uses two bits on each centered original coordinate without projection. "
        "Each uses 160 code bytes per event. H uses 80 code bytes with four bits on the "
        "first 80 principal coordinates and two on the next 160. These five paths fit "
        "scalar quantizers by Lloyd’s algorithm on training data alone.", "",
        "T rotates M’s codes by 6,144 positions, leaving words and surprise aligned. "
        "Z keeps the exact FP32 projection on 480 principal axes. The earlier C2 uses "
        "equal-count bins on 160 principal axes at two bits each, or 40 code bytes.", "",
        "## Paired effects", "",
        "One joint 95% family covers all 14 contrasts. The 20,000 paired draws resample "
        "16 whole histories per domain with replacement using PCG64 seed 177313. "
        "Pointwise intervals use percentiles. The critical value for the maximum absolute "
        f"standardized deviation is {critical}. A dagger marks zero bootstrap variation.", "",
    ]
    _table(lines, ("Row", "Contrast", "Gain", "Pointwise 95%", "Joint 95%", "W / T / L",
                   "Corrected / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(effects, 1)))
    lines.extend([
        "## Development checks", "",
        "The first five contrasts have decision rules. Checks use unrounded joint bounds. "
        "Descriptive contrasts cannot pass. These results cannot establish a speedup, "
        "reliance on distant evidence or performance on independent histories.", "",
    ])
    _table(lines, ("Check", "Rows", "Criterion", "Met"),
           ((label, rows, rule, "Yes" if s["checks"][key] else "No")
            for key, label, rows, rule in _RULES))
    lines.extend(["## Reader levels", "", "Domain cells show mean loss and number correct.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Accuracy", *_DOMAINS),
           ((r["path"], f"{r['mean']:.6f}", f"{r['correct']:,}", f"{r['correct']/s['targets']:.3%}",
             *(f"{r['domains'][d]:.6f} · {r['by_domain'][d]:,}" for d in _DOMAINS))
            for r in s["losses"]))
    lines.extend(["## Loss differences by domain", ""])
    _table(lines, ("Contrast", *_DOMAINS),
           ((_name(r), *(_gain(r["domains"][d]) for d in _DOMAINS)) for r in effects))
    lines.extend([
        "## Groups by previous occurrence", "",
        "After scoring, the last earlier match in the 16K history determines each group. "
        "Inside means within the 4K crop. Boundary means outside the crop and at most "
        "4,096 positions back. Far means more than 4,096 back. Unseen means no earlier "
        "match. Headings give group sizes. Contributions divide summed gains by all "
        "16,384 targets or by all 4,096 targets within a domain. They sum to the mean "
        "before rounding. Within-group means use group sizes. A dash marks an empty group.", "",
    ])
    _group_tables(lines, effects)
    for d in _DOMAINS:
        lines.extend([f"<details><summary>{d} paired outcomes and occurrence groups</summary>", ""])
        _table(lines, ("Contrast", "W / T / L", "Corrected / lost"),
               ((_name(r), _outcomes(r["by_domain"][d]), _turns(r["by_domain"][d])) for r in effects))
        _group_tables(lines, effects, d)
        lines.extend(["</details>", ""])
    return "\n".join(lines)
