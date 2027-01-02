"""Paired development comparisons for selective reads of archived key bytes."""

import archive_report
from archive_report.report import _close, _group_tables, _outcomes
from confirmation_training.binding import bind
from crossed_history.report import _gain, _interval, _name, _table, _turns
from history_profile import GROUPS
from rate_archive import report as rate
from width_trial import _check, _DOMAINS, _positive

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")

PATHS = ("RL", "RA", "R16", "Q", "C2", "M", "H", "S", "C", "P", "Stride", "Recent", "Rotate", "Cascade")
PAIRS = (
    ("C", "S"), ("P", "S"), ("H", "S"), ("Stride", "S"), ("Recent", "S"), ("Rotate", "S"),
    ("S", "M"), ("S", "Q"), ("S", "RA"), ("RL", "S"), ("C2", "S"), ("S", "R16"),
    ("Cascade", "S"), ("M", "Q"), ("H", "Q"), ("C", "P"), ("P", "M"), ("Stride", "Cascade"),
)
_RULES = (
    ("increment", "Gain over C", "1", "Mean ≥ 0.005 and lower > 0"),
    ("allocation", "Gain over P and H", "2–3", "Both means ≥ 0.002 and both lower > 0"),
    ("selection", "Choice of keys", "4–6", "Row 4 mean ≥ 0.002 and all three lower > 0"),
    ("retain", "Gap to M", "7", "Upper < 0.010"),
    ("address", "Gap to Q", "8", "Upper < 0.020"),
)


def _checks(effects):
    def gain(i, margin):
        return _positive(effects[i]) and effects[i]["mean"] >= margin

    def gap(i, margin):
        return not effects[i]["descriptive"] and effects[i]["simultaneous"][1] < margin

    return dict(increment=gain(0, .005),
                allocation=gain(1, .002) and gain(2, .002),
                selection=gain(3, .002) and _positive(effects[4]) and _positive(effects[5]),
                retain=gap(6, .010), address=gap(7, .020))


def _bounds(cells):
    """Use the earlier verifier's central-reader role for S within one group."""
    # The verifier calls its central path M. Swap the two names bijectively
    # for this calculation alone, retaining every edge and its orientation.
    names = {"S": "M", "M": "S"}
    relabeled = {(names.get(a, a), names.get(b, b)): c for (a, b), c in cells.items()}
    try:
        return rate._bounds(relabeled)
    except ValueError as exc:
        raise ValueError("inconsistent group gains or corrections through S") from exc


def _consistency(s):
    """Check joint limits, signs, five triangle identities and feasible S hit counts."""
    level = next(x for x in s["losses"] if x["path"] == "S")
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
               "grouped corrections contradict S hit total")


# Preserve the registered input, group and joint bootstrap checks in private
# bindings. No prior reducer or its public path names change.
_validate_archive = bind(archive_report.validate, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks)
validate = bind(rate.validate, _validate_archive=_validate_archive, _consistency=_consistency)
_summarize = bind(archive_report.summarize, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks,
                  validate=validate)
summarize = bind(rate.summarize, _summarize=_summarize)


def render(summary):
    """Render the full family, decisions, absolute scores and occurrence groups."""
    s = validate(summary)
    effects = s["effects"]
    critical = ("undefined for constant contrasts" if s["critical"] is None
                else f'{s["critical"]:.7f}')
    lines = [
        "# MAIN-SPARSE-KEYS development comparison", "",
        "All 14 readers predict the final 256 supplied tokens of 64 reused 16K histories "
        "with F2 at step 11,778. Gains subtract right loss from left loss in nats per target. "
        "Positive differences favor the right reader. W / T / L counts histories with lower, "
        "tied and higher loss on the right. Corrected / lost counts changes in greedy correctness.", "",
        "## Reader definitions", "",
        "R16 uses the full 16K neural input. The other readers use a 4K neural window and "
        "16K lexical history. RL uses local keys. RA adds 12,288 aligned earlier keys with "
        "global opportunity estimates. Q keeps exact earlier dot products with local estimates "
        "and one byte of write surprise per event. C2, M and H use 40, 160 and 80 key bytes "
        "respectively, with the same surprise byte.", "",
        "Every new reader stores M’s full 160-byte key for each earlier event. C reads the first "
        "64 bytes of every key. P reads the first 80. S starts with C and reads the remaining "
        "96 bytes for the 2,048 highest scores. Stride refines every sixth key starting at "
        "zero-based offset 5. Recent refines the newest 2,048. Rotate shifts S’s selected "
        "indices by 6,144 positions modulo 12,288 and reads the original keys at those indices.", "",
        "Cascade starts with C, reads the next 16 bytes for the top 4,608 keys, then reads "
        "the last 80 bytes for the top 1,536 within that set by refined score. S, P, Stride, "
        "Recent, Rotate and Cascade each read 80 logical key bytes per event on average. "
        "Like H, each reads 983,040 key bytes per query. This does not imply equal storage, "
        "memory traffic or runtime. These figures exclude the surprise byte.", "",
        "## Paired effects", "",
        "All 18 contrasts share one joint 95% family. We resample 16 whole histories per "
        "domain with replacement on each of 20,000 paired draws using PCG64 seed 177313. "
        "Pointwise limits use percentiles. The 95th percentile of the maximum absolute "
        f"standardized deviation is {critical}. A dagger marks zero bootstrap variation.", "",
    ]
    _table(lines, ("Row", "Contrast", "Gain", "Pointwise 95%", "Joint 95%", "W / T / L",
                   "Corrected / lost"),
           ((i, _name(r) + (" †" if r["descriptive"] else ""), _gain(r["mean"]),
             _interval(r["pointwise"]), _interval(r["simultaneous"]), _outcomes(r), _turns(r))
            for i, r in enumerate(effects, 1)))
    lines.extend([
        "## Development checks", "",
        "The first eight contrasts have decision rules. Checks use unrounded joint bounds. "
        "Descriptive contrasts cannot pass. These development comparisons cannot establish "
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
        "After scoring, the last earlier match in each 16K history determines its group. "
        "Inside means within the 4K crop. Boundary means outside the crop and at most "
        "4,096 positions back. Far means more than 4,096 back. Unseen means no earlier "
        "match. Contributions divide summed gains by all 16,384 targets or by all 4,096 "
        "targets in a domain. They sum to the mean before rounding. Within-group means "
        "use group sizes in the headings. A dash marks an empty group.", "",
    ])
    _group_tables(lines, effects)
    for d in _DOMAINS:
        lines.extend([f"<details><summary>{d} paired outcomes and occurrence groups</summary>", ""])
        _table(lines, ("Contrast", "W / T / L", "Corrected / lost"),
               ((_name(r), _outcomes(r["by_domain"][d]), _turns(r["by_domain"][d])) for r in effects))
        _group_tables(lines, effects, d)
        lines.extend(["</details>", ""])
    return "\n".join(lines)
