"""Paired loss and top-one comparisons for lexical scoring with prompt bits."""

from archive_report.report import _close, _group_tables, _outcomes, _validate_slice
from confirmation_training.binding import bind
from crossed_history.report import _name, _table, _turns
from history_profile import GROUPS
from prompt_codes import report as prompt
from width_trial import _check, _DOMAINS, _positive

__all__ = ("PATHS", "PAIRS", "summarize", "validate", "render")

PATHS = ("GL", "GS", "PS", "C", "B", "A", "F")
PAIRS = (("GL", "A"), ("C", "A"), ("B", "A"), ("F", "A"),
         ("GS", "A"), ("PS", "A"), ("GL", "C"), ("GL", "B"))


def _checks(rows):
    def gain(i, minimum):
        return _positive(rows[i]) and rows[i]["mean"] >= minimum

    lexical = rows[0]
    required = dict(
        lexical=gain(0, .010) and lexical["fixed"] >= lexical["broken"],
        content=gain(1, .005),
        alignment=gain(2, .005) and _positive(rows[3]),
        retention=not rows[4]["descriptive"] and rows[4]["simultaneous"][0] > -.020,
    )
    excluded = not lexical["descriptive"] and lexical["simultaneous"][1] < .010
    return dict(**required, advance=all(required.values()), excluded=excluded)


def _reconcile(rows, levels, domain):
    docs = 64 if domain is None else 16

    def counts(r):
        return r if domain is None else r["by_domain"][domain]

    def mean(r):
        return r["mean"] if domain is None else r["domains"][domain]

    def hits(p):
        r = levels[p]
        return r["correct"] if domain is None else r["by_domain"][domain]

    grouped = {}
    for (a, b), r in zip(PAIRS, rows, strict=True):
        _close(mean(r), mean(levels[a]) - mean(levels[b]))
        c = counts(r)
        _validate_slice(c, counts(rows[0]), docs, hits(a), hits(b), mean(r))
        _check((mean(r) <= 0. or c["wins"]) and (mean(r) >= 0. or c["losses"]),
               "document outcomes contradict paired loss")
        grouped[a, b] = c["groups"]

    minimum = maximum = 0
    for name in GROUPS:
        # Every correction to A requires a hit. Every regression requires a miss.
        direct = grouped["GL", "A"][name]
        n = direct["targets"]
        to_a = [groups[name] for (_, b), groups in grouped.items() if b == "A"]
        lo = max(g["fixed"] for g in to_a)
        hi = n - max(g["broken"] for g in to_a)
        for middle in ("C", "B"):
            first, last = grouped["GL", middle][name], grouped[middle, "A"][name]
            _close(first["contribution"] + last["contribution"], direct["contribution"])
            # A change undone on the second step cancels one correction and
            # one regression on a target with unchanged final correctness.
            cancelled = first["fixed"] + last["fixed"] - direct["fixed"]
            limit = min(first["fixed"], last["broken"]) + min(first["broken"], last["fixed"])
            _check(cancelled == first["broken"] + last["broken"] - direct["broken"]
                   and 0 <= cancelled <= limit
                   and cancelled + direct["fixed"] + direct["broken"] <= n,
                   "inconsistent grouped hit transitions")
            # Translate bounds on the intermediate hit count to bounds on A.
            delta = last["fixed"] - last["broken"]
            lo = max(lo, first["fixed"] + delta)
            hi = min(hi, n - first["broken"] + delta)
        _check(lo <= hi, "incompatible grouped A hit counts")
        minimum += lo
        maximum += hi
    _check(minimum <= hits("A") <= maximum, "group bounds contradict A total")


# Keep the original 64 × 256 reduction, occurrence checks and simultaneous
# interval validation. Private bindings leave the prompt-code study unchanged.
validate = bind(prompt.validate, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks, _reconcile=_reconcile)
summarize = bind(prompt.summarize, PATHS=PATHS, PAIRS=PAIRS, _checks=_checks, validate=validate)


def render(summary):
    """Render all eight effects, absolute reader scores and occurrence groups."""
    s = validate(summary)
    rows = s["effects"]
    q = "undefined for constant effects" if s["critical"] is None else f'{s["critical"]:.7f}'

    def span(pair):
        return f"[{pair[0]:+.8g}, {pair[1]:+.8g}]"

    lines = [
        "# Using prompt bits to adjust lexical scores", "",
        "All seven readers score the final 256 targets of the same 64 familiar histories "
        "with F2 at step 11,778. The new coefficients were fitted on 16K traces. "
        "Evaluation uses 4K neural traces with 16K lexical history.", "",
        "GL uses lexical lookup alone. A adds six coefficients to GL’s raw score using "
        "prompt bit agreements. It adjusts only words already offered by lexical matches "
        "in the last 3,840 prompt positions. C uses six coefficients on lexical variables "
        "alone. B fits its own coefficients after rotating the prompt keys left by 16 bits. "
        "F uses B’s rotated features with A’s coefficients. GS uses neural prompt states. "
        "PS substitutes predicted prompt codes directly.", "",
        "## Development decisions", "",
        "All checks use unrounded simultaneous limits. Constant effects (†) cannot pass "
        "an interval check. The exclusion check asks whether the gain over GL falls "
        "below the target. It is separate from the decision to advance.", "",
    ]
    rules = (
        ("lexical", "Gain over GL", "1", "Mean ≥ 0.010, lower > 0 and A hits ≥ GL hits"),
        ("content", "Gain over lexical variables", "2", "Mean ≥ 0.005 and lower > 0"),
        ("alignment", "Prompt bit alignment", "3–4", "Row 3 mean ≥ 0.005 and both lower limits > 0"),
        ("retention", "Retention against GS", "5", "Lower > −0.020"),
        ("advance", "Advance A", "1–5", "All four preceding checks"),
        ("excluded", "Target excluded", "1", "Upper < 0.010"),
    )
    _table(lines, ("Check", "Rows", "Requirement", "Met"),
           ((label, idx, rule, "Yes" if s["checks"][k] else "No") for k, label, idx, rule in rules))
    lines.extend(["## Paired loss differences", "",
                  "Positive values favor the right reader. Wins, ties and losses compare mean "
                  "loss per history. Corrections and regressions count changes in top-one "
                  "correctness. All eight effects share 20,000 draws of 16 whole histories "
                  "per domain with replacement (PCG64 seed 177313). Pointwise limits use "
                  "percentiles. Joint limits use the 95th percentile of the maximum absolute "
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
                  "to the overall gain before rounding. Within-group means use the counts "
                  "in the headings. A dash marks an empty group.", ""])
    _group_tables(lines, rows)
    lines.extend(["This reused development panel cannot establish gains on independent "
                  "text, reliance on distant evidence or a speedup.", ""])
    return "\n".join(lines)
