"""Markdown tables for the aggregate crossed-history comparison."""

from history_profile import GROUPS
from width_trial import _DOMAINS


_CHECKS = (
    ("local_history", "R4 to RL", "3", "Mean ≥ 0.01 and lower bound > 0"),
    ("retains_full", "RL loss relative to R16", "9", "Upper bound < 0.05"),
    ("archive", "RL to RA", "5", "Mean ≥ 0.01 and lower bound > 0"),
    ("alignment", "RA over local and rotated keys", "5 and 7", "Both lower bounds > 0"),
    ("beyond_lexical", "SX to RL", "12", "Mean ≥ 0.01 and lower bound > 0"),
)
_LABELS = ("Inside crop", "Across boundary", "Beyond 4,096", "Unseen")


def _table(out, headings, rows):
    out.append("| " + " | ".join(headings) + " |")
    out.append("| " + " | ".join(["---"] + ["---:"] * (len(headings) - 1)) + " |")
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def _gain(x):
    return "—" if x is None else f"{x:+.6f}"


def _interval(pair):
    return f"[{_gain(pair[0])}, {_gain(pair[1])}]"


def _turns(row):
    return f"{row['fixed']:,} / {row['broken']:,}"


def _name(row):
    return f"{row['left']} − {row['right']}"


def render(summary):
    """Format a summary identically before and after sorting JSON object keys."""
    s = summary
    effects = s["effects"]
    lines = [
        "# Neural history, lexical lookup and archived keys", "",
        f"All 21 paths score the same {s['targets']:,} targets across {s['documents']} "
        "development histories. Each contrast subtracts the right loss from the left "
        "in nats per target. Positive values favor the right path.", "",
        "N is native, C calibrated, L complete lexical, S shared, R contextual and "
        "A the alternative reader. A 4 or 16 indicates matched 4K or 16K inputs. "
        "C4_16, LX and SX pair a 4K model with a 16K lookup. Their top-one predictions "
        "are measured alongside their loss.", "",
        "RL, AL, RA, AA, RP and AP keep the 4K model, 16K lexical history and current "
        "crop keys. The suffix L uses only local semantic keys, A adds archived earlier "
        "keys and P rotates those earlier keys by half as a placebo.", "",
        "## Paired loss contrasts", "",
        f"All 12 effects use {s['draws']:,} shared whole-document bootstrap draws "
        f"stratified by domain (PCG64 seed {s['seed']}). The two 95% intervals are "
        "pointwise percentiles and simultaneous standardized bands. Wins, ties and "
        "losses compare mean loss per document for the right path. Fixed and broken "
        "count individual changes in top-one correctness.", "",
    ]
    _table(lines, ("Effect", "Gain", "Pointwise 95%", "Simultaneous 95%",
                   "Wins / ties / losses", "Fixed / broken"),
           ((f"{i}. {_name(e)}" + (" †" if e["descriptive"] else ""), _gain(e["mean"]),
             _interval(e["pointwise"]), _interval(e["simultaneous"]),
             f"{e['wins']} / {e['ties']} / {e['losses']}", _turns(e))
            for i, e in enumerate(effects, 1)))
    lines.extend(["## Development diagnostics", "",
                  "All bounds below use unrounded simultaneous intervals. A descriptive "
                  "effect (†) cannot satisfy a check. These comparisons do not establish "
                  "causal use of distant evidence or performance on fresh histories.", ""])
    _table(lines, ("Comparison", "Effects", "Criterion", "Met"),
           ((label, numbers, rule, "Yes" if s["checks"][key] else "No")
            for key, label, numbers, rule in _CHECKS))

    lines.extend(["## Loss gains by domain", ""])
    _table(lines, ("Effect", *_DOMAINS),
           ((_name(e), *(_gain(e["domains"][d]) for d in _DOMAINS)) for e in effects))

    lines.extend(["## Contribution to the overall gain", "",
                  "The last earlier occurrence of the target in the 16K history assigns "
                  "its group after scoring. Across boundary means outside the crop but "
                  "at most 4,096 positions back. Each column divides its summed gain by "
                  "the full target count. The four contributions add to the overall "
                  "gain before rounding.", ""])
    first = effects[0]["groups"]
    _table(lines, ("Effect", *[f"{label} ({first[g]['targets']:,})"
                               for label, g in zip(_LABELS, GROUPS, strict=True)], "Overall"),
           ((_name(e), *(_gain(e["groups"][g]["contribution"]) for g in GROUPS),
             _gain(e["mean"])) for e in effects))
    lines.extend(["<details><summary>Within-group gains and changed predictions</summary>", "",
                  "Each cell gives the mean gain within that group followed by fixed / broken. "
                  "A dash marks an empty group.", ""])

    def cell(g):
        return f"{_gain(g['gain'])} · {_turns(g)}" if g["targets"] else "—"

    _table(lines, ("Effect", *_LABELS),
           ((_name(e), *(cell(e["groups"][g]) for g in GROUPS)) for e in effects))
    lines.extend(["</details>", "", "## Reader scores", "",
                  "Each domain cell gives mean loss and the number correct.", ""])
    _table(lines, ("Path", "Loss", "Correct", "Top one", *_DOMAINS),
           ((v["path"], f"{v['mean']:.6f}", f"{v['correct']:,}", f"{v['correct']/s['targets']:.3%}",
             *(f"{v['domains'][d]:.6f} · {v['by_domain'][d]:,}" for d in _DOMAINS))
            for v in s["losses"]))
    return "\n".join(lines)
