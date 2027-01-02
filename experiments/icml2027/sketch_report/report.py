"""Render aggregate tables from the bounded search study."""

from width_trial import _DOMAINS

_ARMS = ("L", "S", "F", "R")
_READERS = ("native", "calibrated", "contextual", *_ARMS)


def _table(out, headers, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"
    out.extend([line(headers), line(["---"] * len(headers))])
    out.extend(line(items) for items in rows)
    out.append("")


def _number(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def _interval(pair):
    return f"[{pair[0]:.6f}, {pair[1]:.6f}]"


def _contrast(e):
    return e["left"] + " − " + e["right"]


def _readers(out, summary, domain=None):
    def values(row):
        r = row if domain is None else row["domains"][domain]
        return [r["targets"], _number(r["nll"]), r["hits"],
                _number(100 * r["hit_rate"] if r["targets"] else None, 4),
                r["wins"], r["regressions"], _number(r["hit_change_pp"], 4)]
    metrics = ["Targets", "NLL", "Hits", "Top one %", "Wins", "Regressions", "Change (pp)"]
    _table(out, ["Reader", *metrics],
           ([arm, *values(summary["readers"][arm])] for arm in _READERS))
    _table(out, ["Reader", "Subset", *metrics],
           ([arm, group, *values(summary["diagnostics"][arm][group])] for arm in _ARMS
            for group in ("repeated", "reserved", "unsupported")))


def render(summary):
    """Return public Markdown for the registered comparisons and descriptive diagnostics."""
    s = summary
    critical = _number(s["critical"]) if s["critical"] is not None else "undefined (all fixed)"
    out = ["# Bounded address search on the F2 development panel", "",
           "All readers use the same 64 documents and 16,384 accepted targets. Loss is in nats "
           "per target. L uses lexical postings. S adds one semantic search. F adds a second "
           "search using the original address. R updates that address with feedback. "
           "The neural second query remains enabled in every arm.", "",
           "## Registered loss comparisons", "",
           "Positive differences favor the reader on the right. F − R is the primary comparison. "
           "R − contextual measures the loss gap to the full external reference.", ""]
    _table(out, ["Contrast", "Mean", "Bootstrap SD", "Pointwise 95%", "Joint 95%"],
           ([_contrast(e), _number(e["mean"]), _number(e["sd"]), _interval(e["pointwise"]),
             "Fixed, descriptive" if e["descriptive"] else _interval(e["simultaneous"])]
            for e in s["effects"]))
    _table(out, ["Contrast", *_DOMAINS],
           ([_contrast(e), *(_number(e["domains"][d]) for d in _DOMAINS)] for e in s["effects"]))
    out.extend([f'One family covers all seven contrasts. The {s["draws"]:,} paired bootstrap draws '
                f'use NumPy PCG64 seed {s["seed"]}, resampling 16 documents within each domain. '
                f'The joint critical value is {critical}. Fixed effects cannot pass directional '
                'checks. The checks use unrounded results.', ""])
    checks = (("feedback", "F − R", "Mean ≥ 0.002 and joint lower bound > 0"),
              ("calibrated", "calibrated − R", "Mean ≥ 0.01 and joint lower bound > 0"),
              ("retention", "R − contextual", "Joint upper bound < 0.05"))
    _table(out, ["Contrast", "Criterion", "Result"],
           ([contrast, criterion, "pass" if s["checks"][k] else "fail"]
            for k, contrast, criterion in checks))
    out.extend(["## Reader losses and greedy next-token results", "",
                "A win corrects a native miss. A regression loses a native hit. Both counts "
                "use the same targets as the reader in that row. Changes are percentage points "
                "relative to native. Subsets are descriptive and can overlap. Unsupported "
                "means the target received no listed correction, including reserved targets. "
                "An em dash marks an empty subset.", ""])
    _readers(out, s)
    for domain in _DOMAINS:
        out.extend(["<details>", f"<summary>{domain} results</summary>", ""])
        _readers(out, s, domain)
        out.extend(["</details>", ""])
    out.append("These results concern one training seed on familiar 16K development documents. "
               "Loss differences alone cannot establish serving cost, precise retrieval at "
               "distance, training gains or a benefit from changing the neural architecture.")
    return "\n".join(out) + "\n"
