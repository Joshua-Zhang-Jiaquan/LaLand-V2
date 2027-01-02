"""Markdown report of the batch-one CPU request screen."""

from .stats import CLOCKS, FOCUS, PAIRS, PATHS, PHASES, PRIMARY, validate


def _table(lines, headers, rows):
    lines.extend(["| " + " | ".join(headers) + " |", "|---|" + "---:|" * (len(headers) - 1)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    lines.append("")


def _time(row, stat):
    lo, hi = row[stat + "_ci95"]
    return f"{row[stat] / 1e6:.3f} [{lo / 1e6:.3f}, {hi / 1e6:.3f}]"


def _ratio(pair, cut, row):
    lo, hi = row["ci9875" if "ci9875" in row else "ci95"]
    return [pair, cut, f"{row['median']:.6f}", f"[{lo:.6f}, {hi:.6f}]",
            f"{row['faster']}/16", f"{row['within']}/16"]


def _quality(cell, scale=1):
    a, b = cell["ci95"]
    return f"{cell['mean'] * scale:+.6f} [{a * scale:+.6f}, {b * scale:+.6f}]"


def render(summary):
    d = validate(summary)
    decision = d["decision"]
    lines = [
        "# CPU cost of bounded lexical and semantic retrieval", "",
        "Each of 16 familiar development documents supplies four batch-one requests "
        "on one CPU thread. All paths start with a clean 3,840-token neural prompt "
        "and use the same 33 supplied tokens. N4 is native, C16 uses calibrated copy, "
        "GL uses the longer lexical index and GR adds local semantic feedback.",
        "",
        "## Process CPU budget", "",
        "Each time ratio divides the later path's time by the earlier path's time "
        "on the same document. A value below one favors the numerator. The budget "
        "requires a two-sided 98.75% interval with upper bound at most 1.30 and "
        "at least 12 of 16 ratios at most 1.30. All four unrounded checks must pass.",
        "",
    ]
    headings = ("Pair", "Cut", "Median", "98.75% interval", "Faster", "≤ 1.30", "Met")
    _table(lines, headings,
           ((*_ratio(p, k, d["ratios"]["cpu"][p][k]), "Yes" if decision[p][k] else "No")
            for p in FOCUS for k in PRIMARY))
    status = "passed" if decision["all"] else "did not pass"
    lines.extend([
        f"GR **{status}** this CPU development budget screen. "
        "The measurements cannot establish GPU serving performance.",
        "",
        "All intervals use the same 10,000 paired bootstrap draws, seed 42, "
        "resampling four documents within each domain. Descriptive intervals below "
        "are two-sided pointwise 95% percentile limits. These limits capture "
        "variation across the sampled documents only.",
        "",
        "## Serial quality and index size", "",
        "Index bytes cover only the index allocated by each path. They exclude "
        "the model, activations and other request memory. Accuracy uses greedy "
        "next-token predictions under the supplied prefix.", "",
    ])
    _table(lines, ("Path", "Index bytes", "Nats per token", "Correct", "Accuracy"),
           ((p, f"{x['index_bytes']:,}", f"{x['mean_nll']:.6f}", f"{x['hits']}/528",
             f"{x['accuracy']:.3%}") for p in PATHS for x in [d["paths"][p]]))
    lines.extend([
        "Both differences subtract GR from the control. Positive loss differences "
        "and negative accuracy differences favor GR. Accuracy differences use "
        "percentage points.", "",
    ])
    _table(lines, ("Control − GR", "Loss [95%]", "Accuracy in points [95%]"),
           ((p, _quality(d["quality"][p]["nll"]), _quality(d["quality"][p]["accuracy"], 100))
            for p in PATHS[:-1]))
    lines.extend([
        "## Cumulative request time", "",
        "Times are milliseconds since request start. First, eight, 32 and 33 "
        "count supplied tokens. Closed includes release. The median and p95 are "
        "quantiles over the 16 requests per path, with paired bootstrap limits "
        "in brackets. Wall time includes contention.", "",
    ])
    for clock in CLOCKS:
        name = "Process CPU" if clock == "cpu" else "Wall"
        lines.extend(["### " + name, ""])
        _table(lines, ("Path", "Cut", "Median ms [95%]", "p95 ms [95%]"),
               ((p, k, _time(x, "median"), _time(x, "p95"))
                for p in PATHS for k in PHASES for x in [d["paths"][p][clock][k]]))
        lines.extend([
            "Descriptive paired ratios. Faster counts strict time reductions. "
            "The primary process CPU ratios appear in the budget table.", "",
        ])
        _table(lines, ("Pair", "Cut", "Median", "95% interval", "Faster", "≤ 1.30"),
               (_ratio(p, k, d["ratios"][clock][p][k]) for p in PAIRS for k in PHASES
                if "ci95" in d["ratios"][clock][p][k]))
    return "\n".join(lines)
