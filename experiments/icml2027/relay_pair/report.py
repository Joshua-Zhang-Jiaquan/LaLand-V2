"""Public Markdown from a single paired Relay9 summary."""

from width_trial import _DOMAINS


def _table(out, columns, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"
    out.extend([line(columns), line(["---"] * len(columns))])
    out.extend(line(row) for row in rows)
    out.append("")


def _value(x):
    return f"{x:.4g}" if 0 < abs(x) < 1e-6 else f"{x:.6f}"


def _interval(row, method):
    lo, hi = row[method]
    return f"[{_value(lo)}, {_value(hi)}]"


def _signs(counts):
    return f'{counts["positive"]}/{counts["zero"]}/{counts["negative"]}'


def _section(out, summary, key, title):
    family = summary["families"][key]
    q = family["critical"]
    critical = "undefined (all fixed)" if q is None else _value(q)
    out.extend([f"## {title}", "",
                f'The joint family covers {family["size"]} pairs. '
                f'The standardized critical value is {critical}.', ""])
    rows, domain_rows = [], []
    for pair in summary["pairs"]:
        label = [pair["arm"], pair["reference"]]
        row = pair[key]
        joint = "Fixed, descriptive" if row["descriptive"] else _interval(row, "simultaneous")
        rows.append([*label, _value(row["mean"]), _interval(row, "pointwise"), joint, _signs(row["signs"])])
        domains = [f'{_value(row["domains"][d])} ({_signs(row["domain_signs"][d])})' for d in _DOMAINS]
        domain_rows.append([*label, *domains])
    _table(out, ["Trained", "Reference", "Mean", "Pointwise 95%", "Joint 95%", "+/0/−"], rows)
    _table(out, ["Trained", "Reference", *_DOMAINS], domain_rows)


def render(summary):
    """Show all readers, contrasts, document signs and limits without assigning a winner."""
    s = summary
    step = s["step"]
    role = {2048: "early checkpoint", 25344: "endpoint"}.get(step, "fallback checkpoint")
    out = [f"# Relay9 final read versus frozen readers at step {step:,}", "",
           f"This {role} covers 64 familiar development documents with 256 targets each. "
           "Each trained arm uses its final read. Positive changes favor the trained arm. "
           "Counts in +/0/− order describe documents with positive, zero or negative "
           "differences. Each domain cell gives the mean and those counts for 16 documents.", "",
           "## Reader levels", ""]
    names = dict.fromkeys(p["arm"] for p in s["pairs"])
    names.update(dict.fromkeys(p["reference"] for p in s["pairs"]))
    levels = []
    for name in names:
        r = s["readers"][name]
        levels.append([name, _value(r["nll"]), r["hits"], f'{100 * r["hit_rate"]:.4f}'])
    _table(out, ["Reader", "NLL (nats/target)", "Hits", "Top one %"], levels)
    _section(out, s, "loss", "Loss reduction in nats per target, reference minus trained")
    _section(out, s, "accuracy_pp", "Accuracy change in percentage points, trained minus reference")
    out.extend(["## Interpretation", "",
                f'Both metrics use the same {s["draws"]:,} paired document resamples with '
                f'NumPy PCG64 seed {s["seed"]}, stratified by domain. Each metric has its own '
                "two-sided family at this step. The bands do not adjust for repeated checks "
                "across steps or selection on familiar data. Fixed differences remain descriptive.", "",
                "Equal hit totals can conceal different predictions. Document counts cannot recover "
                "token-level corrections, regressions or ties. Greedy scores inherit the source "
                "readers’ tie rules and numerical precision. Rounded candidate scores can "
                "change the ordering of near ties.", "",
                "These comparisons describe one training seed. Readers may have different search, "
                "storage and compute costs. Quality differences alone establish neither a serving "
                "speed advantage nor the contribution of an individual mechanism."])
    return "\n".join(out) + "\n"
