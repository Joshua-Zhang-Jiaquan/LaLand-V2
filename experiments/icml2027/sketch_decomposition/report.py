"""Render only aggregate fields from the paired address analysis."""

from width_trial import _DOMAINS

_READERS = ("L", "S", "FF", "FR", "RF", "RR", "PF", "PR", "L4", "S4", "F4", "R4")
_LABELS = dict(all="All", early="Early only", recent="Recent", unseen="Unseen",
               changed="Changed keys", postings="Changed postings", f_only="F only",
               r_only="R only", found_f="Listed by F", found_r="Listed by R")


def _fmt(x, digits=6):
    return "—" if x is None else f"{x:.{digits}f}"


def _ci(x):
    return f"[{_fmt(x[0])}, {_fmt(x[1])}]"


def _table(out, header, rows):
    out.append("| " + " | ".join(header) + " |")
    out.append("| " + " | ".join(["---", *(["---:"] * (len(header) - 1))]) + " |")
    out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    out.append("")


def _diagnostics(out, summary, domain=None):
    rows = []
    for pair in summary["diagnostics"]:
        label = f"{pair['reader']} vs {pair['control']}"
        for name in ("all", "early", "recent", "unseen", "changed", "postings", "f_only", "r_only"):
            group = pair["groups"][name]
            x = group if domain is None else group["domains"][domain]
            rows.append((label, _LABELS[name], x["targets"], _fmt(x["gain"]),
                         x["hits"], x["control_hits"], _fmt(x["hit_change_pp"], 3),
                         x["wins"], x["regressions"]))
    _table(out, ("Reader vs control", "Subset", "Targets", "Gain", "Hits", "Control hits",
                 "Δ pp", "Wins", "Regressions"), rows)


def render(summary):
    """Render a Markdown report with pooled and domain-specific descriptive diagnostics."""
    s = summary
    out = [
        "# Address, coefficient and external lookup comparisons", "",
        f"Paired development panel of {s['documents']} histories and {s['targets']:,} targets. "
        "Losses are in nats per target. The first letter in a two-letter name selects the "
        "address (F original, R revised, P rotated-flip placebo). The second selects the "
        "fitted coefficients. A trailing 4 restricts only the external index to the final "
        "4K of 16K, holding the full neural states and each reader’s 16K head fixed.", "",
        "## Paired loss effects", "",
        f"All 13 contrasts share {s['draws']:,} domain-stratified whole-document bootstrap "
        f"draws (PCG64 seed {s['seed']}). The 95% intervals are pointwise percentiles and "
        "simultaneous standardized bands. A positive difference favors the subtracted "
        "reader. Effect 11 compares the lookup gains for R and F. Effects 12 and 13 "
        "use zero outside early-only targets and retain all 256 positions per history.", "",
    ]
    _table(out, ("Effect", "Mean", "Pointwise 95%", "Simultaneous 95%", *_DOMAINS),
           ((f"{x['number']}. {x['contrast']}" + (" †" if x["descriptive"] else ""),
             _fmt(x["mean"]), _ci(x["pointwise"]), _ci(x["simultaneous"]),
             *(_fmt(x["domains"][d]) for d in _DOMAINS)) for x in s["effects"]))
    out.extend(["† A fixed effect is descriptive and cannot satisfy either check. "
                "Checks require strictly positive simultaneous lower bounds before rounding.",
                ""])
    for key, label in (("address", "Isolated address check (1–4)"),
                       ("distant_lookup", "Distant lookup check for R (10 and 12)")):
        status = "met" if s["checks"][key] else "unmet"
        out.append(f"- {label} **{status}**")
    out.extend(["", "These development checks concern the supplied panel. They do not "
                "establish neural use of distant evidence or generalization.", "",
                "## Descriptive split of FF minus RR", "",
                "The address contribution averages effects 1 and 2. The coefficient "
                "contribution averages effects 5 and 6. Their sum is checked within "
                "each document.", ""])
    _table(out, ("Contribution", "Mean", *_DOMAINS),
           ((label, _fmt(s["shapley"][key]["mean"]),
             *(_fmt(s["shapley"][key]["domains"][d]) for d in _DOMAINS))
            for key, label in (("address", "Address"), ("weights", "Coefficients"),
                               ("total", "FF-RR"))))
    out.extend(["## Reader means", "", "Domain cells give loss and top-one accuracy.", ""])
    rows = []
    for name in _READERS:
        x = s["readers"][name]
        cells = [f"{g['nll']:.6f} / {100*g['hit_rate']:.2f}%"
                 for g in (x["domains"][d] for d in _DOMAINS)]
        rows.append((name, _fmt(x["nll"]), x["hits"], f"{100*x['hit_rate']:.2f}%", *cells))
    _table(out, ("Reader", "Loss", "Hits", "Top one", *_DOMAINS), rows)
    out.extend(["## Target coverage", "",
                "Early-only targets occur solely before the crop. Recent targets occur "
                "in the crop prefix, unseen targets in neither prefix. These three groups "
                "partition the panel. Other subsets can overlap. Lists include native "
                "top candidates, so listed targets need not have appeared earlier.", ""])
    _table(out, ("Subset", "Targets", *_DOMAINS),
           ((_LABELS[k], s["coverage"][k]["targets"],
             *(s["coverage"][k]["domains"][d]["targets"] for d in _DOMAINS))
            for k in _LABELS))
    out.extend(["## Conditional diagnostics", "",
                "Gain is mean control loss minus reader loss within the subset. Wins and "
                "regressions count changes in top-one correctness. Accuracy differences "
                "are in percentage points. An em dash marks an empty subset.", ""])
    _diagnostics(out, s)
    for domain in _DOMAINS:
        out.extend([f"<details><summary>{domain} diagnostics</summary>", ""])
        _diagnostics(out, s, domain)
        out.extend(["</details>", ""])
    return "\n".join(out)
