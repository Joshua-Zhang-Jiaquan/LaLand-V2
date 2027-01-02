"""Regenerate the follow-up tables from verified aggregate data."""

from . import ARM, CHOSEN, audit, combined, fixed, records, validate


def _table(lines, names, rows):
    def line(cols):
        return "| " + " | ".join(map(str, cols)) + " |"
    lines.extend([line(names), line(["---"] + ["---:"] * (len(names)-1))])
    lines.extend(line(values) for values in rows)
    lines.append("")


def _pair(name, info):
    a, b = info["ci95"]
    n = " / ".join(str(info[k]) for k in ("wins", "ties", "losses"))
    return (name, f"{info['mean']:.6f}", f"[{a:.6f}, {b:.6f}]", f"{info['adjusted']:.6f}",
            n, f"{info['without_best']:.6f}", "Yes" if info["meets"] else "No")


def render():
    rest, follow, reference = records()
    a, b = validate(rest, follow, reference)
    overall = combined(a, b)
    out = ["# Two development groups on the same frozen F2", "",
           "[Interpretation and limits](README.md) · [First group](../mixture_transfer/README.md)", "",
           "The chosen probability mixture uses 75% contextual and 25% Credit final. "
           "All blended alternatives below use 25% of the indicated head unless a different "
           "weight is explicit. Each document contributes 256 accepted next-token targets.", "",
           "## Descriptive loss in nats per target", ""]
    _table(out, ["Reader", "First 64", "Remaining 172", "All 236"],
           ([k] + [f"{t['means'][k]:.6f}" for t in (a, b, overall)] for k in fixed.FORECASTS))
    out += ["The final column is weighted by 64 and 172. Its denominators are 60,416 targets, "
            "236 documents and 59 documents in each of four domains. The final column carries "
            "no pooled confidence interval or significance test.", "",
            "## How much of the improvement remains with a simpler head?", "",
            "Gain is contextual loss minus Credit final loss. Plain share is the fraction of "
            "that gain retained by substituting Plain final. The two increments use different "
            "comparators and must not be added.", ""]
    table = []
    for row in (a, b, overall):
        v = row["means"]
        delta = v["contextual"] - v[ARM]
        pp = fixed.decompose(v)
        table.append([row["n"], f"{delta:.6f}", f"{delta/v['contextual']:.3%}",
                      f"{pp['plain.final'][2]:.2%}", f"{pp['plain.final'][1]:.6f}",
                      f"{pp['credit.initial'][1]:.6f}"])
    _table(out, ["Documents", "Gain", "Relative NLL gain", "Plain share", "Over Plain final",
                 "Over Credit initial"], table)
    out += ["## Paired gains across all 236 histories", "",
            "Positive loss differences favor the first reader. Each domain mean weights "
            "the two groups by 16 and 43. Counts refer to whole documents.", ""]
    _table(out, ["Comparison", "Mean", *audit.DOMAINS, "Wins", "Ties", "Losses"],
           ([name, f"{r['mean']:.6f}"] + [f"{r['domains'][k]:.6f}" for k in "0123"] +
            [r["wins"], r["ties"], r["losses"]] for name, r in overall["effects"].items()))
    out += ["## Mixture weight sensitivity", "",
            "The training-validation choice stays at 25%. This table reports development "
            "outcomes without selecting another weight.", ""]
    curve = [audit.convex(x["means"], ARM) for x in (audit.records()[1], rest)]
    _table(out, ["Credit final fraction", "First 64", "Remaining 172"],
           ([f"{i/8:g}", f"{x:.6f}", f"{y:.6f}"] for i, (x, y) in enumerate(zip(*curve, strict=True))))
    out += ["## Remaining 172 by domain", "",
            "Credit final at 25% compared with each control at the same mixture weight where applicable. "
            "Each domain contributes 43 documents.", ""]
    _table(out, ["Control", *audit.DOMAINS],
           ([name.split(" vs ")[1]] + [f"{r['domains'][k]:.6f}" for k in "0123"]
            for name, r in b["loss"].items() if name.startswith(ARM+" vs ")))
    for family, tests in (("39 selection comparisons", rest["comparisons"]),
                          ("18 common-weight comparisons", b["loss"])):
        out += ["## Remaining 172 · " + family, "",
                "Positive gain favors the first forecast. Intervals are pointwise. Each family "
                "uses Holm adjustment with a factor of two for the two groups. Passing requires "
                "a gain of at least 0.01, a positive lower bound and adjusted p below 0.05. "
                "Omit best excludes the single most favorable history.", ""]
        _table(out, ["Comparison", "Gain", "95% interval", "Adjusted p", "Wins / ties / losses",
                     "Omit best", "Pass"], (_pair(k, x) for k, x in tests.items()))
    out += ["The [selection](../mixture_transfer/mix-choice.json) uses the policy name "
            f"`{CHOSEN}`. In the first family, `.sparse` denotes a stand-alone head. In the "
            "second, an unsuffixed head name denotes its contribution to a fixed 25% mixture. "
            "Intervals, raw probabilities and document counts are supplied aggregate statistics.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    print(render(), end="")
