"""Public Markdown tables for the matched development screen."""


def _table(out, headings, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"
    out.extend((line(headings), line(["---"] * len(headings))))
    out.extend(line(row) for row in rows)
    out.append("")


def _levels(row):
    return [*(f"{row[k]:.6f}" for k in ("native", "initial", "final")),
            *(f"{100*row[k]:.4f}" for k in
              ("native_top", "initial_top", "final_top", "assigned", "available"))]


def _interval(row, method):
    lo, hi = row[method]
    return f"[{lo:.6f}, {hi:.6f}]"


def _zero(row):
    def contains(key):
        return "yes" if row[key + "_includes_zero"] else "no"
    return contains("pointwise") + " / " + contains("simultaneous") + (" (fixed)" if row["descriptive"] else "")


def _effects(out, rows):
    names = {"initial_vs_final": "Initial to final", "native_vs_final": "Native to final",
             "native_since_start": "Native drift"}
    def values(r):
        left, right = ((r["arm"], names[r["contrast"]]) if "arm" in r else (r["left"], r["right"]))
        for k, title in (("loss", "NLL"), ("accuracy_pp", "Top one (pp)")):
            v = r[k]
            yield [left, right, title, f'{v["mean"]:.6f}', _interval(v, "pointwise"),
                   _interval(v, "simultaneous"), _zero(v)]
    labels = ["Arm", "Effect"] if "arm" in rows[0] else ["Left", "Right"]
    _table(out, [*labels, "Measure", "Mean", "Pointwise 95%", "Joint 95%", "Zero (point / joint)"],
           (v for row in rows for v in values(row)))


def render(summary):
    """Generate Markdown containing all arms, all domain means and all paired contrasts."""
    s = summary
    meta = s["inference"]
    out = ["# Relay9 matched development screen", "",
           f'Step **{s["step"]:,}** is the latest of {s["checkpoints"]} shared checkpoints. '
           'Each arm scores the same 64 documents with 256 targets each. Initial and final '
           'refer to one and two external reads. Native, initial and final columns give loss in '
           'nats per target and top-one accuracy in percent.', "",
           "**Exploratory only.** The four arms share one training seed. The documents have "
           "been reused and informed method selection. The intervals describe document "
           "variation at this step. They exclude training-seed uncertainty and make no "
           "adjustment for repeated looks across checkpoints.", "",
           "## Latest shared step", ""]
    fields = ["Arm", "Native", "Initial", "Final", "Native %", "Initial %", "Final %",
              "Assigned mass %", "Available %"]
    _table(out, fields, ([a, *_levels(row)] for a, row in s["arms"].items()))
    out.extend(["### Domain means", ""])
    _table(out, ["Domain", *fields],
           ([d, a, *_levels(row)] for d, panel in s["domains"].items() for a, row in panel.items()))
    out.extend(["## Within-arm changes", "",
                "Read effects use earlier minus final loss and final minus earlier accuracy "
                "in percentage points. Positive values favor the final read. Native drift "
                "uses current minus step zero for both metrics. A positive drift in loss "
                "means native prediction worsened.", ""])
    _effects(out, s["corrections"])
    out.extend(["## All final-reader pairs", "",
                "Loss uses left minus right. Accuracy uses right minus left in percentage "
                "points. Positive values favor the right arm.", ""])
    _effects(out, s["pairs"])
    out.extend(["## Uncertainty", "",
                f'{meta["draws"]:,} paired resamples use NumPy PCG64 seed {meta["seed"]}. '
                "Each draw samples 16 documents with replacement within each domain and "
                "reuses their indices throughout. Pointwise limits use linear percentiles. "
                "Joint limits use the 95th percentile of the maximum absolute centered "
                "effect divided by its bootstrap sample standard deviation within each family. "
                "Zero inclusion uses unrounded bounds. Fixed contrasts have no estimated "
                "resampling variation and remain descriptive. The aggregate summary also "
                "includes domain-specific pointwise intervals for every paired effect.", ""])
    _table(out, ["Family", "Contrasts", "Critical value"],
           ([name.replace("_", " "), str(info["size"]),
             "all fixed" if info["critical"] is None else f'{info["critical"]:.6f}']
            for name, info in meta["families"].items()))
    return "\n".join(out)
