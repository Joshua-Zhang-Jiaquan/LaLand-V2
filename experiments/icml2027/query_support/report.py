"""Render aggregate retrieval support without any positions or words."""


def _percent(value):
    return "—" if value is None else f"{value:.3%}"


def render(summary):
    g = summary["gold"]
    lines = [
        "# Relay9 retrieval support under one query and the intact reader", "",
        f"Both paths score the same last 256 predictions on each of {summary['documents']} "
        f"16K histories ({summary['targets']:,} targets). Each prediction contributes a set "
        "of valid positions and a set of distinct retrieved word IDs. Reordering leaves "
        "a set unchanged. Distant positions are strictly more than 4,096 tokens back.", "",
        "## Set overlap", "",
        "Sizes are means per prediction. Each fraction divides the pooled intersection "
        "count by the indicated pooled size. An em dash means the denominator is zero.", "",
        "| Set | Changed | Single | Intact | Common | Union | Retained from single | "
        "Common / intact | Common / union |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in (("positions", "Positions"), ("words", "Words"),
                      ("far_positions", "Distant positions"), ("far_words", "Distant words")):
        r = summary[key]
        cells = [name, f"{r['changed']:,} ({_percent(r['changed_fraction'])})"]
        cells += [f"{r['mean'][k]:.3f}" for k in ("single", "intact", "intersection", "union")]
        cells += [_percent(r[k]) for k in ("retained", "of_intact", "iou")]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "", "## Observed next word in the retrieved set", "",
        "| Retrieved support | Single | Intact |", "|---|---:|---:|",
    ]
    for suffix, label in (("", "Any match"), ("_far", "Any distant match"),
                          ("_far_only", "Distant matches only")):
        cells = [label]
        for side in ("single", "intact"):
            k = side + suffix
            cells.append(f"{g[k]:,} ({_percent(g['rates'][k])})")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "", f"Both paths covered the target on {g['both']:,} predictions. Neither covered "
        f"it on {g['neither']:,}. Moving from single to intact gained {g['gained']:,} and "
        f"lost {g['lost']:,}, a net change of {g['net']:+,} covered predictions "
        f"({g['change_pp']['net']:+.4f} percentage points).", "",
        f"Only distant matches supported {g['gained_far_only']:,} gains and "
        f"{g['lost_far_only']:,} losses. Those switches contributed "
        f"{g['change_pp']['far_only_net']:+.4f} points. Switches with a match within "
        f"4,096 positions contributed {g['change_pp']['near_net']:+.4f} points. "
        "Both use the full target count. A change of distance with coverage on both "
        "sides contributes zero.", "",
        "These descriptive counts use the observed word after retrieval. Presence in a "
        "retrieved set cannot establish that the model used the match or predicted the word.",
        "",
    ]
    return "\n".join(lines)
