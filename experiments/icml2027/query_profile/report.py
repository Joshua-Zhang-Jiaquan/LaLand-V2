"""Render the two prespecified families separately, with secondary hit accounting."""
import argparse
import sys

from . import ARMS, HERE, LABELS, N, READERS, WIDTHS, names
from .audit import GROUPS, PRIMARY, _DOMAINS, entries, reconcile, standard_table


def _cols(*parts):
    return "| " + " | ".join(map(str, parts)) + " |"


def _domains(row):
    return [f'{row["domains"][d]:+.7f}' for d in _DOMAINS]


def _interval(row, name):
    a, b = row[name]
    return f"[{a:+.7f}, {b:+.7f}]"


def render(main, extra):
    levels, detail = reconcile(main, extra)
    trial, supplement = main["intervention"], extra["comparison"]
    lines = [
        "# Same texts, different neural read counts", "",
        "[Findings](README.md) · [Fixed-weight study](../refinement_trial/TABLES.md) · "
        "[Supplement design](DESIGN.md) · [Supplement data](result.json)", "",
        "Both checkpoints were trained to 10B positions. The single-query F2 column uses "
        "the weights from the two-query run. NLL is in nats per accepted token. Each cell "
        "contains 16,384 predictions from 64 reused documents. The rightmost differences "
        "are loss reductions, so their sum gives the full F1 to F2 change.", "",
        _cols("Width", "Reader", "F1", "Single F2", "Intact F2", "F1 − single", "Single − intact",
              "F1 − intact"),
        _cols("---:", "---", *(["---:"]*6)),
    ]
    for (w, k), d in detail.items():
        losses = [f'{levels[a, w, k]["mean"]:.7f}' for a in ARMS]
        effects = [f'{d[p]["mean"]:+.7f}' for p in ("equal", "query", "total")]
        lines.append(_cols(f"{w}K", LABELS[k], *losses, *effects))
    lines.extend([
        "", "## Effect of adding the second neural query", "",
        "This is the [original family of twelve](../refinement_trial/DESIGN.md). A positive "
        "interaction means the second query helps more with that reader than it does with "
        "native prediction. The four domain means are descriptive.", "",
        _cols("Width", "Effect", "Mean", "Simultaneous 95%", *_DOMAINS),
        _cols("---:", "---", *(["---:"]*6)),
    ])
    for row in trial["effects"]:
        k = row["contrast"].removesuffix("_interaction")
        label = LABELS[k] + (" − native" if k != row["contrast"] else "")
        lines.append(_cols(f'{row["width"]}K', label, f'{row["mean"]:+.7f}',
                           _interval(row, "simultaneous"), *_domains(row)))
    lines.extend([
        "", "## Which trained checkpoint at one query?", "",
        "This exploratory family of twelve keeps its own simultaneous intervals. The first "
        "eight rows use F1 minus single F2. The last four use the gain of a second query at "
        "16K minus that gain at 4K. No pooling of the two families or independent replication "
        "is implied.", "",
        _cols("Comparison", "Reader", "Mean", "Simultaneous 95%", "Pointwise 95%", *_DOMAINS),
        _cols("---", "---", *(["---:"]*7)),
    ])
    for row in supplement["effects"]:
        label = f'{row["width"]}K, one query' if row["kind"] == "equal" else "Change in gain"
        lines.append(_cols(label, LABELS[row["reader"]], f'{row["mean"]:+.7f}',
                           _interval(row, "simultaneous"), _interval(row, "pointwise"),
                           *_domains(row)))
    lines.extend([
        "", "## Document loss and greedy accuracy", "",
        "Each group of three rows follows the same path through the checkpoints. A win means "
        "lower average loss for the document after the change. Fixed and lost refer to "
        "individual greedy predictions under the observed prefix. Counts of corrections can "
        "overlap across changes. Only their net differences add.", "",
        _cols("Width", "Reader", "Change", "Wins", "Ties", "Losses", "Fixed", "Lost", "Net",
              "Top one after"),
        _cols("---:", "---", "---", *(["---:"]*7)),
    ])
    for (w, k), d in detail.items():
        for p, label, arm in [("equal", "F1 to single", "single"), ("query", "Single to intact", "intact"),
                              ("total", "F1 to intact", "intact")]:
            t = d[p]
            lines.append(_cols(f"{w}K", LABELS[k], label, t["wins"], t["ties"], t["losses"],
                               t["fixed"], t["broken"], f'{t["fixed"]-t["broken"]:+d}',
                               f'{100*levels[arm, w, k]["correct"]/N:.3f}%'))
    lines.extend([
        "", "## Which targets move when the second query runs?", "",
        "Read the groups using the full 16K history at both widths. Inside means the most "
        "recent occurrence is in the last 4K crop. Boundary means outside that crop but "
        "at most 4,096 positions back. Far means more than 4,096 back. Unseen means no prior "
        "occurrence. These labels use the accepted token only after prediction. A contribution "
        "is the sum of loss reductions in that group divided by all 16,384 targets. The four "
        "contributions add to the fixed-weight effect.", "",
        _cols("Width", "Reader", "Group", "Targets", "Within group", "Contribution", "Fixed", "Lost"),
        _cols("---:", "---", "---", *(["---:"]*5)),
    ])
    for (w, k), d in detail.items():
        for g in GROUPS:
            r = d["groups"][g]
            mean = "—" if r["mean"] is None else f'{r["mean"]:+.7f}'
            lines.append(_cols(f"{w}K", LABELS[k], g, f'{r["targets"]:,}', mean,
                               f'{r["contribution"]:+.7f}', r["fixed"], r["broken"]))
    lines.extend([
        "", "The 4K calibrated index on a 16K neural prefix is descriptive throughout. "
        "It changes only the calibrated copy lookup. Neither a repeated token nor a "
        "large distance alone proves that a prediction used that occurrence.", "",
        f'The two 95% critical values are {trial["critical"]:.7f} and '
        f'{supplement["critical"]:.7f}. Each uses 20,000 paired resamples of documents, '
        "stratified equally over the four domains. The uncertainty is conditional on the "
        "two checkpoints, one seed and these development histories.", "",
    ])
    return "\n".join(lines)


def check():
    main, extra = entries()
    for file, text in [(PRIMARY / "TABLES.md", standard_table(main["intervention"])),
                       (HERE / "TABLES.md", render(main, extra))]:
        if file.read_bytes() != text.encode():
            raise ValueError(f"stale report in {file.parent.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify both reports without writing files")
    opt = parser.parse_args()
    if opt.check:
        check()
        return
    sys.stdout.write(render(*entries()))


if __name__ == "__main__":
    main()
