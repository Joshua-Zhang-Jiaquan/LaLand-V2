"""Paired first-query intervention at the same F2 endpoint, inference only."""

import numpy as np

from width_trial import _check, _keys, _matrix, _means, _positive, _reduce

MODES = ("single", "intact")
WIDTHS = (4, 16)
READERS = ("native", "calibrated", "contextual", "context_alternative")
VIEWS = tuple((m, w) for w in WIDTHS for m in MODES)


def summarize(losses, hits):
    """Input arrays have 64 document rows and 256 ordered targets per row."""
    _keys(losses, VIEWS)
    _keys(hits, VIEWS)
    levels, effects = [], []
    for w in WIDTHS:
        names = READERS if w == 4 else (*READERS, "lookup4")
        for m in MODES:
            z = (m, w)
            _keys(losses[z], names)
            _keys(hits[z], names)
            for k in names:
                x = _matrix(losses[z][k])
                good = _matrix(hits[z][k], np.bool_)
                levels.append(dict(mode=m, width=w, reader=k, correct=int(good.sum()),
                                   **_means(x.mean(1))))
        delta = {}
        for k in READERS:
            delta[k] = (losses["single", w][k] - losses["intact", w][k]).mean(axis=1)
            effects.append((dict(width=w, contrast=k), delta[k]))
        for k in ("calibrated", "contextual"):
            effects.append((dict(width=w, contrast=k + "_interaction"),
                            delta[k] - delta["native"]))
    out = _reduce(levels, effects)
    main, interaction = out["effects"][8], out["effects"][11]
    _check((main["width"], main["contrast"]) == (16, "contextual") and
           (interaction["width"], interaction["contrast"]) == (16, "contextual_interaction"),
           "unexpected effect order")
    retained = _positive(main) and main["mean"] >= .01
    out["checks"] = dict(useful_second_query=retained, synergy=retained and _positive(interaction))
    return out


def render(summary):
    lines = ["# The second F2 query at fixed weights", "",
             "[Study design](DESIGN.md) · [Replay](README.md) · [Aggregate](result.json)", "",
             "One F2 at step 11,778, 64 reused development documents and 16,384 accepted "
             "targets per view. Both the stored history and the final suffix use the selected "
             "query count. The external reader stays fixed. Accuracy is greedy top one under "
             "the true prefix, and loss is in nats per target.", "",
             "| Neural width | Queries | Prediction | NLL | Top one | English | Chinese | Math | QA |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary["losses"]:
        queries = 1 if r["mode"] == "single" else 2
        lines.append(f'| {r["width"]}K | {queries} | {r["reader"]} | {r["mean"]:.7f} | '
                     f'{100*r["correct"]/summary["targets"]:.3f}% | '
                     + " | ".join(f"{v:.6f}" for v in r["domains"].values()) + " |")
    lines.extend(["", "The 4K lookup on 16K neural inputs changes only the copy index. "
                  "The separately fitted contextual alternative uses different address "
                  "features and capacity.", "",
                  "## Paired loss differences", "",
                  "Positive main effects favor the second F2 query. Positive interactions "
                  "mean the external reader improves more over native with two neural queries. "
                  "A single family covers all twelve contrasts.", "",
                  "| Neural width | Effect | Nats | Simultaneous 95% | Pointwise 95% |",
                  "|---:|---|---:|---:|---:|"])
    def interval(row, name):
        a, b = row[name]
        return f"[{a:+.7f}, {b:+.7f}]"
    for r in summary["effects"]:
        lines.append(f'| {r["width"]}K | {r["contrast"]} | {r["mean"]:+.7f} | '
                     f'{interval(r, "simultaneous")} | {interval(r, "pointwise")} |')
    a = "met" if summary["checks"]["useful_second_query"] else "missed"
    b = "met" if summary["checks"]["synergy"] else "missed"
    lines.extend(["", f"At 16K the contextual path {a} the registered threshold for an "
                  f"additional neural query and {b} the separate synergy criterion. "
                  "Both checks are conditional on this seed and sample. The loss and time "
                  "tradeoff for a newly trained single-query model remains open.", ""])
    return "\n".join(lines)
