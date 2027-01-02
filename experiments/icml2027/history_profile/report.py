"""Public, aggregate-only replay and supplemental tables for the history comparison."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from width_trial import render as primary
from . import GROUPS, VIEWS, _DOMAINS, _check
from .verify import reconcile


HERE = Path(__file__).resolve().parent
NAMES = dict(native="Native", edit="Sparse edit", complete="Full lexical", shared="Shared gate",
             cache="Neural cache", context_alternative="Separate confidence",
             calibrated="Calibrated copy", contextual="Contextual", lookup4="Calibrated 4K lookup")
GROUP_NAMES = ("Inside crop", "Across boundary", "Beyond 4,096", "Unseen")


def get():
    main, extra = [json.loads((HERE / f"{p}.json").read_bytes()) for p in ("result", "profile")]
    for info in (main, extra):
        for name, digest in info["pins"].items():
            file = (HERE.parent / name).resolve()
            _check(file.is_relative_to(HERE.parent) and sha256(file.read_bytes()).hexdigest() == digest,
                   "source identity changed")
    reconcile(main, extra)
    return main, extra


def table(lines, labels, rows):
    def line(xs):
        cells = list(xs)
        _check(len(cells) == len(labels), "column count")
        return "| " + " | ".join(map(str, cells)) + " |"
    lines.extend([line(labels), line(["---"] + ["---:"] * (len(labels)-1))])
    lines.extend(line(row) for row in rows)
    lines.append("")


def fmt(x):
    return "—" if x is None else f"{x:+.6f}"


def turns(x):
    return "—" if x["better"] is None else f'{x["better"]:,} / {x["worse"]:,}'


def render(main, extra):
    counts = reconcile(main, extra)
    levels = extra["profile"]["levels"]
    effects = extra["profile"]["effects"]
    lines = ["# What the added history changes", "",
             "[Findings](README.md) · [Primary comparisons](TABLES.md) · [Group definitions](DESIGN.md)", "",
             "Both flat checkpoints score the same last 256 tokens in 64 reused development texts. "
             "F1 learned with one query and F2 with two. Each table reports nats per target. "
             "In the first table lower loss is better. Subsequent gain tables subtract the 16K loss "
             "from the 4K loss for whichever input changes. The model and lookup start each view "
             "with a fresh state. Both see the accepted prefix, including earlier suffix tokens.", "",
             "## Readers and controls", "",
             "The width gives the neural input including the suffix. The lookup uses the same width "
             "except where marked. Each domain has 4,096 scored targets. The 4K model with a 16K "
             "calibrated lookup supplies likelihood alone, so its results appear only in the "
             "primary table and gain breakdowns.", ""]
    table(lines, ["Model and reader", "Loss", "Correct", "Top one", *_DOMAINS],
          ([f'{r["model"]} {r["width"]}K · {NAMES[r["reader"]]}', f'{r["mean"]:.6f}',
            f'{r["correct"]:,}', f'{r["correct"]/16384:.3%}',
            *(f'{r["domains"][d]:.6f}' for d in _DOMAINS)] for r in levels))
    lines.extend(["## How far back did the target appear?", "",
                  "Only the last earlier occurrence of the target ID counts. The first prediction "
                  "has 3,840 visible positions in the 4K crop. This makes a boundary group possible. "
                  "Group assignment uses the next label after scoring. It has no effect on predictions.", ""])
    table(lines, ["Last occurrence", "Targets", "Share", *_DOMAINS],
          ([label, f"{counts[k]:,}", f"{counts[k]/16384:.3%}",
            *(f'{effects[0]["domains"][d]["groups"][k]["targets"]:,}' for d in _DOMAINS)]
           for k, label in zip(GROUPS, GROUP_NAMES, strict=True)))
    lines.extend(["## Contribution to the overall gain", "",
                  "Each group column divides the sum of differences for that group by 16,384. "
                  "The four columns add to the overall gain before rounding. The last column counts "
                  "greedy corrections and regressions in that order. A dash means unavailable. "
                  "Index rows vary only the calibrated lookup, model rows vary only the neural "
                  "input, and the two contextual rows vary both.", ""])
    table(lines, ["Model and change", "Overall", *GROUP_NAMES, "Fixed / broken"],
          ([f'{e["model"]} · {e["name"]}', fmt(e["gain"]),
            *(fmt(e["groups"][k]["contribution"]) for k in GROUPS), turns(e)] for e in effects))
    lines.extend(["## Mean gain within each group", "",
                  "Here each group uses its own denominator. A large mean on a small group can "
                  "have a modest impact on the overall mean. This split measures repeat distance. "
                  "It does not establish that retrieving a particular item was necessary.", ""])
    table(lines, ["Model and change", *GROUP_NAMES],
          ([f'{e["model"]} · {e["name"]}', *(fmt(e["groups"][k]["gain"]) for k in GROUPS)]
           for e in effects))
    lines.extend(["## Gain within each domain", ""])
    table(lines, ["Model and change", *_DOMAINS],
          ([f'{e["model"]} · {e["name"]}', *(fmt(e["domains"][d]["gain"]) for d in _DOMAINS)]
           for e in effects))
    lines.extend(["## Work and storage per history", "",
                  "The state arrays have 640 features per position. The dense address matrix "
                  "uses 256 plus two rows, stored as FP32. Visible positions sum the prefix "
                  "lengths over all 256 predictions. These are separate materialized arrays "
                  "and dimensions of the offline reference. Neither their sum nor a single "
                  "one measures peak memory or the size of an optimized serving index.", ""])
    table(lines, ["Width", "Visible positions", "BF16 states, MiB", "FP32 states, MiB",
                  "FP32 addresses, MiB", "Query cells"],
          ([f'{r["width"]}K', f'{q["prefix_positions"]:,}',
            *(f'{q[k]/(1 << 20):.5f}' for k in ("bf16_bytes", "fp32_bytes", "address_matrix_bytes")),
            f'{q["query_cells"]:,}'] for r in extra["offline"][:2] for q in [r["arrays"]]))
    lines.extend(["## Offline medians in seconds per text", "",
                  "The shared CPU ran other work during these measurements. Wall time includes "
                  "scheduling delays. Captures include native scoring and feature collection. "
                  "The archived F2 16K capture has a rounded wall clock and no CPU clock. "
                  "The 25 external variants ran together from each stored prefix. Their joint time "
                  "cannot be divided by 25 to estimate a single request. Calibrated lookup clocks "
                  "start with the native trace already available. See the [serial CPU requests]"
                  "(../calibrated_latency/TABLES.md) for a separate workload.", ""])
    fields = ("native_with_features_wall", "native_with_features_cpu", "external_all_25_wall",
              "external_all_25_cpu", "calibrated_cpu", "lookup4_cpu")
    table(lines, ["View", "Capture wall", "Capture CPU", "All 25 wall", "All 25 CPU",
                  "Calibrated CPU", "4K crop CPU"],
          ([f"{m} {w}K", *(f'{row["clocks"][f]["median_seconds"]:.4f}' if f in row["clocks"]
                            else "—" for f in fields)]
           for (m, w), row in zip(VIEWS, extra["offline"], strict=True)))
    comp = extra["independent"]
    lines.extend(["## Independent replay", "",
                  f'The full-prefix [reference](../history_reference/README.md) recomputed '
                  f'{comp["targets"]:,} calibrated losses across the two models and four width '
                  f'combinations. The largest absolute discrepancy was {comp["maximum"]:.3g} nats. '
                  "These are repeated calculations on the same 16,384 labels. The paired "
                  "uncertainty in [the primary tables](TABLES.md) resamples whole documents "
                  "within each domain. All subgroup findings here are descriptive."])
    return "\n".join(lines) + "\n"


def check():
    main, extra = get()
    for name, body in (("TABLES.md", primary(main["histories"], main["offers"])),
                       ("SUPPLEMENT.md", render(main, extra))):
        _check((HERE / name).read_bytes() == (body.rstrip()+"\n").encode(), "table changed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif not sys.argv[1:]:
        sys.stdout.write(render(*get()))
    else:
        raise SystemExit("usage: python -m history_profile.report [--check]")
