"""Render the decoder audit using a pinned record and independent clock reconstruction."""

from argparse import ArgumentParser
from statistics import median

from . import HERE, ORDERS, RATIOS, check, read, verify


def row(*values):
    return "| " + " | ".join(str(v) for v in values) + " |"


def render(record):
    summary = verify(record)
    yield "# Generated 131K request with two completed blocks"
    yield ""
    yield "These CPU timings include prefill and all 64 forced predictions. " \
          "The lexical index always sees 130,816 positions. Times are in seconds."
    yield ""
    yield row("Path", "Neural prompt", "Queries", "Body positions per layer",
              "Pointer rows", "Vocabulary rows", "Peak scratch bytes")
    yield row("---", "---:", "---:", "---:", "---:", "---:", "---:")
    for k, value in sorted(record["observed"].items()):
        counts = value["work"]
        yield row(k, *(f"{counts[name]:,}" for name in (
            "neural_prefix", "queries_per_block", "body_positions_per_layer",
            "pointer_positions", "vocab_positions", "block_kv_peak_bytes"
        )))
    yield ""
    yield "A and C recompute all 32 positions per decision. B and D append one position. " \
          "Scratch counts only the per-layer copies of history and decoded keys and values."
    yield ""
    yield "## Timing"
    yield ""
    yield "Median seconds across four repetitions. A larger original / incremental ratio favors incremental decoding."
    for clock, label in (("cpu", "Process CPU"), ("wall", "Elapsed")):
        yield ""
        yield "### " + label
        yield ""
        yield row("Path", "Prefill", "Through first prediction", "64 decisions after prefill", "Total")
        yield row("---", "---:", "---:", "---:", "---:")
        phases = ("prefill", "through_first", "decode", "total")
        totals = []
        for trial in record["events"]:
            totals.append({e["path"]: sum(e[clock]) for e in trial})
        for k, row_values in sorted(summary[clock]["median_ns"].items()):
            check(row_values["total"] == median(v[k] for v in totals), "wrong total")
            yield row(k, *(f"{row_values[t] / 1e9:.4f}" for t in phases))
        yield ""
        yield row("Ratio", "Prefill", "Through first prediction", "64 decisions after prefill", "Total")
        yield row("---", "---:", "---:", "---:", "---:")
        for pair in RATIOS:
            v = summary[clock]["ratios"][pair]
            yield row(" / ".join(pair), *(f"{v[t]['median']:.4f}" for t in phases))
        yield ""
        yield row("Total ratio", *ORDERS, "Range")
        yield row("---", "---:", "---:", "---:", "---:", "---:")
        for pair in RATIOS:
            ratios = [v[pair[0]] / v[pair[1]] for v in totals]
            check(ratios == summary[clock]["ratios"][pair]["total"]["values"], "wrong order")
            yield row(" / ".join(pair), *(f"{x:.4f}" for x in ratios),
                      f"{min(ratios):.4f}–{max(ratios):.4f}")
    yield ""
    yield "## Numerical comparisons on fresh requests"
    yield ""
    yield "Each comparison covers 64 positions. The second input has no exact lexical hits. " \
          "The record count includes any changed stored field, including a loss or prior weight."
    yield ""
    yield row("Input", "Paths", "Logit vectors changed", "Pointer supports changed",
              "Base choices changed", "Final choices changed", "Records changed")
    yield row("---", "---", "---:", "---:", "---:", "---:", "---:")
    cases = [(name, " / ".join(k), record["numerics"][name][k])
             for name in ("repeat", "clean") for k in RATIOS]
    for name, pair, v in cases:
        yield row(name, pair, *(v[t] for t in (
            "different_logits", "pointer_support_changes", "base_changes",
            "greedy_changes", "changed_decisions"
        )))
    yield ""
    yield row("Input", "Paths", "Max logit change", "Max base TV", "Max final TV",
              "Max final NLL change", "Original mean NLL", "Incremental mean NLL")
    yield row("---", "---", "---:", "---:", "---:", "---:", "---:", "---:")
    for name, pair, v in cases:
        yield row(name, pair, *(f"{v[t]:.7g}" for t in (
            "max_logit", "max_base_tv", "max_posterior_tv", "max_forced_posterior_delta"
        )), *(f"{v['means'][path]['posterior']:.8f}" for path in ("native", "incremental")))
    yield ""
    yield "TV denotes total variation distance between the full distributions. " \
          "NLL uses natural logarithms. The [record](trained-11394.json) includes both loss " \
          "definitions and pointer statistics. See the [study design](DESIGN.md)."


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    print("\n".join(render(read(HERE / "trained-11394.json", parser.parse_args().sha256))))
