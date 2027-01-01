"""Reconstruct all ratios and differences from the paired nanosecond intervals."""
from argparse import ArgumentParser
from pathlib import Path

from restart_audit import read
from . import CLOCKS, CASES, PHASES, verify

LABELS = ("Prefill", "Block preparation", "First score and append", "Scores 2–8 and appends",
          "Through first, including prefill", "Through eight, including prefill")


def interval(cell, scale=1):
    return "{:.5f} [{:.5f}, {:.5f}]".format(
        *(cell[k] / scale for k in ("median", "minimum", "maximum")))


def render(data, pin):
    stats = verify(data)["summary"]
    runtime = data["runtime"]
    lines = ["# One or two reads at the final F2 weights", "",
             "[Design](DESIGN.md) · [Reproduction](README.md)", "",
             "The primary paired median live/single CPU ratio through eight predictions including "
             f"prefill was **{interval(stats['all']['cpu']['total']['ratio'])}**. "
             "Above one favors the single read. A positive live minus single difference also favors "
             "the single read.", "",
             "All 16 measured requests used a fresh 16,128-ID synthetic prefix, batch one, native "
             "pointer, BF16 autocast without the parameter cache and shared FP32 weights. Live "
             "issued two query projections and single issued one for the same block in the untimed "
             "checks. Each arm repeated its own output signature.", "",
             "| Clock | Phase | Live ms | Single ms | Paired ratio | Paired difference ms |",
             "|---|---|---:|---:|---:|---:|"]
    for clock in CLOCKS:
        for phase, label in zip(PHASES, LABELS, strict=True):
            cell = stats["all"][clock][phase]
            lines.append(f"| {clock} | {label} | {cell['live_ns']/1e6:.5f} | "
                         f"{cell['single_ns']/1e6:.5f} | {interval(cell['ratio'])} | "
                         f"{interval(cell['delta_ns'], 1e6)} |")
        for case in CASES:
            c = stats[case][clock]["total"]
            lines.append(f"| {clock} | Total, {case} | {c['live_ns']/1e6:.5f} | "
                         f"{c['single_ns']/1e6:.5f} | {interval(c['ratio'])} | "
                         f"{interval(c['delta_ns'], 1e6)} |")
    lines += ["", "Times are medians. Ratios and differences summarize paired measurements and "
              "show the minimum and maximum in brackets. Eight pairs cover two fixtures. Each "
              "prediction recomputes the decoder over its 32-slot block. Loading, view construction, "
              "external suffix overlays, block writeback and final release are excluded. The ranges "
              "describe this shared CPU run and cannot establish GPU speed, quality or scaling.",
              "", f"Python {runtime['python']}, Torch {runtime['torch']}, CPU capability "
              f"{runtime['cpu_capability']}.", "", f"Aggregate SHA-256 `{pin}`"]
    return "\n".join(lines)


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("path", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(render(read(args.path, args.sha256), args.sha256))
