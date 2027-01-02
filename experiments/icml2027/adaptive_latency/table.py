"""Validate an independent SHA-256 and rebuild the timing report."""
from argparse import ArgumentParser
from pathlib import Path

from restart_audit import read
from . import CLOCKS, COLS, PAIRS, PATHS, verify


def render(record):
    report = verify(record)["report"]
    focus = report["cpu"]["ratios"]["N16/A16"]["total"]
    low, high = focus["ci95"]
    verdict = "supports a CPU saving" if focus["met"] else "leaves a CPU saving unresolved"
    lines = [
        "# Cost of reading the prefix once and accepting eight tokens", "",
        "[Fixed design](DESIGN.md) · [Reproduction](README.md) · [Timing data](result.json)", "",
        f"The median paired N16/A16 CPU ratio is **{focus['median']:.3f}×** "
        f"(95% interval {low:.3f} to {high:.3f}). The prespecified test {verdict} "
        "on these generated requests. The comparison includes the trained pointer, "
        "native greedy choice, index construction on adaptive paths and all eight updates.", "",
        "N4 and N16 run the trained F2 directly on 3,840 and 16,128 prefix IDs. "
        "A4 and A16 use the 3,840-ID neural suffix with adaptive lookup over "
        "3,840 and 16,128 IDs respectively. All four sessions receive the same "
        "eight accepted IDs. The generated requests cover one full match, one "
        "short match and one miss on the initial long lookup.", "",
        "## Median time per request", "",
        "Milliseconds. First includes the greedy decision and acceptance after prefill. "
        "Later covers the next seven acceptances. Medians are computed separately.", "",
        "| Clock | Path | Prefill | First | Later | Through first | Through eight |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for clock in CLOCKS:
        for key in PATHS:
            times = report[clock]["timings"][key]
            lines.append(f"| {clock.upper()} | {key} | " +
                         " | ".join(f"{times[c]/1e6:.2f}" for c in COLS) + " |")
    lines += [
        "", "## Paired time ratios", "",
        "The denominator is faster above one. Each cell gives the median and range "
        "over 12 matched blocks. Counts give faster total times for the denominator.", "",
        "| Clock | Ratio | Prefill | Through first | Through eight | Faster |",
        "|---|---|---:|---:|---:|---:|",
    ]
    def ratio(item):
        return f"{item['median']:.3f} [{item['low']:.3f}, {item['high']:.3f}]"
    for clock in CLOCKS:
        for a,b in PAIRS:
            key = a+"/"+b
            row = report[clock]["ratios"][key]
            lines.append(f"| {clock.upper()} | {key} | " +
                         " | ".join(ratio(row[x]) for x in ("prefill","ttft","total")) +
                         f" | {row['total']['faster']}/12 |")
    lines += [
        "", "Both packed implementations agreed with the reference on every "
        "decision and accepted-token loss. Adaptive paths also reproduced N4 native outputs. "
        "All 48 measured requests reproduced their controls.", "",
        "The estimate resamples four matched repetitions within each of three generated "
        "conditions. It addresses timing variation on this CPU workload. Conditions share "
        "a suffix. Wall time includes contention. Neither longer generations nor batched "
        "H100 inference were measured here. Accuracy on actual text is evaluated "
        "[separately](../ordinary_backoff/TABLES.md).", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("result", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(render(read(args.result, args.sha256)), end="")
