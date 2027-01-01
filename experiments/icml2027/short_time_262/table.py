"""Render the verified 262K timing aggregate. Arguments mirror short_time_262.verify."""

from argparse import ArgumentParser
from decimal import Decimal
from pathlib import Path

from aligned_span.table import headings, row
from . import CONFIG, ORDERS, read
from .verify import CLOCKS, verify

PHASES = (
    ("setup", "Setup"), ("prefill_only", "Prefill only"), ("prefill", "Through prefill"),
    ("first", "First decision only"), ("through_first", "Through first decision"),
    ("next63", "Next 63 decisions"), ("decode", "All 64 decisions"),
    ("release", "Release"), ("total", "Total"),
)


def seconds(ns):
    # An even number of trials can give a half-nanosecond median.
    return format(Decimal(ns).scaleb(-9), "f")


def render(archive, sha256, checkpoint, boundary, chain):
    data = read(archive, sha256)
    report = verify(data, checkpoint, boundary, chain)
    saved = {c: report[c]["short_savings_pct"]["total"] for c in CLOCKS}
    lines = [
        "# F2 step 11,650 with a 262K continuation index", "",
        f"Median paired savings in total time were **{saved['cpu']['median']:+.2f}%** in process CPU time "
        f"and **{saved['wall']['median']:+.2f}%** in elapsed time.", "",
        "S used 3,840 neural prompt tokens and L used 261,888. Both indexed all 261,888 "
        "prompt tokens and made two evidence queries per block. Each timed request prepared "
        "a fresh BF16 replica on one CPU thread, scored 64 forced decisions and released it.", "",
        "## Total time by pair", "",
        "Times are in seconds. Savings are 100 × (1 − S/L) within each pair. "
        "Negative values mean S took longer. Both warmups are excluded.", "",
        *headings("Pair and order", "CPU S", "CPU L", "CPU savings", "Elapsed S", "Elapsed L", "Elapsed savings"),
    ]
    for i, pair in enumerate(data["trials"][1:]):
        paths = {entry["path"]: entry for entry in pair}
        cells = []
        for clock in CLOCKS:
            cells.extend(seconds(sum(paths[k][clock])) for k in ("S", "L"))
            cells.append(f"{saved[clock]['values'][i]:+.2f}%")
        lines.append(row(f"{i + 1} · {ORDERS[i + 1]}", *cells))

    lines.extend(["", "Phase medians are in seconds. Cumulative rows include setup. "
                  "Ratios and savings are medians across pairs. Brackets show the observed range."])
    for clock, title in (("cpu", "Process CPU time"), ("wall", "Elapsed time")):
        result = report[clock]
        lines.extend(["", "## " + title, "", *headings("Phase", "S", "L", "L/S", "Savings [min, max]")])
        for key, label in PHASES:
            times = [seconds(result["median_ns"][k][key]) for k in ("S", "L")]
            s = result["short_savings_pct"][key]
            lines.append(row(label, *times, f"{result['long_over_short'][key]['median']:.4f}",
                             f"{s['median']:+.2f}% [{s['minimum']:+.2f}%, {s['maximum']:+.2f}%]"))

    audit = data["audit"]["repeat"]
    layout = audit["S"]["prepared"]["result"]["layout"]
    lines.extend(["", "## Retained storage in bytes", "",
                  *headings("Path", "Neural state after prefill", "Neural state after 64", "Containers after prefill",
                            "Containers after 64", "Block KV scratch")])
    for key in CONFIG:
        prepared = audit[key]["prepared"]
        values = [prepared["storage"][i][field] for field in ("carry_storage_bytes", "container_bytes")
                  for i in (0, -1)]
        lines.append(row(key, *(f"{v:,}" for v in (*values, max(prepared["scratch"])))))
    lines.extend([
        "", f"Source tensors occupied {layout['source_storage_bytes']:,} bytes. Each replica added "
        f"{layout['additional_storage_bytes']:,} bytes. Neural state includes archived keys, values, "
        "IDs and the neural page index. The separate continuation containers exclude Python integers. "
        "Adding the snapshots would count retained state twice. They exclude temporary tensors and allocator overhead and cannot establish peak memory.", "",
        "Both prepared paths matched their own native decoder on repeated and no-hit inputs. "
        "Only one generated repeated case was timed. Four pairs on a shared CPU cannot establish "
        "statistical confidence, GPU speed or language quality during unforced generation. "
        "See the [timing design](DESIGN.md) and [separate likelihood study](../short_reader_262/DESIGN.md).",
        "", f"Verified aggregate SHA-256 `{sha256}`.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = ArgumentParser(allow_abbrev=False)
    cli.add_argument("archive", type=Path)
    for field in ("sha256", "checkpoint", "boundary", "chain"):
        cli.add_argument("--" + field, required=True)
    print(render(**vars(cli.parse_args())), end="")
