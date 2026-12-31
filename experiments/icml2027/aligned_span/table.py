"""Replay a caller-pinned integer timing archive and render paired Markdown tables."""

from argparse import ArgumentParser
from pathlib import Path

from reader_cost import ORDERS
from . import CONFIG, HERE, verify, read
from .stats import PARTS, PAIRS


def row(*items):
    return "| " + " | ".join(map(str, items)) + " |"


def headings(*items):
    yield row(*items)
    yield row("---", *(["---:"] * (len(items) - 1)))


def tables(record):
    summary, layout = verify(record)
    primary = summary["cpu"]["ratios"]["DA"]["total"]
    yield "# Neural span and query count with matched attention"
    yield ""
    yield (
        f"Across four paired orders the median D/A total process CPU ratio was "
        f"**{primary['median']:.4f}** (range {primary['minimum']:.4f}–{primary['maximum']:.4f}). "
        "The ratio divides the time of the first path by that of the second. "
        "Above one means the first took longer."
    )
    yield ""
    yield (
        "All paths keep the same 130,816-ID lexical prefix, use a fresh prepared F2 and "
        "score the same 64 repeated successors. C/A and D/B vary neural span at one and "
        "two queries. D/C and B/A vary query count at full and shorter span. D/A changes both."
    )
    labels = (
        "Setup",
        "Prefix only",
        "To ready",
        "First only",
        "Through first",
        "Next 63",
        "Decode",
        "Release",
        "Total",
    )
    for clock, title in (("cpu", "Process CPU time"), ("wall", "Elapsed time")):
        yield ""
        yield "## " + title
        yield ""
        yield (
            "Medians in milliseconds. To ready includes setup and prefill, through first "
            "adds the first prediction, and decode covers all 64 decisions. "
            "Total includes synchronous release. Phase medians need not add to the total."
        )
        yield ""
        yield from headings("Path", *labels)
        for key in CONFIG:
            ns = summary[clock]["median_ns"][key]
            yield row(key, *(f"{ns[k]/1e6:.3f}" for k in PARTS))
        yield ""
        yield "Within-order ratios, shown as median [minimum, maximum]."
        yield ""
        yield from headings("Ratio", *labels)
        ratios = summary[clock]["ratios"]
        for pair in PAIRS:
            yield row(
                "/".join(pair),
                *(
                    f"{r['median']:.4f} [{r['minimum']:.4f}, {r['maximum']:.4f}]"
                    for r in (ratios[pair][k] for k in PARTS)
                ),
            )
        yield ""
        yield from headings("Total ratio", *ORDERS)
        for pair in PAIRS:
            yield row("/".join(pair), *(f"{v:.4f}" for v in ratios[pair]["total"]["values"]))
    yield ""
    yield "## Separate numerical and work checks"
    yield ""
    yield (
        "Every path matched its own historical decoder on both the repeated and no-hit "
        "fixtures, including full logits, pointer terms, postings, decision positions, "
        "losses and both committed states. Each path scored 64 decisions per fixture."
    )
    yield ""
    yield from headings(
        "Path",
        "Neural IDs",
        "Queries per block",
        "Body rows per projection per layer",
        "Native cast values",
        "Replica setup values",
        "Later weight cast values",
        "KV peak bytes",
    )
    for key, (width, n) in CONFIG.items():
        pair = record["audit"]["repeat"][key]
        candidate = pair["prepared"]
        yield row(
            key,
            f"{width:,}",
            n,
            candidate["projections"]["qkv"],
            f"{pair['native']['forward']['weight_cast_values']:,}",
            f"{candidate['setup']['weight_cast_values']:,}",
            candidate["forward"]["weight_cast_values"],
            f"{max(candidate['scratch']):,}",
        )
    yield ""
    yield (
        f"The source occupies {layout['source_storage_bytes']:,} bytes of tensor storage. "
        f"Each preparation adds {layout['additional_storage_bytes']:,} bytes. "
        "The KV column counts local scratch only. These counts exclude allocator overhead, "
        "archive and activation storage. All paths retain 32 attention rows and 80 columns."
    )
    yield ""
    yield (
        "The [archive](trained-11394.json) retains all timestamps and the excluded warmup. "
        "These generated CPU requests on one shared host do not measure language quality, "
        "GPU speed or statistical confidence. No timing selects a model or context policy."
    )


if __name__ == "__main__":
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--sha256", required=True)
    p.add_argument("--archive", type=Path, default=HERE / "trained-11394.json")
    args = p.parse_args()
    print("\n".join(tables(read(args.archive, args.sha256))))
