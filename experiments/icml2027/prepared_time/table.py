"""Read-only report of all requests, paired ratios and independent work counts."""

from argparse import ArgumentParser

from . import HERE, read, verify
from .stats import PARTS, PAIRS, ORDERS


def row(*values):
    return "| " + " | ".join(str(v) for v in values) + " |"


def tables(data):
    summary, layout = verify(data)
    yield "# Parameter reuse and incremental decoding at 131K"
    yield ""
    yield "A and B enable the native BF16 autocast cache. C and D build a new prepared replica. " \
          "A and C recompute the full block. B and D append one slot per decision."
    for key, label in (("cpu", "Process CPU time"), ("wall", "Elapsed time")):
        record = summary[key]
        yield ""
        yield "## " + label
        yield ""
        yield "Median seconds. Prefill includes setup. Total includes synchronous release."
        yield ""
        labels = ("Setup", "Prefill", "Through first", "64 decisions", "Release", "Total")
        yield row("Path", *labels)
        yield row("---", *(["---:"] * 6))
        for name in "ABCD":
            times = record["median_ns"][name]
            yield row(name, *(f"{times[p] / 1e9:.5f}" for p in PARTS))
        yield ""
        yield "Median of ratios within each order. Values above one favor the denominator."
        yield ""
        yield row("Ratio", *labels)
        yield row("---", *(["---:"] * 6))
        for pair in PAIRS:
            times = record["ratios"][pair]
            yield row(" / ".join(pair), *(f"{times[p]['median']:.4f}" for p in PARTS))
        yield ""
        yield row("Total ratio", *ORDERS, "Minimum", "Maximum")
        yield row("---", *(["---:"] * 6))
        for pair in PAIRS:
            v = record["ratios"][pair]["total"]
            yield row(" / ".join(pair), *(f"{x:.4f}" for x in v["values"] + [v["minimum"], v["maximum"]]))
    yield ""
    yield "## Separate checks of numerical agreement and work"
    yield ""
    yield row("Input", "Path", "Body slots per layer", "Parameter casts in setup (values)",
              "Parameter casts after setup (values)", "Tied table calls with casts after setup")
    yield row("---", "---", "---:", "---:", "---:", "---:")
    for label in ("repeat", "clean"):
        group = data["audit"][label]
        for k in "ABCD":
            r = group["AC" if k in "AC" else "BD"]["counts"][k]
            values = 0 if r["setup"] is None else r["setup"]["weight_cast_values"]
            yield row(label, k, r["body"], f"{values:,}",
                      f"{r['forward']['weight_cast_values']:,}", r["forward"]["table_casts"])
    yield ""
    yield (f"The source has {layout['source_storage_bytes']:,} bytes of tensor storage. "
           f"The prepared replica adds {layout['additional_storage_bytes']:,} bytes. "
           "These sizes exclude activations, allocator effects, request data and the built-in cache. "
           "The [archive](trained-11394.json) includes the trial order and all integer clock intervals.")
    yield ""
    yield "The full trace digests match across weight formats within each decoder on both inputs. " \
          "The two decoder shapes have [separate numerical differences](../incremental_time/README.md)."


if __name__ == "__main__":
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    print("\n".join(tables(read(HERE / "trained-11394.json", parser.parse_args().sha256))))
