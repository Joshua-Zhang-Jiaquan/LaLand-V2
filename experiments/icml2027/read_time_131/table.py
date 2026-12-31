"""Rebuild the paired timing table from signed observations and integer clock readings."""

import argparse
from confirmation_training.binding import bind
from reader_cost.verify import render
from . import CONFIG, HERE, read, verify_record


def table(pin):
    record = read(HERE / "trained-11394.json", pin)
    stats = verify_record(record)
    bind(render, CONFIG=CONFIG)(stats)
    print("\n## Timings across four paired orders\n")
    print(
        "Each ratio divides the first named path by the second. Entries are median [minimum, maximum] of the four paired ratios. A value above one favors the denominator. Both paths index the same 130,816 prompt IDs. The range describes these requests on a shared CPU.\n"
    )
    for clock, label in (("cpu", "CPU time"), ("wall", "Elapsed time")):
        print(f"### {label}\n")
        print(
            "| Ratio | Prefill | Through first prediction | All 64 predictions including prefill |"
        )
        print("|---|---:|---:|---:|")
        for pair in ("D_over_A", "C_over_A", "D_over_B", "B_over_A", "D_over_C"):
            values = stats[clock]["pairs"][pair]
            out = []
            for kind in ("prefill", "first_including_prefill", "total"):
                v = values[kind]
                out.append(
                    f"{v['median']:.4f} [{v['minimum']:.4f}, {v['maximum']:.4f}]"
                )
            print("| " + " | ".join([pair.replace("_over_", " / "), *out]) + " |")
        if clock != "wall":
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sha256", required=True)
    table(parser.parse_args().sha256)
