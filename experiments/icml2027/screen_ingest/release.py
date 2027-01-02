"""Write measured aggregates to a fresh private directory for review."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from matched_screen import render, summarize, trajectory_csv
from . import load


def resources(work):
    blocks = ["## Positions and device samples", "",
              f'Each arm saw {work["positions_per_reader"]:,} added positions through this cut. '
              'The stream repeats training packets. The count includes all presentations. '
              'Rates cover the last 128 updates per arm, from the first update start through '
              'the last update end. The update column divides positions by summed update times. '
              'The elapsed column includes gaps inside the window. Neither includes the '
              'development check immediately after the cut.', "",
              "| Arm | Positions/s, updates | Positions/s, elapsed | GPU busy | Lowest GPU | "
              "Occupied GiB | Occupied % | Lowest % | Samples | Largest gap (s) | Coverage |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name, row in work["costs"].items():
        t = row["telemetry"]
        cols = [name, f'{row["positions_per_second"]:,.0f}', f'{row["elapsed_positions_per_second"]:,.0f}']
        if t["ranks"] != 8:
            cols += ["—"] * 7 + ["Missing devices"]
        else:
            cols += [f'{t["busy_percent"]:.2f}%', f'{t["min_busy_percent"]:.2f}%',
                     f'{t["used_gib"]:.2f}', f'{t["occupancy_percent"]:.2f}%',
                     f'{t["min_occupancy_percent"]:.2f}%', str(t["samples"]),
                     f'{t["max_gap_seconds"]:.2f}', "Complete" if t["complete"] else "Gap over 10s"]
        blocks.append("| " + " | ".join(cols) + " |")
    blocks.extend(["", "Device means weight the eight H100s equally. Lowest gives the smallest "
                   "per-device mean. The memory figures include allocator reservations. "
                   "GPU busy time reflects active kernels, which can also include communication. "
                   "Coverage requires each GPU and no interval above ten seconds, including "
                   "at the endpoints.", ""])
    return "\n".join(blocks)


def release(source, step):
    panels, work = load(source, step)
    summary = summarize(panels)
    record = dict(screen=summary, work=work)
    report = render(summary).rstrip() + "\n\n" + resources(work)
    return {"summary.json": json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n",
            "TABLES.md": report, "trajectory.csv": trajectory_csv(panels)}


def main():
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("source", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    files = release(args.source, args.step)
    args.out.mkdir(mode=0o700, exist_ok=False)
    for name, value in files.items():
        raw = value.encode("utf-8")
        with (args.out / name).open("xb") as handle:
            handle.write(raw)
        print(sha256(raw).hexdigest(), name)


if __name__ == "__main__":
    main()
