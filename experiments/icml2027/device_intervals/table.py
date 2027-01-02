"""Recompute the per-device and update summaries on the public aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

from .measure import CUTS, SPAN, ARMS, require, iso


def render(windows):
    lines = ["# Per-device activity and gaps between updates", "",
             "[Interpretation](README.md) · [Aggregate](result.json)", "",
             "January 2, 2027 UTC. Each job has eight H100s. Busy and occupied are the "
             "lowest individual GPU means, computed separately. Allocated and reserved are "
             "mean GiB reported by rank zero. Rates count presentations per second. "
             "Between is elapsed seconds outside the update clocks. The last column "
             "lists ranks that did not exceed both 90% thresholds.", ""]
    for w, cut in zip(windows, CUTS, strict=True):
        require(w["start"] == iso(cut-SPAN) and w["end"] == iso(cut)
                and set(w["jobs"]) == set(ARMS), "incorrect interval")
        lines.extend([f'## {w["start"][11:16]} to {w["end"][11:16]}', "",
                      "| Job | Steps | Busy % | Occupied % | Allocated | Reserved | Peak board GiB | "
                      "Positions/s during updates | Elapsed positions/s | Between (s) | Missed 90% |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name, count in ARMS.items():
            c, g = w["jobs"][name]["clocks"], w["jobs"][name]["device"]
            require(g["complete"] and len(g["rows"]) == 8
                    and [r["rank"] for r in g["rows"]] == list(range(8))
                    and max(r["max_gap"] for r in g["rows"]) <= 10.
                    and min(r["busy"] for r in g["rows"]) == g["worst_busy"]
                    and min(r["occupied"] for r in g["rows"]) == g["worst_occupied"],
                    "missing or inconsistent GPU samples")
            for threshold in (80, 90):
                missing = [r["rank"] for r in g["rows"] if min(r["busy"], r["occupied"]) <= threshold]
                require(g[f"failed_{threshold}"] == missing and
                        g[f"meets_{threshold}"] == (not missing), "incorrect utilization threshold")
            require(c["last"]-c["first"]+1 == c["count"] and c["count"] * count == c["positions"]
                    and abs(c["positions"]/c["elapsed"] - c["elapsed_rate"]) < 1e-7
                    and abs(sum(x["seconds"] for x in c["intervals"].values()) -
                            c["seconds_between"]) < .001, "incorrect update rate")
            peak = max(x["peak_gib"] for x in g["rows"])
            failed = ", ".join(map(str, g["failed_90"])) or "None"
            lines.append(f'| {name} | {c["first"]:,}–{c["last"]:,} | {g["worst_busy"]:.3f} | '
                         f'{g["worst_occupied"]:.3f} | {c["allocated_gib"]:.2f} | '
                         f'{c["reserved_gib"]:.2f} | {peak:.2f} | {c["update_rate"]:,.0f} | '
                         f'{c["elapsed_rate"]:,.0f} | {c["seconds_between"]:.2f} | {failed} |')
        lines.append("")
    lines.extend(["## QR7 H2 by preceding step", "",
                  "Each gap starts after one complete update and ends before the next. "
                  "Decision includes multiples of 256. Print covers the remaining multiples "
                  "of 32 for QR7. Other includes the per-update metrics append, loop bookkeeping "
                  "and distributed stop checks. Its timing cannot distinguish these causes.", "",
                  "| Window start | Category | Gaps | Over 1 s | Total s | Median s | Longest s |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for w in windows:
        for k in ("decision", "print", "other"):
            v = w["jobs"]["qr7-h2"]["clocks"]["intervals"][k]
            a = "—" if not v["count"] else f'{v["median"]:.6f}'
            b = "—" if not v["count"] else f'{v["longest"]:.4f}'
            lines.append(f'| {w["start"][11:16]} | {k} | {v["count"]} | {v["above_one_second"]} | '
                         f'{v["seconds"]:.4f} | {a} | {b} |')
    return "\n".join((*lines, ""))


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("record", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    blob = a.record.read_bytes()
    require(sha256(blob).hexdigest() == a.pin, "wrong record")
    print(render(json.loads(blob)), end="")


if __name__ == "__main__":
    main()
