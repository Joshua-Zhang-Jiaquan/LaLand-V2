"""Recompute the pilot audit from the published CSVs using only the standard library."""

import csv
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
GIB = 2**30
DOMAINS = ("english", "chinese", "math", "qa")


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def peak(rows, field):
    return max(float(r[field]) for r in rows) / GIB


def med(rows, field):
    return median(float(r[field]) for r in rows)


def speed(rows):
    return sum(int(r["positions"]) for r in rows) / sum(float(r["seconds"]) for r in rows)


def audit():
    logged = read("training")
    kept = sorted(
        (r for r in logged if r["path_status"] != "discarded"), key=lambda r: int(r["step"])
    )
    for i, row in enumerate(kept, 1):
        verify(
            int(row["step"]) == i
            and int(row["positions"]) == 524288
            and int(row["cumulative_positions"]) == i * 524288,
            f"Broken trajectory at {i}",
        )
    original = [r for r in logged if r["run"] == "a05-HL-K-train"]
    k = [r for r in kept if r["run"] == "a05-HL-K-train"]
    verify(len(k) == 296 and all(r["path_status"] == "committed" for r in k), "K range")
    irows = [r for r in kept if r["run"] == "a06-HL-I-train"]
    verify(irows[0]["restored"] == "1250" and irows[0]["step"] == "1251", "Restore point")
    boundary = irows[11]
    verify(boundary["step"] == "1262" and math.isfinite(float(boundary["ce"])), "OOM boundary")
    dropped = sorted(
        (r for r in logged if r["path_status"] == "discarded"), key=lambda r: int(r["step"])
    )
    fields = ["step", "positions", "active_targets", "lr_L", "lr_H"] + [
        s for s in boundary if s.startswith("positions_")
    ]
    verify(
        len(dropped) == 11
        and all(a[f] == b[f] for a, b in zip(dropped, irows[:11], strict=True) for f in fields),
        "Replay counters",
    )
    saved = max(int(r["step"]) for r in read("checkpoints"))
    verify(
        saved == max(int(r["step"]) for r in kept if r["path_status"] == "committed"), "Save point"
    )
    print(
        f"Latest step {len(kept):,} of 3,815 ({len(kept) / 3815:.2%}), {len(kept) * 524288:,} positions. Saved through {saved:,}."
    )
    print(
        f"At 1,262 training CE was {float(boundary['ce']):.5f} and estimated peak board usage was {peak([boundary], 'peak_board_estimate'):.3f} GiB."
    )
    dev = {int(r["step"]): r for r in read("validation") if r["run"].endswith("-train")}
    for r in dev.values():
        verify(
            math.isclose(mean(float(r[d]) for d in DOMAINS), float(r["macro_ce"]), abs_tol=1e-10),
            "Macro CE",
        )
    verify(all(float(dev[1250][d]) < float(dev[954][d]) for d in DOMAINS), "Domain check")
    before, after = (float(dev[s]["macro_ce"]) for s in (954, 1250))
    print(
        f"Dev CE {before:.6f} to {after:.6f}, down {1 - after / before:.2%} across {len(k) * 524288:,} more positions."
    )
    profile = [r for r in read("trials") if r["run"] == "a06-HL-I-profile"][20:]
    verify(len(profile) == 100, "Profile length")
    for label, rows in (
        ("K including replayed tail", original),
        ("I profile after warmup", profile),
        ("I continuation", irows),
    ):
        over = sum(float(r["peak_reserved"]) > 70 * GIB for r in rows)
        passed = sum(
            float(r["peak_reserved"]) <= float(r["peak_board_estimate"]) <= 73 * GIB for r in rows
        )
        print(
            f"{label} | {speed(rows):,.0f} positions/s | reserved >70 GiB in {over}/{len(rows)} | pilot rule met in {passed}/{len(rows)} | peak reserved {peak(rows, 'peak_reserved'):.3f} GiB | peak board estimate {peak(rows, 'peak_board_estimate'):.3f} GiB"
        )
    top = max(k, key=lambda r: float(r["gate"]))
    for r in (k[0], top, k[-1], irows[-1]):
        print(f"Gate at {int(r['step']):,} = {float(r['gate']):.8f}")
    print("Steps | Median gate | Median H gradient | Median L gradient | Median interface gradient")
    for window in (k[:50], k[-50:], irows[:50], irows[-50:]):
        print(
            f"{int(window[0]['step']):,}–{int(window[-1]['step']):,} | "
            + " | ".join(
                f"{med(window, f):.8f}" for f in ("gate", "grad_H", "grad_L", "grad_interface")
            )
        )
    print(
        f"H gradient median decrease within K = {1 - med(k[-50:], 'grad_H') / med(k[:50], 'grad_H'):.2%}"
    )


if __name__ == "__main__":
    audit()
