"""Offline report from the public generated D2 arithmetic and rate envelopes."""

from argparse import ArgumentParser
from fractions import Fraction as F
from math import isfinite
from pathlib import Path

from diagnostic_summary import load, require, validate_arithmetic, validate_timing
from . import BUDGET, EXAMPLE, N, SECONDS, WORK, ZERO, limits, uniform

ARITHMETIC = "0cc1b6f9628fb6c5c940a4cab0e9d68b28b1155e3df9112ef08f1d5331e8f668"
TIMING = "dd54fa977dadf42b482b023229ac7e6f7b38266b54a1e79a32b147ec64de4bf0"
CASES = (("Ideal", ZERO), ("Illustrative", EXAMPLE))


def backward(warmup):
    """Upper bound when every backward duration vanishes and all else is fixed."""
    times = warmup["sensitivity"]
    phase = times["scenarios"]["backward"]
    share = warmup["slowest"]["phases"]["backward"]["rank_share"]
    zero, half = (phase[k]["saved_fraction"] for k in ("zero", "half"))
    # Even shifting the identity of the slowest rank cannot save more than the
    # original slowest rank's own backward time. Savings are concave in the cut.
    require(all(type(x) in (int, float) and isfinite(x) for x in (share, zero, half)))
    require(0 <= half <= zero < 1 and zero <= min(share, 2 * half) + 1e-10)
    return zero


def value(x):
    return f"{x:,}" if x is not None else "No fit"


def report(arithmetic, timing):
    validate_arithmetic(arithmetic)
    require(arithmetic["passed"] is True)
    validate_timing(timing)
    require(timing["usable_for_feasibility"] is True)
    y = timing["rates"]["synchronized"]
    d2 = F(100 * WORK) / F(y["seconds"])
    rate = float(d2)
    ideal, sample = uniform()
    saved = backward(timing["warmup_sections"])
    lo, hi = y["ci95"]
    lines = [
        "# What if D2 retained its generated 131K rate?", "",
        f"D2 processed **{rate:,.1f} physical positions/s** on eight H100s "
        f"({y['seconds']/100:.3f} s/update, synchronized updates 21–120). The reported "
        f"95% interval was [{lo:,.1f}, {hi:,.1f}] on one generated run including the teacher. "
        "This observation alone cannot settle feasibility for all four students.", "",
        f"Assume this rate persists for all 512 D2 updates at 131K. That would consume "
        f"{float(N / d2 / SECONDS):.3f} of {BUDGET / SECONDS:.4f} finalist H100-hours "
        "before overhead. The diagnostic earns zero training credit.", "",
        "## Remaining work", "",
        "The other students require three 131K stages. All four students require 262K. Each adds 1,073,741,824 positions. "
        "The first three limits are separate necessary rates. The last column gives the "
        "smallest common integer rate fitting uninterrupted bookings for all seven.", "",
        "| Overhead | Other three 131K | All four 262K alone | Seven by bill | Seven with holds |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, case in CASES:
        x = limits(case, d2)
        lines.append("| " + label + " | " +
                     " | ".join(value(x[k]) for k in ("first", "second", "bills", "booking")) + " |")
    lines += [
        "", "Ideal assumes zero overhead. The 131K bound retains the last 300-minute opening at 262K. The 262K-only "
        "bound lets the other three 131K rates approach infinity. Bills include all fixed "
        "costs of the indicated model. Rates are per eight-card worker, rounded up.", "",
        "## Minimum common 262K rate if the other three 131K rates are fixed", "",
        "| Other three 131K each | Ideal, bills only | Ideal with holds | Illustrative bills | "
        "Illustrative with holds |", "|---:|---:|---:|---:|---:|",
    ]
    for q in (200000, 250000, 300000, 400000, 500000):
        results = [limits(model, d2, q) for _, model in CASES]
        cells = [value(r[k]) for r in results for k in ("bills", "booking")]
        lines.append(f"| {q:,} | " + " | ".join(cells) + " |")
    lines += [
        "", "## If all four started at the observed D2 rate", "",
        "Here D2 can speed up too. The time column converts each rate to the equivalent "
        "131K update of 2,097,152 physical positions. At 262K the same rate allows twice "
        "as many seconds per update.", "",
        "| Target | Positions/s | s/update | Speed factor needed | Update time to remove |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, target in (
        ("131K, last opening only", ideal["first"]), ("Both widths, ideal bills only", ideal["bills"]),
        ("Both widths, ideal with holds", ideal["booking"]),
        ("Both widths, illustrative bills", sample["bills"]),
        ("Both widths, illustrative with holds", sample["booking"]),
    ):
        lines.append(f"| {label} | {target:,} | {WORK/target:.3f} | "
                     f"{max(1.,target/rate):.3f}× | {100*max(0.,1-rate/target):.2f}% |")
    lines += [
        "", "## Optimistic backward-only limit", "",
        f"Removing all backward time in warmup updates 9–16 would save at most "
        f"**{100*saved:.2f}%** of summed slowest-rank time with everything else fixed, "
        f"reselecting the slowest rank each update. If that fraction carried over, the "
        f"synchronized ceiling would be **{rate/(1-saved):,.1f} positions/s** "
        f"({1/(1-saved):.3f}×). Warmup and the measured window differ. This calculation "
        "cannot predict overlap or achieved acceleration.", "",
        "These are conditional middle-width calculations only. The other rates, actual "
        "bills, full curriculum, credit floor and admission remain unresolved. "
        "[Derivation and assumptions](README.md)",
    ]
    return "\n".join(lines)


def main():
    p = ArgumentParser(allow_abbrev=False)
    p.add_argument("--arithmetic", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--timing", type=Path, required=True)
    p.add_argument("--timing-sha256", required=True)
    args = p.parse_args()
    require(args.sha256 == ARITHMETIC and args.timing_sha256 == TIMING)
    print(report(load(args.arithmetic, args.sha256), load(args.timing, args.timing_sha256)))


if __name__ == "__main__":
    main()
