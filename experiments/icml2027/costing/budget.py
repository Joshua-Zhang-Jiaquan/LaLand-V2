"""Arithmetic scenarios for the staged 10B plan. No scheduler or corpus access."""

import argparse
import json
import math


# Width, updates, global rows. The adjustment completes stage zero.
STAGES = (
    (16384, 8833, 32),
    (15936, 1, 16),
    (65536, 2048, 16),
    (131072, 512, 16),
    (262144, 256, 16),
    (524288, 128, 16),
)
CARDS = 8
# Phase allocation in H100-hours, number of independent runs, model width, depth.
TIERS = {"200m": (2400, 6, 640, 28), "1b": (1600, 2, 1536, 36)}
# Historical 200M throughput at 16K only. The second observation was streamed.
PACKED = 417530
STREAMED = 78270
# Estimated matrix-work ratio for the two H/L evidence + copy probes.
TRANSFER_WORK = 464.11 / 77.25


def dense_work(size="200m"):
    """Logical matrix products for all visible q/k and attention/value pairs."""
    _, _, d_model, layers = TIERS[size]
    result = []
    for n, steps, rows in STAGES[2:]:
        # n(n+1)/2 visible pairs per row. Each contributes two 2*d products.
        forward = 2 * d_model * layers * n * (n + 1) * steps * rows
        result.append(
            dict(
                width=n,
                forward=forward,
                fused_forward_backward=forward * 7 // 2,
                fused_with_three_extra_forwards=forward * 13 // 2,
                final_bf16_kv_gib=2 * 2 * (2 if size == "200m" else 4) * 64 * n * layers / 2**30,
            )
        )
    return result


def scenario(size="200m", packed=None, long_rates=None, overhead=0.20):
    """Rates are aggregate physical positions/s on one complete eight-card node."""
    allocation, runs, _, _ = TIERS[size]
    ratio = 1.0 if size == "200m" else TRANSFER_WORK
    default_packed = packed is None
    default_long = long_rates is None
    if default_packed:
        packed = PACKED / ratio
    if default_long:
        long_rates = [STREAMED / ratio] * 4
    if (
        len(long_rates) != 4
        or not 0 <= overhead < 1
        or any(not math.isfinite(v) or v <= 0 for v in (packed, *long_rates))
    ):
        raise ValueError("use four positive finite long rates and a reserve fraction in [0,1)")

    rows = []
    for (width, steps, batch), rate in zip(STAGES, (packed, packed, *long_rates), strict=True):
        positions = width * steps * batch
        rows.append(
            dict(
                width=width,
                steps=steps,
                global_rows=batch,
                positions=positions,
                positions_per_second=rate,
                wall_hours=positions / rate / 3600,
            )
        )
    total = sum(x["wall_hours"] for x in rows)
    short = sum(x["wall_hours"] for x in rows[:2])
    remaining = allocation * (1 - overhead) / (runs * CARDS) - short
    long_positions = sum(x["positions"] for x in rows[2:])
    needed = long_positions / (3600 * remaining) if remaining > 0 else None
    for stage in rows[2:]:
        stage["wall_hours_at_common_rate"] = (
            remaining * stage["positions"] / long_positions if needed is not None else None
        )
        stage["seconds_per_update_at_common_rate"] = (
            stage["width"] * stage["global_rows"] / needed if needed is not None else None
        )
    long_hours = sum(x["wall_hours"] for x in rows[2:])
    per_run = total * CARDS
    capacity = per_run * runs / (1 - overhead)
    name = "custom rates"
    if default_packed or default_long:
        name = "constant matrix rate extrapolation" if size == "1b" else "historical 16K rates"
    return dict(
        scenario=name,
        projected=True,
        size=size,
        cards_per_run=CARDS,
        phase_runs=runs,
        phase_budget_h100_hours=allocation,
        overhead_share=overhead,
        assumed_rate_sources=dict(
            packed="historical baseline scaled by work" if default_packed else "input",
            long="historical 16K stream scaled by work" if default_long else "input",
            work_ratio=ratio if default_packed or default_long else None,
        ),
        stage_rows=rows,
        training_positions=sum(x["positions"] for x in rows),
        first_512_training_h100_hours=512 * STAGES[0][0] * STAGES[0][2] / packed * CARDS / 3600,
        training_wall_hours=total,
        training_h100_hours_per_run=per_run,
        phase_h100_hours_including_overhead=capacity,
        within_phase_budget=capacity <= allocation
        or math.isclose(capacity, allocation, rel_tol=1e-12),
        long_wall_hours_available=remaining,
        minimum_long_positions_per_second=needed,
        assumed_effective_long_positions_per_second=long_positions / long_hours / 3600,
        dense_attention_matrix_flops=dense_work(size),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=tuple(TIERS), default="200m")
    p.add_argument("--packed", type=float, help="aggregate packed positions per second")
    p.add_argument("--long-rates", nargs=4, type=float, metavar=("K64", "K131", "K262", "K524"))
    p.add_argument(
        "--overhead", type=float, default=0.2, help="share of billed time outside training updates"
    )
    args = p.parse_args()
    print(json.dumps(scenario(**vars(args)), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
