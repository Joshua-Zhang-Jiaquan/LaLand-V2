"""Prospective trainer-clock sensitivity to development latency on eight ranks."""

from hashlib import sha256
from itertools import product
import json
import math

import finalist_budget as budget
from finalist_budget.sources import HERE, LOOP, SINGLE, require

# The upstream verifier pins the two readers, stage schedule, roster and clock rules.
EXTRA = (
    "finalist_budget/__init__.py",
    "finalist_budget/sources.py",
    "training/train.py",
    "evaluation/linked.py",
    "../hl-block200/evaluate.py",
    "nomination/clock.py",
)
PIN = "661bcd36e746f7a0c2e0762b5e96e968a41650d21ad0e93b72661173beab990e"
WIDTHS = tuple(w for w, _, _ in budget.STAGES)
ARMS = LOOP + SINGLE
PAIRS = tuple(product(LOOP, SINGLE))


def counts(width):
    """Per rank counts at a full check, in the original sharding order."""
    require(type(width) is int and width in WIDTHS)
    rows = []
    for rank in range(8):
        natural = 4 * 2 * len(range(rank * 2, 64, 16))
        linked = len(range(rank, 2 * 16, 8))
        bindings = 2 * len(range(rank, 20, 8))
        rows.append(
            dict(
                natural=natural,
                linked=linked,
                questions=16 * linked,
                prompts=4 * bindings,
                constructed=bindings if width > 16384 else 0,
            )
        )
    return rows


def number(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def elapsed(width, ranks, *, tail_seconds):
    """Map prospective measurements to a single full-check price in trainer H100-hours.

    Each rank supplies elapsed seconds for ordinary text, linked, binding prompts and
    constructed text, including local setup and entry skew once. Only the shared tail
    after the last rank finishes is added to the longest rank-local path.
    """
    require(number(tail_seconds) and tail_seconds >= 0)
    require(type(ranks) is dict and set(ranks) == set(range(8)))
    require(all(type(rank) is int for rank in ranks))
    seconds = []
    for rank, work in enumerate(counts(width)):
        row = ranks[rank]
        require(type(row) in (list, tuple) and len(row) == 4)
        require(all(number(v) and v > 0 for v in row[:3]))
        require(number(row[3]) and (row[3] > 0 if work["constructed"] else row[3] == 0))
        seconds.append(sum(row, 0.0))
    price = (max(seconds) + tail_seconds) / 450
    require(math.isfinite(price) and price > 0)
    return price


def sensitivity(rates, prompt, suffix, single=1):
    """Full-check prices by width under explicitly assumed cost splits."""
    require(all(number(x) and 0 <= x <= 1 for x in (prompt, suffix)))
    require(number(single) and single > 0)
    base, final = rates["evaluation"], rates["final"]
    require(number(base) and number(final) and 0 < base <= final)
    heavy = max(r["prompts"] for r in counts(16384))
    # The measured 16K residual already includes the busiest rank's six probes.
    per_prompt = prompt * (final - base) / heavy
    fixed = final - heavy * per_prompt
    costs = [final]
    for width in WIDTHS[1:]:
        prompt_cost = per_prompt * (width - 32) / (16384 - 32)
        # Both scored suffixes have 256 labels. Only their committed prefixes grow.
        scale = (width + 4096 - 2 * 256) / (16384 + 4096 - 2 * 256)
        prices = []
        for rank in counts(width):
            row_cost = single * base / rank["natural"] * (1 + suffix * (scale - 1))
            prices.append(rank["prompts"] * prompt_cost + rank["constructed"] * row_cost)
        costs.append(fixed + max(prices))
    require(all(number(x) and x >= base for x in costs))
    return costs


def path(rates, slowdown, full):
    """Reprice the existing flat-check cadence with five full-check estimates."""
    require(len(full) == 5 and full[0] == rates["final"])
    require(all(number(v) and v >= rates["evaluation"] for v in full))
    flat = budget.cadence(rates, slowdown, scale_retrieval=False)
    _, a, b, c, d = (v - full[0] for v in full)
    # Profile and last at each width. The 262K last step repeats 131K once.
    changes = (0, 2 * a, 2 * b, 2 * c + b, 2 * d)
    stages = [x + y for x, y in zip(flat.stage_hours, changes, strict=True)]
    # Step 11,650 follows the 262K profile and precedes both endpoint checks.
    # At 524K, update 120 precedes its own profile validation.
    first = 2 * (a + b) + c
    carry = first + c + b
    decisions = [flat.decisions[0] + first]
    decisions.extend(t + carry + (d if i > 120 else 0) for i, t in enumerate(flat.decisions[1:], 1))
    records = [t + full[-1] for t in decisions[1:]]
    return budget.PathCost(decisions, records, stages, full[-1] + rates["save"], flat.work)


def pair(left, right):
    """Summary only. The original projector tests all first crossings before rounding."""
    clocks = {
        seed: dict(
            candidate=dict(decisions=left.decisions, records=left.records),
            control=dict(decisions=right.decisions, records=right.records),
        )
        for seed in budget.window.SEEDS
    }
    r = budget.window.project(clocks, bands=budget.BANDS, tolerance=0.02)
    require(r["target"] is None and r["phase_limit"] == 2400)
    base = 3 * (left.base + right.base)
    high = base + 3 * (left.extra_pin + right.extra_pin)
    widest = max((end - start for start, end in r["necessary_windows"]), default=0)
    # Optimistically ignore update granularity. A negative margin rules out the
    # 2% condition even if both decision samples could hit the latest time exactly.
    last = min(r["final_stage_through"], r["target_ceiling"])
    margin = None
    if last > r["final_stage_after"]:
        minimum = max(
            min(t - d for t, d in zip(a.records, a.decisions[1:], strict=True))
            for a in (left, right)
        )
        margin = round(450 * (0.02 * last - minimum), 6)
    return [
        r["final_stage_after"] < r["final_stage_through"],
        len(r["timing_windows"]),
        len(r["necessary_windows"]),
        round(450 * widest, 6),
        margin,
        round(base, 6),
        round(high, 6),
        high <= r["phase_limit"],
    ]


def report():
    manifest = "".join(f"{sha256((HERE / p).read_bytes()).hexdigest()}  {p}\n" for p in EXTRA)
    require(sha256(manifest.encode()).hexdigest() == PIN)
    rates = {k: v["clock_estimates"] for k, v in budget.sources.load().items()}
    scenarios = list(product((0, 0.125, 0.25, 0.5, 1), (0, 0.5, 1), (1,)))
    scenarios.append((0.25, 0.5, 2))
    rows = []
    for p, b, k in scenarios:
        cost = {arm: sensitivity(rates[arm], p, b, k) for arm in ARMS}
        speeds = (1, 2, 4, 16) if (p, b, k) == (0.25, 0.5, 1) else (1, 2, 4)
        for slow in speeds:
            arms = {arm: path(rates[arm], slow, cost[arm]) for arm in ARMS}
            rows.append(
                [
                    p,
                    b,
                    k,
                    slow,
                    [round(cost[arm][-1], 6) for arm in ARMS],
                    [pair(arms[a], arms[z]) for a, z in PAIRS],
                ]
            )
    return dict(
        protocol="development-timing-v1",
        projection_only=True,
        target_selected=False,
        scheduler_authenticated=False,
        extra_sources_sha256=PIN,
        rules_sha256=budget.sources.MANIFEST,
        unit="trainer_h100_hours",
        arms=list(ARMS),
        pairs=[a + "-" + b for a, b in PAIRS],
        seeds=list(budget.window.SEEDS),
        identical_times_across_seeds=True,
        phase_limit=budget.window.LIMIT,
        bands=budget.BANDS,
        tolerance=0.02,
        rank_counts_16k=counts(16384),
        rank_counts_later=counts(524288),
        columns=[
            "prompt_share",
            "suffix_share",
            "single_multiplier",
            "later_cost",
            "full_524k",
            "pairs",
        ],
        pair_columns=[
            "stage_overlap",
            "timing_windows",
            "necessary_windows",
            "widest_necessary_seconds",
            "optimistic_margin_seconds",
            "completion_before_extra_pin",
            "completion_with_max_extra_pin",
            "completion_within_limit",
        ],
        rows=rows,
    )


def encode(data):
    # Keep each sensitivity row on one line for small, reviewable diffs.
    header = {k: v for k, v in data.items() if k != "rows"}
    lines = [json.dumps(row, allow_nan=False) for row in data["rows"]]
    prefix = json.dumps(header, sort_keys=True, allow_nan=False)[:-1]
    return prefix + ',\n"rows":[\n' + ",\n".join(lines) + "\n]}\n"
