"""Reconcile the vocabulary counts and price the time needed to close the 65K gap."""

import hashlib
import json
import math
from pathlib import Path

from efficiency_v4.cost import CARDS, ROLES, check

# Pin the public aggregates. There is no training-root or checkpoint input.
PINS = {
    "stream_accounting/cycle-four.json": "88ccf20d8709cea1fec737a19dff2393d95da2b649cf3a1723bf8202e465f38c",
    "activity_phase/placement.json": "07a68fae414faf98051fdaac25865b111b7069b450023680d0bb9440f14917ba",
    "stream_c4/work.json": "aa1dafa4a8fb71cbd63661c21fccd7afc047eb58ad6196026a72b0514d52de49",
    "efficiency_v4/steady-7424.json": "1f9aa86f535ef52e0c48b6ba0c2504a5116f4c4d61f7e0cb73a36c1572b6ed53",
    "efficiency_v4/steady-9216.json": "953422cf70962560c307fb74d42c44ad0438f9d6a787f8a592401ed8dd55056c",
}
MATRIX, CALLS = "matrix_flops_per_position", "aten_calls_per_position"
REPLAY = "backward_grad_enabled"
WIDTH, BATCH = 65536, 16
PROJECTION_FLOPS = 2 * 256 * (640 + 248070)


def load(path):
    check(path in PINS, "unknown aggregate")
    raw = (Path(__file__).resolve().parents[1] / path).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PINS[path], "aggregate changed")
    return json.loads(raw)


def tiny_controls(study):
    """Check only the equivalent one-group topology. Never scale its tiny FLOPs to 65K."""
    check(study["length"] == 4 * study["segment"] and not any(study["nonidentical_updates"].values()),
          "changed CPU control")
    cases = [r for r in study["studies"] if r["group"] == 4]
    check(sorted(r["arm"] for r in cases) == sorted(ROLES), "incomplete CPU controls")
    for row in cases:
        modes = row["variants"]
        for mode in ("native", "cast", "retain", "both"):
            check(len(modes[mode]) == 2, "missing restart")
            for i, step in enumerate(modes[mode]):
                c = step["counts"]
                forward = c["forward"]["vocabulary_shape_mm"]
                backward = c["backward"]["vocabulary_shape_mm"]
                repeated = mode in ("native", "cast")
                ref = modes["native" if repeated else "retain"][i]["counts"]
                conversions = [1, 0] if mode in ("cast", "both") else [forward, backward]
                check(forward == 4 and backward == forward * (2 if repeated else 1)
                      and c["conversions"] == conversions
                      and all(c[k]["matrix"] == ref[k]["matrix"] for k in ("forward", "backward")),
                      "cast or retention control changed")


def head_replay(groups, total):
    """Pair identical worker shapes and isolate the target-dependent matrix term."""
    check({k: g["workers"] for k, g in groups.items()} == {"PP": 4, "LP": 2, "PL": 2},
          "wrong worker mix")
    measured, scored = 0, 0
    for key, group in groups.items():
        labels = group["answer_positions"]
        check(labels == ([0, 0] if key == "PP" else [64, 64]), "changed answer counts")
        flops, maximum = group["matrix_flops"]
        check(flops == maximum > 0, "within-group variation")
        n = key.count("P") * WIDTH + labels[0]
        # One forward, two matrix derivatives, segment replay and CE replay.
        check(groups["PP"]["matrix_flops"][0] - flops == (2 * WIDTH - n) * PROJECTION_FLOPS * 5,
              "unexpected per-target matrix difference")
        measured += group["workers"] * flops
        scored += group["workers"] * n
    check(measured == total, "different operator and placement totals")
    return scored, scored * PROJECTION_FLOPS / (WIDTH * BATCH)


def gap(time_ratio):
    check(math.isfinite(time_ratio) and time_ratio > 1, "expected slower long positions")
    return 1 - 1 / time_ratio


def premium(removed, target):
    """Required mean critical-path time per removed unit relative to each retained unit."""
    check(0 < removed < 1 and 0 < target < 1, "invalid share")
    return target * (1 - removed) / ((1 - target) * removed)


def budgets(removed, cost_gap):
    return dict(
        share_of_long_count=removed,
        gap_fraction_if_time_proportional=removed / cost_gap,
        relative_unit_cost_for_half_gap=premium(removed, cost_gap / 2),
        relative_unit_cost_for_full_gap=premium(removed, cost_gap),
    )


def steady(arm, record, stage):
    s = record["arms"][arm]
    positions = (16384 * 32, WIDTH * BATCH)[stage]
    check(s["stage"] == stage and s["updates"] == 128
          and s["positions"] == 128 * positions
          and math.isclose(s["positions_per_second"] * s["mean_seconds"] * 128, s["positions"]),
          "inconsistent sustained timing")
    return s


def counts(sample, metric):
    total = sample[metric]
    phases = sample["phases"]
    check(total == math.fsum(v[metric] for v in phases.values()), "phase sum mismatch")
    return total, phases[REPLAY][metric], phases["forward"][metric]


def analyze(samples, groups):
    a, b = samples["16384"], samples["65536"]
    for sample, step, size in ((a, 2, 32), (b, 8836, 16)):
        check((sample["step"], sample["global_batch"], sample["positions"])
              == (step, size, (16384 if step == 2 else WIDTH) * size), "different replay")
    m0, g0, _ = counts(a, MATRIX)
    m, g, f = counts(b, MATRIX)
    c0, _, _ = counts(a, CALLS)
    c, gc, _ = counts(b, CALLS)
    score_count, head = head_replay(groups, m * b["positions"])
    # Retention keeps a segment replay. Equal matrix work to one forward is a
    # scenario, since dispatch records grad mode rather than checkpoint identity.
    inner = g - f
    check(head < inner < g < m, "inconsistent scenario")
    ratio = b["replay_us_per_position"] / a["replay_us_per_position"]
    fraction = gap(ratio)
    check(c > c0, "no dispatch growth")
    increases = {phase: (values[CALLS] - a["phases"][phase][CALLS]) / (c - c0)
                 for phase, values in b["phases"].items()}
    return dict(
        clean_us_per_position_ratio=ratio,
        long_time_fraction_for_parity=fraction,
        scored_positions=score_count,
        matrix_per_position=dict(forward=f, grad_enabled_backward=g, head_once=head,
                                 inner_scenario=inner, inner_other_scenario=inner - head),
        extra_grad_matrix_at_packed_rate_gap_fraction=(g - g0) / (m0 * (ratio - 1)),
        one_head_replay=budgets(head / m, fraction),
        inner_matrix_scenario=budgets(inner / m, fraction),
        all_grad_enabled_matrix=budgets(g / m, fraction),
        all_grad_enabled_calls=budgets(gc / c, fraction),
        share_of_extra_calls=increases,
        residual_calls_over_packed=(c - gc) / c0,
        max_gap_fraction_flat_prices=max(g / m, gc / c) / fraction,
    )


def report():
    trace = load("stream_accounting/cycle-four.json")
    placement = load("activity_phase/placement.json")
    tiny_controls(load("stream_c4/work.json"))
    early = load("efficiency_v4/steady-7424.json")
    late = load("efficiency_v4/steady-9216.json")
    check(trace["seed"] == 42 and trace["world"] == CARDS, "wrong profile")
    arms = {}
    for role in ROLES:
        p = placement["arms"][role]["trace"]
        arm = analyze(trace["arms"][role]["samples"], p["groups"])
        a, b = steady(role, early, 0), steady(role, late, 1)
        check(a["source"] == b["source"] == trace["source"]
              and a["release"] == b["release"] == trace["release_sha256"], "different release")
        ratio = a["positions_per_second"] / b["positions_per_second"]
        arm["steady"] = dict(time_per_position_ratio=ratio, long_time_fraction_for_parity=gap(ratio),
                             seconds_per_long_update=b["mean_seconds"],
                             seconds_to_remove_for_parity=b["mean_seconds"] - 2 * a["mean_seconds"])
        arms[role] = arm
    return dict(scope="count sensitivities only",
                matrix_per_scored_target_per_head=PROJECTION_FLOPS, arms=arms)


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
