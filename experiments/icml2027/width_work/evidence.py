"""Validate independently against pinned, public case-free measurements."""

import hashlib
import json
from pathlib import Path

from stream_limits import audit

from . import ROLES, calls, check, diagnose, phases, rates, trace

PINS = {
    "width_checks/profile-8954.json": "22b99f5ac46d72fb6fcb709fda56c47292c663e2a465e7fc64c3da5a88fdd2d2",
    "continuity/exposure.json": "d46d3f2c6c3ad75951a41ec10cef2678f91aafd468f7980e505bf4479e936f59",
    "stream_joint/calls.json": "0d873135ea668914d4d2e2910157ea5a737a6de8ff87e29906f317c1d7494ea0",
    "stream_outer/work.json": "b7e5e255f6c0a0ebd20a3e437aeaf2aea0392dc792d4fb754e5fffbe68008ad2",
    "activity_phase/summary.json": "1de115c4b9fef62a31708d7be3dbcb6fce54ef499513bbed763a4de3e445bfed",
}


def load(name):
    expected = PINS[name]
    raw = (Path(__file__).resolve().parents[1] / name).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, "public input changed")
    return json.loads(raw)


def tiny_joint(report):
    # stream_joint.audit.generated. Second update has three segments, the
    # first the only one revisited by its two outer groups (2 then 1).
    rows = [[64]] * 3 + [[11]] + [[64, 64, 32]] * 3 + [[0, 8, 3]]
    cuts = [n for row in rows for n in row]
    extra = [row[0] for row in rows if len(row) > 2]

    def tiles(active):
        return sum(max(1, (n + 12) // 13) for n in active)

    for arm in ROLES:
        for mode in ("native", "both"):
            for case in ("reference", "joint"):
                expected = calls(
                    rates(arm, cpu=True).causal_layers,
                    len(cuts),
                    len(extra),
                    tiles(cuts),
                    tiles(extra),
                    joint=case == "joint",
                    retain=mode == "both",
                )
                check(report["results"][arm][mode][case] == expected, "joint dispatch mismatch")


def tiny_outer(study):
    controls = direct = 0
    for run in study["runs"]:
        r = rates(run["arm"], cpu=True)
        for row in run["steps"]:
            grouped = row["group"] == 2
            labels = row["targets"]
            counts = phases(
                r, 256, sum(labels), 128 if grouped else 0, sum(labels[::2]) if grouped else 0
            )
            backward = counts["backward"] + counts["segment"]
            if run["mode"] == "cast":
                backward += counts["inner"]
            for name in ("control", "bypass") if grouped else ("control",):
                expected = backward + (counts["outer"] if name == "control" else 0)
                check(
                    row[name]["forward"]["matrix"] == counts["forward"]
                    and row[name]["backward"]["matrix"] == expected,
                    "tiny matrix mismatch",
                )
                controls += name == "control"
                direct += name == "bypass"
            if grouped:
                check(
                    row["matrix_saved"] == counts["outer"]
                    and row["nested_entries"]["nested"] == 2
                    and row["bypass_entries"]["nested"] == 0,
                    "outer replay mismatch",
                )
    check((controls, direct) == (32, 24), "incomplete CPU comparison")
    return dict(control=controls, bypass=direct)


def calibrated(arm, samples):
    """No fitted coefficients. Infer packed targets and retained equivalents only."""
    field = audit.MATRIX
    long = samples["65536"]
    expected = trace(arm, 65536, 256)
    for phase, count in (
        ("forward", expected["forward"]),
        ("backward", expected["backward"]),
        (audit.REPLAY, expected["segment"] + expected["inner"]),
    ):
        check(long["phases"][phase][field] * long["positions"] == count, "65K phase mismatch")
    check(long[field] * long["positions"] == sum(expected.values()), "65K total mismatch")
    short = samples["16384"]
    r = rates(arm)
    n = short["positions"]

    def inferred_targets(phase, base):
        residual = short["phases"][phase][field] * n - base * n
        check(residual >= 0 and residual % r.head == 0, "packed residual off grid")
        return int(residual // r.head)

    scored = inferred_targets("forward", r.body)
    replay = inferred_targets(audit.REPLAY, r.packed_inner)
    kept = scored - replay
    check(
        24 * 16384 < scored <= 24 * 16384 + 8 * 16 * 22
        and inferred_targets("backward", r.derivative) == 2 * scored
        and kept >= 0
        and kept % 1024 == 0,
        "packed decomposition inconsistent",
    )
    return dict(
        packed_implied_targets=scored,
        packed_implied_kept_1024_target_tiles=kept // 1024,
        warmup_matrix_per_position_ratio=long[field] / short[field],
        warmup_aten_per_position_ratio=long[audit.CALLS] / short[audit.CALLS],
        warmup_clean_time_per_position_ratio=long["replay_us_per_position"]
        / short["replay_us_per_position"],
    )


def evidence():
    # The existing audit verifies rank composition, trace sums, timing
    # denominators, control identities and matching release digests.
    checked = audit.report()
    samples = audit.load("stream_accounting/cycle-four.json")["arms"]
    timing = [audit.load(f"efficiency_v4/steady-{i}.json")["arms"] for i in (7424, 9216)]
    sensors = load("activity_phase/summary.json")["stages"]
    tiny_joint(load("stream_joint/calls.json"))
    cpu = tiny_outer(load("stream_outer/work.json"))
    profiles = load("width_checks/profile-8954.json")["readers"]
    arms = {}
    for arm in ROLES:
        record = samples[arm]["samples"]
        result = calibrated(arm, record)
        sample = profiles[arm]["trace"]
        check(
            sample["execution_sha256"] == record["65536"]["execution_sha256"]
            and diagnose(arm, 65536, sample["matrix_flops"])
            == dict(scenario="one_group", step=sample["sample_step"], implied_answers=256),
            "profile total or identity mismatch",
        )
        check(checked["arms"][arm]["scored_positions"] == 12 * 65536 + 256, "wrong labels")
        result["sustained_positions_per_second"] = [
            row[arm]["positions_per_second"] for row in timing
        ]
        result["sustained_mean_busy_pct"] = [
            row[arm]["observations"]["mean_busy"] * 100 for row in timing
        ]
        result["sustained_mean_gib"] = [row[arm]["observations"]["mean_used_gib"] for row in timing]
        result["profile_endpoint_minus_periodic_pp_65k"] = sensors["65536"]["arms"][arm][
            "endpoint_minus_periodic_pp"
        ]["mean"]
        arms[arm] = result
    check(
        len({v["packed_implied_targets"] for v in arms.values()}) == 1, "different packed batches"
    )
    return dict(tiny_matrix_checks=cpu, tiny_joint_counter_checks=16, measured=arms)
