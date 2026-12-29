"""Estimate checkpoint payloads only. No dataset or filesystem inventory is read."""

import json
from itertools import product

import torch

from campaign import matrix
from confirmation import stages
from confirmation_training.gates import Stage
from data import check
from nomination import clock, monitor
from transfer_readiness import capacity

# Frozen milestone. Each of the six objective screens predates the 32-arm roster.
AFTER_21 = (7, 8, 9, 14, 17, *range(21, 30), 31)
ROSTER = frozenset(range(7, 39))


def catalog():
    grid = monitor.retention(None, [])
    check(grid[0] == clock.SCREEN and grid[-1] == clock.END, "incomplete finalist schedule")
    stage_pins = {s for width in stages.CAPS for s in Stage(width).pins}
    records = {}
    for name in matrix.catalog(capacity.ANCHOR):
        index = int(name[:2])
        small, large = capacity.recipes(name)
        check(index not in records and small.steps == large.steps, "duplicate or mismatched run")
        check(small.pin_steps == large.pin_steps == [128, 512], "changed screen or paired pins")
        with torch.device("meta"):
            model = small.build()
            check(all(p.is_meta for p in model.parameters()), "unexpected real allocation")
            size = capacity.accounting(model)["checkpoint_tensor_bytes"]
        transfer = capacity.arm(name)
        row = transfer["memory"]
        keep = set(small.pin_steps) | stage_pins
        writes = keep | set(range(128, small.steps + 1, 128))
        check(
            len(keep) == row["fixed_pins"] and len(writes) == row["minimum_writes"],
            "divergent storage contracts",
        )
        records[index] = dict(
            label=name,
            loop=transfer["model"]["rounds"] > 1,
            confirmation_bytes=size,
            transfer_bytes=row["checkpoint_tensor_bytes"],
        )
    check(set(records) == ROSTER, "screen inventory changed")
    return records, grid[1:], sorted(keep), sorted(writes)


def interval(values):
    data = list(values)
    check(data and all(type(v) is int and v >= 0 for v in data), "invalid byte counts")
    return {"minimum": min(data), "maximum": max(data)}


def estimate(rows, complete, *, grid, pins, writes, finalists, rolling=False):
    """Envelope over all eligible classes. Nomination and model scores are never inputs."""
    check(
        set(rows) == ROSTER
        and all(type(i) is int and i in ROSTER for i in complete)
        and len(set(complete)) == len(complete),
        "unrecognized milestone",
    )
    check(
        type(finalists) is int and finalists in (2, 4) and type(rolling) is bool,
        "invalid retention scenario",
    )
    check(
        all(
            type(v) is int and v > 0
            for row in rows.values()
            for v in (row["confirmation_bytes"], row["transfer_bytes"])
        )
        and all(type(row["loop"]) is bool for row in rows.values()),
        "invalid model accounting",
    )
    check(
        grid == list(range(clock.SCREEN + clock.GRID, clock.END + 1, clock.GRID))
        and pins == sorted({128, clock.SCREEN, *(s for w in stages.CAPS for s in Stage(w).pins)})
        and writes == sorted(set(pins).union(range(128, max(pins) + 1, 128))),
        "unexpected checkpoint set",
    )
    # Simulate two added files per pending screen, one per continuation and
    # four per full run for extra clocks, best and recovery. No claim of an upper bound.
    screen_count, follow_count, full_count = (
        (4, len(grid) + 1, len(pins) + 4) if rolling else (2, len(grid), len(pins))
    )
    remaining = sorted(ROSTER.difference(complete))
    screens = sum(rows[i]["confirmation_bytes"] for i in remaining) * screen_count
    groups = [[r for r in rows.values() if r["loop"] == multi] for multi in (True, False)]
    check(all(len(g) >= finalists // 2 for g in groups), "insufficient role coverage")
    options = []
    for a, b in product(*groups):
        small = a["confirmation_bytes"] + b["confirmation_bytes"]
        large = a["transfer_bytes"] + b["transfer_bytes"]
        # A paired run must continue both finalists. Other finalists are distinct.
        extras = [0]
        if finalists == 4:
            rest = [
                sorted(t["confirmation_bytes"] for t in group if t is not winner)
                for group, winner in zip(groups, (a, b))
            ]
            extras = [sum(g[i] for g in rest) for i in (0, -1)]
        for additional in extras:
            phase_c = (small + additional) * follow_count
            confirm = 3 * small * full_count
            transfer = large * full_count
            options.append(
                dict(
                    finalists=phase_c,
                    confirmation=confirm,
                    transfer=transfer,
                    through_confirmation=screens + phase_c + confirm,
                    all_phases=screens + phase_c + confirm + transfer,
                    phase_d_scheduled_writes=(3 * small + large) * len(writes),
                )
            )
    return dict(
        finalists=finalists,
        checkpoint_counts=dict(screen=screen_count, continued=follow_count, full=full_count),
        pending_screens=remaining,
        remaining_screen_bytes=screens,
        byte_ranges={k: interval(option[k] for option in options) for k in options[0]},
    )


def forecast(complete=AFTER_21):
    rows, grid, pins, writes = catalog()
    return dict(
        stage="case-free-storage-scenario-v1",
        ready_to_train=False,
        completed_architecture_screens=sorted(complete),
        additional_finalist_grid=grid,
        fixed_pins=pins,
        scheduled_writes=writes,
        tensor_bytes=[rows[j] for j in sorted(rows)],
        scenarios={
            f"{number}-{kind}": estimate(
                rows,
                complete,
                grid=grid,
                pins=pins,
                writes=writes,
                finalists=number,
                rolling=kind == "illustrative",
            )
            for kind in ("fixed", "illustrative")
            for number in (2, 4)
        },
    )


if __name__ == "__main__":
    print(json.dumps(forecast(), sort_keys=True, separators=(",", ":"), allow_nan=False))
