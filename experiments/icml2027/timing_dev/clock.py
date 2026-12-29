"""Bound the validation component without charging checkpoint writes or cold replay twice."""

from math import isfinite, isclose

STEPS = 512
WALL = 3600 / 8


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def split(rows, events, report):
    check(
        report["seed"] == 42
        and report["step"] == STEPS
        and report["positions"] == STEPS * 524288
        and report["world"] == 8
        and report["split"] == "development"
        and report["status"] == "complete"
        and report["receipt"]["attempts"] == 1,
        "only a complete original eight-card screen",
    )
    check(
        [r["step"] for r in rows] == list(range(1, STEPS + 1))
        and all(isfinite(r["seconds"]) and r["seconds"] > 0 and isfinite(r["hours"]) for r in rows),
        "incomplete timeline",
    )
    check(
        {r["attempt"] for r in events} and len({r["attempt"] for r in events}) == 1,
        "mixed attempts",
    )
    panels = {s["last"]: s for s in report["intervals"]}
    check(
        len(panels) == len(report["intervals"])
        and {128, 256, 384, 512} <= panels.keys()
        and set(panels) == {r["step"] for r in rows if "dev" in r},
        "unmatched evaluation steps",
    )
    expected = []
    for n in range(1, STEPS + 1):
        if n == 2:
            expected.append((n, "replayed"))
        expected.append((n, "update"))
        if n <= 2 or n in panels:
            expected.append((n, "checkpoint"))
        if n <= 2:
            expected.append((n, "restored"))
    expected.append((STEPS, "exit"))
    check([(e["step"], e["event"]) for e in events] == expected, "event order")
    current = 0.0
    checkpoints = 0.0
    ordinary = 0.0
    startup = 0.0
    end = 0.0
    observed = []
    for e in events:
        step = e["step"]
        event = e["event"]
        hours = e["hours"]
        row = rows[step - 1]
        check(isfinite(hours) and hours >= current, "clock reversed")
        seconds = (hours - current) * WALL
        if event == "update":
            check(
                current <= row["hours"] <= hours and (hours - row["hours"]) * WALL < 1,
                "update clock",
            )
        current = hours
        if step <= 2:
            startup += seconds
        elif event == "checkpoint":
            checkpoints += seconds
        elif event == "exit":
            end += seconds
        elif step in panels:
            due = panels[step]["development"]
            check(row["dev"] == due["causal"] and type(due["retrieve"]) is bool, "wrong validation")
            extra = seconds - row["seconds"]
            check(extra > 0, "invalid residual")
            observed.append(dict(step=step, answers=due["retrieve"], seconds=extra))
        else:
            ordinary += seconds - row["seconds"]
    training = sum(r["seconds"] for r in rows[2:])
    evaluation = sum(s["seconds"] for s in observed)
    wall = current * WALL
    check(
        current == report["trainer_gpu_hours"]
        and isclose(
            training + startup + ordinary + evaluation + checkpoints + end, wall, abs_tol=1e-6
        ),
        "unreconciled timeline",
    )
    check(
        isclose(
            sum(s["train_seconds"] for s in panels.values()),
            sum(r["seconds"] for r in rows),
            abs_tol=1e-5,
        ),
        "training duration",
    )
    return dict(
        cold_replay_seconds=startup,
        training_seconds_after_replay=training,
        validation_and_sync_seconds=evaluation,
        validation_windows=observed,
        other_update_residual_seconds=ordinary,
        post_replay_checkpoint_seconds=checkpoints,
        final_exit_seconds=end,
        trainer_seconds=wall,
        trainer_gpu_hours=current,
        scheduler_gpu_hours=report["receipt"]["scheduler_gpu_hours"],
        steady_positions_per_second=report["profiles"][0]["cost"]["measured_positions_per_second"],
        trainer_positions_per_second=report["positions"] / wall,
    )
