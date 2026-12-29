import pytest
from timing_dev.clock import WALL, split


def capture():
    rows = []
    events = []
    panels = []
    seconds = 0
    prior = 0

    def add(label, duration):
        nonlocal seconds
        seconds += duration
        events.append(dict(step=k, attempt="one", event=label, hours=seconds / WALL))

    for k in range(1, 513):
        if k == 2:
            add("replayed", 4)
        panel = k in (128, 256, 263, 384, 512)
        add("update", 12 if panel else 2)
        rec = dict(step=k, hours=seconds / WALL, seconds=2)
        if panel:
            rec["dev"] = 3
            panels.append(
                dict(
                    last=k,
                    development=dict(causal=3, retrieve=k not in (256, 384)),
                    train_seconds=2 * (k - prior),
                )
            )
            prior = k
        rows.append(rec)
        if k <= 2 or panel:
            add("checkpoint", 3)
        if k <= 2:
            add("restored", 2)
    add("exit", 1)
    report = dict(
        seed=42,
        step=512,
        positions=512 * 524288,
        world=8,
        split="development",
        status="complete",
        receipt=dict(attempts=1, scheduler_gpu_hours=seconds / WALL + 0.1),
        intervals=panels,
        trainer_gpu_hours=seconds / WALL,
        profiles=[dict(cost=dict(measured_positions_per_second=262144))],
    )
    return rows, events, report


def test_parts():
    summary = split(*capture())
    assert summary["validation_and_sync_seconds"] == pytest.approx(50)
    assert summary["cold_replay_seconds"] == pytest.approx(18)
    assert summary["post_replay_checkpoint_seconds"] == pytest.approx(15)
    assert summary["training_seconds_after_replay"] == pytest.approx(1020)
    assert summary["other_update_residual_seconds"] == pytest.approx(0, abs=1e-9)
    assert summary["trainer_seconds"] == pytest.approx(1104)
    assert summary["trainer_positions_per_second"] == pytest.approx(512 * 524288 / 1104)


@pytest.mark.parametrize(
    "location,key,val",
    [
        ("events", "event", "restored"),
        ("events", "hours", 0.0),
        ("events", "attempt", "two"),
        ("rows", "seconds", -1),
        ("rows", "step", 511),
        ("rows", "hours", 10),
        ("report", "split", "holdout"),
        ("report", "trainer_gpu_hours", 22),
        ("report", "seed", 43),
        ("report", "world", 16),
        ("report", "step", 2048),
        ("report", "status", "running"),
    ],
)
def test_inconsistent(location, key, val):
    rows, events, report = capture()
    obj = {"rows": rows[22], "events": events[22], "report": report}[location]
    obj[key] = val
    with pytest.raises(ValueError):
        split(rows, events, report)
