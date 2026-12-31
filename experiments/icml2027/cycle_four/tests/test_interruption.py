"""Keep the interrupted update log separate from the resumed optimizer cursor."""

import json
from pathlib import Path
import runpy

import pytest

from cycle_four import replay
from training.store import reconcile

root = Path(__file__).resolve().parents[4] / "scripts"
host = runpy.run_path(str(root / "icml2027-cycle-four-interruption.py"))
history = host["history"]


def synthetic(tmp_path, monkeypatch):
    env = history.__globals__
    monkeypatch.setitem(env, "STEP", 4)
    monkeypatch.setitem(env, "QUALIFIED", 2)
    rows = []
    for i in range(1, 7):
        rows.append(
            json.dumps(
                dict(
                    step=i,
                    tokens=replay.TOKENS[i],
                    seconds=1.0,
                    throughput=524288.0,
                    stage=0,
                    batch=32,
                    width=16384,
                    objective=1.0,
                    grad=1.0,
                    peak_board_fraction=0.75,
                )
            )
            + "\n"
        )
    path = tmp_path / "training.jsonl"
    path.write_text("".join(rows))
    return path, rows


def test_reconciliation_preserves_every_tail_byte(tmp_path, monkeypatch):
    path, rows = synthetic(tmp_path, monkeypatch)
    evidence = history(tmp_path)
    assert path.read_text() == "".join(rows)
    assert (
        evidence["discarded_updates"] == 2
        and evidence["discarded_positions"] == 1048576
    )
    assert evidence["completed_attempt_update_hours"] == 2 * 8 / 3600
    assert evidence["retained_update_hours"] == 4 * 8 / 3600
    reconcile(tmp_path, 4)
    assert path.read_text() == "".join(rows[:4])
    assert next(tmp_path.glob("replayed-*.jsonl")).read_text() == "".join(rows[4:])
    assert evidence["prefix"] == history(tmp_path)["prefix"]
    assert history(tmp_path)["discarded_updates"] == 0


@pytest.mark.parametrize("change", ["corrupt", "partial", "missing", "duplicate"])
def test_ambiguous_history_held(tmp_path, monkeypatch, change):
    path, rows = synthetic(tmp_path, monkeypatch)
    if change == "corrupt":
        rows[1] = rows[1].replace("1048576", "1048575")
    elif change == "partial":
        rows[-1] = rows[-1].rstrip()
    elif change == "missing":
        rows = rows[:3]
    else:
        rows[-1] = rows[-2]
    path.write_text("".join(rows))
    with pytest.raises(ValueError):
        history(tmp_path)


def test_scientific_credit_excludes_only_interrupted_work(tmp_path):
    from cycle_four.review import recovered_history
    from cycle_four import campaign as c

    rows = []
    for i, (stage, width, batch) in enumerate(c.config.STEPS[:9732], 1):
        rows.append(
            json.dumps(
                dict(
                    step=i,
                    width=width,
                    batch=batch,
                    stage=stage,
                    tokens=replay.TOKENS[i],
                    seconds=1.0,
                    throughput=width * batch,
                    objective=1.0,
                    grad=1.0,
                    peak_board_fraction=0.8,
                )
            )
            + "\n"
        )
    path = tmp_path / "training.jsonl"
    path.write_text("".join(rows))
    saved = history(tmp_path)
    reconcile(tmp_path, 9728)
    with path.open("a") as f:
        f.writelines(rows[9728:9730])
    cursor = dict(step=9728)
    entry = dict(
        values=1,
        max_abs=0.0,
        loss_differences=dict.fromkeys(
            ("denoise", "answers", "router", "state_loss", "objective", "grad"), 0.0
        ),
    )
    replay_record = dict(
        checkpoint=cursor,
        world=8,
        bucket_cap_mb=64,
        credited_positions=2097152,
        discarded_positions=2097152,
        updates=[dict(step=i, checks=[entry] * 8) for i in (9729, 9730)],
    )
    result = tmp_path / "restart-9728.json"
    result.write_text(json.dumps(replay_record))
    assert recovered_history(tmp_path, cursor, saved) == pytest.approx(
        (9728 - 8954) * 8 / 3600
    )
    for key in (
        "tail",
        "prefix",
        "retained_update_hours",
        "completed_attempt_update_hours",
    ):
        with pytest.raises(ValueError):
            recovered_history(tmp_path, cursor, {**saved, key: 0})
    replay_record["updates"][0]["checks"].pop()
    result.write_text(json.dumps(replay_record))
    with pytest.raises(ValueError):
        recovered_history(tmp_path, cursor, saved)
