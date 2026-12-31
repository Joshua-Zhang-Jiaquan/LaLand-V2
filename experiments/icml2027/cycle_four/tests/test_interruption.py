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
