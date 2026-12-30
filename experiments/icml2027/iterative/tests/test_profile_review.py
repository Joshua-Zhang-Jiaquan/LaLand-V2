"""Fault injection for the standalone aggregate exporter."""

import json
from pathlib import Path
import runpy

import pytest

from training import audit


@pytest.fixture
def worker(tmp_path, monkeypatch):
    program = Path(__file__).resolve().parents[4] / "scripts/icml2027-iterative-review.py"
    review = runpy.run_path(str(program))
    profile = dict(
        warmup=20,
        measured=100,
        training_throughput=32.0,
        peak_board_gib=70.0,
        cost=dict(sample_step=2, matrix_flops_per_position=30.0),
    )
    monkeypatch.setattr(audit, "profiles", lambda *args: dict(profiles=[profile]))
    trace = [
        dict(rank=i, mass_audit=dict(coordinates=2, nonpositive=0, nonfinite=0, flagged=0))
        for i in range(8)
    ]
    checks = [dict(max_abs=0, loss_differences=dict(grad=0)) for _ in range(8)]
    (tmp_path / "replay-16384.json").write_text(json.dumps(dict(step=2, checks=checks)))
    rows = [
        dict(
            step=i,
            tokens=i * 524288,
            width=16384,
            batch=32,
            packed=[12, 1024, 65],
            grad=1.0,
            objective=2.0,
            peak_board_fraction=0.8,
        )
        for i in range(1, 121)
    ]

    def run():
        (tmp_path / "execution-16384.json").write_text(json.dumps(dict(workers=trace)))
        (tmp_path / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return review["qualification"](tmp_path, 120)

    return run, trace, rows


def test_hardware_summary(worker):
    run, trace, rows = worker
    assert run()["positive_coordinates"] == 16
    trace[7]["mass_audit"]["flagged"] = 1
    with pytest.raises(ValueError, match="memory"):
        run()


@pytest.mark.parametrize(
    "field,value",
    [("grad", float("inf")), ("packed", [12, 1024, 64]), ("step", 2), ("peak_board_fraction", 1)],
)
def test_warmup_corruption(worker, field, value):
    run, _, rows = worker
    rows[0][field] = value
    with pytest.raises(ValueError, match="trace"):
        run()


def test_operator_requires_binding_and_existing_review(tmp_path, monkeypatch):
    from evaluation.long_context import digest

    program = Path(__file__).resolve().parents[4] / "scripts/icml2027-iterative-operation.py"
    operate = runpy.run_path(str(program))["operate"]
    (tmp_path / "locks").mkdir()
    config = {"id": "arm"}
    ticket = {"recipes": {"arm": digest(config)}, "minutes": {"arm": 30}}
    pin = digest(ticket)
    batch = dict(review=pin, ticket=ticket, configs={"arm": config})
    monkeypatch.setitem(operate.__globals__, "execute", lambda *a, dispatch: dispatch)
    args = (tmp_path, tmp_path, batch, pin, "arm")
    with pytest.raises(FileNotFoundError):
        operate(*args, True)
    assert operate(*args, False) is False
    assert operate(*args, True) is True
    config["steps"] = 512
    with pytest.raises(ValueError, match="wrong arm"):
        operate(*args, True)
    ticket["minutes"]["arm"] = 210
    with pytest.raises(ValueError, match="wrong review"):
        operate(*args, True)


def test_four_prefix_matches_full_decoder():
    import torch
    from iterative.model import Model, preset

    program = Path(__file__).resolve().parents[4] / "scripts/icml2027-iterative-interventions.py"
    four = runpy.run_path(str(program))["four"]
    model = Model(preset("A4", "tiny")).eval()
    with torch.inference_mode():
        state = model.commit(torch.randint(model.cfg.text_vocab, (1, 160)))
        for option in (
            {},
            dict(no_memory=True),
            dict(no_copy=True),
            dict(no_feedback=True),
            dict(force=torch.tensor([[[0, -1]]])),
        ):
            short = four(model, state, 103, dict(option))
            _, full, _, _ = model.predict(state, seed=103, diagnostics=dict(option))
            assert torch.equal(short, full[:, :4])


def test_replica_norm():
    import torch

    program = Path(__file__).resolve().parents[4] / "scripts/icml2027-iterative-replication.py"
    difference = runpy.run_path(str(program))["difference"]
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([3.0, 3.0])
    assert difference([(a, b)]) == dict(elements=2, max_abs=1.0, relative_l2=0.2)
    with pytest.raises(ValueError, match="layout"):
        difference([(a, b[:1])])


def test_paired_report(monkeypatch):
    from copy import deepcopy
    from evaluate import DOMAINS

    program = Path(__file__).resolve().parents[4] / "scripts/icml2027-iterative-pairs.py"
    contrast = runpy.run_path(str(program))["contrast"]
    monkeypatch.setattr(contrast.__globals__["development"], "_paired", lambda a, b: None)
    monkeypatch.setitem(contrast.__globals__, "cases", lambda a: a["identities"])

    def monitor(loss):
        return dict(
            identities="same",
            causal=loss,
            rows=[dict(domain=d, long=dict(nll=loss)) for d in DOMAINS for _ in range(64)],
            domains={d: dict(long=dict(nll=loss), net=0) for d in DOMAINS},
            trials=[
                dict(domain=d, id=i, exact=0, removed=0) for d in DOMAINS[:2] for i in range(20)
            ],
        )

    a, b = monitor(1.0), monitor(2.0)
    a["trials"][0]["exact"] = 1
    a["domains"][DOMAINS[0]]["net"] = 1
    summary = contrast(a, b)
    assert summary["relative_loss_gain"] == 0.5 and summary["net_gain_points"] == 2.5
    bad = deepcopy(a)
    bad["identities"] = "other"
    with pytest.raises(ValueError, match="misaligned"):
        contrast(bad, b)
    a["trials"][0]["removed"] = 1
    with pytest.raises(ValueError, match="net"):
        contrast(a, b)
