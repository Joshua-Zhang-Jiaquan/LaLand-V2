"""Mock telemetry only. These fixtures cannot serve as H100 qualification evidence."""

from copy import deepcopy
from pathlib import Path
import json
import sys

import pytest

from data import sha
from long_training import contract as c
from confirmation_schedule import plan
from confirmation_training import registration
from phase_d_parent import roster
from confirmation_qualify import __main__ as cli, fixtures, protocol as p, oracle, verify


def evidence(source):
    workers = []
    for rank in range(8):
        probes = [
            dict(
                observed=oracle.expected(seed, step, rank),
                mask_sha256=c.digest((seed, step, rank)),
                normal_error=1.0e-6,
                paired=True,
                regenerated=True,
                finite=True,
                chunk_equal=True,
            )
            for seed, step in p.CASES
        ]
        batches = []
        for i, step in enumerate(p.CALLS):
            row = dict(
                step=step,
                address=oracle.rows(42, step)[-1],
                bf16_calls=4,
                projections=4,
                teacher_frozen=True,
                teacher_sha256=c.digest("frozen"),
                gradient_sha256=c.digest(["grad", step]),
                state_sha256=c.digest(["params", step]),
                gradient_norm=0.42,
                cuda_ms=200.0,
                wall_seconds=0.25,
                matrix_flops=800 if i == 1 else None,
                retained_matrix_flops=None if i in (1, 3) else 800,
                loss=dict(
                    objective=2.0, denoise=1.0, answers=3.0, state_loss=0.1, router=0.0, grad=0.42
                ),
            )
            if i == 0:
                row.update(
                    reference=dict(
                        local_spread=0.3,
                        expected_norm=0.42,
                        native_norm=0.42,
                        clip_error=1.0e-8,
                        tolerance_ratio=0.02,
                    ),
                    local_sha256=c.digest(["gradient", rank]),
                )
            batches.append(row)
        workers.append(
            dict(
                rank=rank,
                device="simulated H100",
                capability=[9, 0],
                total_bytes=80 * 2**30,
                probes=probes,
                initial_sha256=c.digest(0),
                broadcast_sha256=c.digest(0),
                batches=batches,
                restored_sha256=batches[0]["state_sha256"],
                plain_restored_sha256=batches[0]["state_sha256"],
                observer_effect=dict(
                    parameters_and_moments=0.001, gradients=0.03, max_gradient_error=1e-7
                ),
                restart=dict(parameters_and_moments=0.01, gradients=0.1, max_gradient_error=1.0e-6),
            )
        )
    return dict(
        **source,
        world=8,
        backend="nccl",
        topology=fixtures.topology(),
        calls=list(p.CALLS),
        schedule=plan.receipt(plan.Schedule("confirmation", 42)),
        workers=workers,
        checkpoint=dict(sha256=c.digest("synthetic"), bytes=1024),
        measurements=[
            dict(
                seconds=0.2,
                throughput=5 * p.POSITIONS,
                allocated_gib=1.0,
                reserved_gib=1.5,
                board_gib=2.0,
                peak_board_fraction=0.05,
                mean_board_fraction=0.04,
                mean_gpu_busy=None,
            )
            for _ in p.CALLS
        ],
        wall_seconds=90.0,
    )


def test_missing_release_and_nonmanifest_source_cannot_launch(tmp_path):
    root = Path(roster.__file__).resolve().parents[1]
    files = {
        str((root / k).resolve().relative_to(root.parents[1])): v
        for k, v in roster.dependencies(root).items()
    }
    local = {"experiments/icml2027/confirmation_qualify/protocol.py": "f" * 64}
    files.update(registration.files())
    files.update(local)
    path = tmp_path / "files.sha256"
    with pytest.raises(ValueError, match="release"):
        p.verify_archive(tmp_path, "0" * 64, local, True)
    path.write_text("".join(f"{v}  {k}\n" for k, v in files.items()))
    pin = sha(path)
    p.verify_archive(tmp_path, pin, local, True)
    with pytest.raises(ValueError, match="absent"):
        p.verify_archive(tmp_path, pin, dict.fromkeys(local, "b" * 64), True)
    with pytest.raises(ValueError, match="release"):
        p.verify_archive(tmp_path, "0" * 64, local, True)


@pytest.fixture()
def invented():
    source = p.source("a" * 64)
    return source, evidence(source)


def test_measurement_failures_are_verified_without_authorizing_promotion(invented):
    source, good = invented
    summary = verify.assess(good, source)
    assert summary["verified"] and summary["passed"] and not summary["grants_training"]
    assert summary["coordinates"]["philox_words"] == 18432
    assert summary["profile"]["measured_steps"] == [3, 4, 5, 6]
    assert summary["profile"]["synthetic_positions_per_second"] == 5 * p.POSITIONS
    for mutate in (
        lambda w: w["probes"][7]["observed"].update(word_sha256="0" * 64),
        lambda w: w["probes"][0]["observed"]["physical"].reverse(),
        lambda w: w["probes"][0].update(normal_error=0.01),
        lambda w: w["probes"][0].update(regenerated=False),
        lambda w: w["batches"][2].update(gradient_sha256=c.digest("drift")),
        lambda w: w["batches"][0]["reference"].update(tolerance_ratio=2.0),
        lambda w: w["batches"][3].update(bf16_calls=0),
        lambda w: w["batches"][2].update(retained_matrix_flops=799),
        lambda w: w["observer_effect"].update(gradients=2),
        lambda w: w["batches"][3]["loss"].update(denoise=50.0),
        lambda w: w.update(plain_restored_sha256=c.digest("wrong reference")),
        lambda w: w["batches"][4].update(teacher_frozen=False),
        lambda w: w.update(restored_sha256=c.digest("wrong checkpoint")),
        lambda w: w["restart"].update(parameters_and_moments=1.01),
        lambda w: w["batches"][2]["loss"].update(answers=5.0),
    ):
        bad = deepcopy(good)
        mutate(bad["workers"][5])
        result = verify.assess(bad, source)
        assert result["verified"] and not result["passed"] and result["failures"]
    for mutate in (
        lambda d: d["workers"].pop(),
        lambda d: d["workers"][4]["batches"][3].update(retained_matrix_flops=True),
        lambda d: d["measurements"][1].update(seconds=0.5),
        lambda d: d["workers"][2].update(device="A100"),
        lambda d: d.update(backend="gloo"),
        lambda d: d["topology"].update(production_qualification=True),
    ):
        bad = deepcopy(good)
        mutate(bad)
        with pytest.raises(ValueError):
            verify.assess(bad, source)


def test_canonical_independent_summary_replay_and_cli(tmp_path, invented, monkeypatch, capsys):
    source, report = invented
    root = tmp_path / "report"
    root.mkdir()
    # Construct a synthetic receipt in memory instead of granting the worker a release.
    data = p.write_new(root / "evidence.json", report)
    summary = verify.assess(report, source)
    pin = p.write_new(root / "complete.json", dict(evidence_sha256=data, summary=summary))
    result = verify.replay(root, expected=pin, release_sha256=source["release_sha256"])
    assert result["complete_sha256"] == pin and result["device"] == "simulated H100"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "confirmation_qualify",
            "verify",
            "--out",
            str(root),
            "--release-sha256",
            source["release_sha256"],
            "--expected",
            pin,
        ],
    )
    cli.main()
    assert json.loads(capsys.readouterr().out) == result
    with pytest.raises(ValueError):
        verify.replay(root, expected=pin, release_sha256="b" * 64)
    with pytest.raises(ValueError):
        verify.replay(root, expected="c" * 64, release_sha256=source["release_sha256"])
    receipt = root / "complete.json"
    receipt.write_bytes(
        c.canonical(dict(evidence_sha256=data, summary=dict(summary, passed=False)))
    )
    with pytest.raises(ValueError, match="aggregate"):
        verify.replay(root, expected=sha(receipt), release_sha256=source["release_sha256"])
    raw = root / "evidence.json"
    raw.write_bytes(raw.read_bytes() + b" ")
    with pytest.raises(ValueError, match="digest"):
        verify.replay(root, expected=sha(receipt), release_sha256=source["release_sha256"])
    (root / "generated-step1.pt").touch()
    with pytest.raises(ValueError, match="inventory"):
        verify.replay(root, expected=sha(receipt), release_sha256=source["release_sha256"])
