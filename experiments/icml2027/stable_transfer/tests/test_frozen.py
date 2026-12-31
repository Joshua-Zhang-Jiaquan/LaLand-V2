from copy import deepcopy

import numpy as np
import pytest
import torch

import stable_transfer as transfer


def qualified():
    report = dict(
        binding=transfer.protocol.registration(),
        eligible_audit=True,
        receipt="chain",
        numerical={
            k: dict(
                eligible=True,
                records=count,
                targets=256 * count,
                maximum={
                    name: transfer.LIMIT / 2 for name in ("target", "dense", "mutual")
                },
            )
            for k, count in transfer.COUNTS.items()
        },
        results={
            "effects": {
                "16K": {
                    "all": {
                        k: {"ci95": [0.02, 0.03]} for k in ("C_minus_D", "A_minus_D")
                    }
                }
            }
        },
    )
    proof = dict(
        split="training",
        aggregate="fit",
        source=transfer.schema(),
        threshold=transfer.LIMIT,
        numpy=str(np.__version__),
        torch=str(torch.__version__),
        receipt="chain",
        audit=[
            dict(
                cohort=label,
                width=width,
                cuts_passed=[0, 11],
                scored=256,
                max_normalization_error=1e-12,
                stable_max_absolute_nats=1e-6,
                max_absolute_nats={
                    key: 1e-12 for key in (*transfer.ALL, "A_minus_D", "C_minus_D")
                },
            )
            for label, width in [("screen", 16384), ("early", 16384), ("early", 4096)]
        ],
    )
    return report, proof


def test_training_proof_required():
    report, proof = qualified()
    transfer.qualify(report, proof, "fit")
    for key, val in [
        ("width", 16384),
        ("cuts_passed", [0]),
        ("scored", 255),
        ("max_normalization_error", 1e-10),
        ("stable_max_absolute_nats", 3e-5),
        ("max_absolute_nats", {}),
    ]:
        bad = deepcopy(proof)
        bad["audit"][2][key] = val
        with pytest.raises(ValueError):
            transfer.qualify(report, bad, "fit")
    with pytest.raises(ValueError):
        transfer.qualify(report, {**proof, "receipt": "other"}, "fit")
    report["numerical"]["all"]["records"] = 511
    with pytest.raises(ValueError):
        transfer.qualify(report, proof, "fit")


def test_unregistered_protocol_blocks_before_any_model_or_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(transfer, "HERE", tmp_path)
    monkeypatch.setattr(
        transfer.original.parent, "verified", lambda *_: pytest.fail("opened inputs")
    )
    monkeypatch.setattr(
        transfer.original, "load", lambda *_: pytest.fail("opened reader")
    )
    result = tmp_path / "private"
    with pytest.raises(ValueError):
        transfer.evaluate(None, None, result, "a" * 64)
    assert not result.exists()


def test_replay_fails_tighter_limit_before_legacy_decoder():
    test_item = dict(
        stats={"error": 0.00005},
        proof=None,
        diagnostic=dict(
            target=0.00005,
            dense=0.0,
            mutual=0.00005,
            original=0.0,
            original_exceedances=0,
        ),
    )
    with pytest.raises(ValueError, match="bound changed"):
        transfer.packet([[test_item] * 2] * transfer.original.TOTAL)


def test_paired_stale_coefficients_and_interaction_sign():
    n = transfer.original.TOTAL
    x = {key: np.full((n, 8, 32), 4.0, dtype=np.float64) for key in transfer.ALL}
    y = deepcopy(x)
    z = deepcopy(x)
    y["D"][:, :, 1:] -= 0.125
    z["D"][:, :, 1:] -= 0.0625
    gpu = np.full((n, 2), 4.0)
    result = transfer.effects({"4K": (x, x), "16K": (y, z)}, gpu)
    assert result["local_criteria_met"]
    for k in ("early_D_minus_late_D", "early_C_minus_early_D"):
        assert result["earlier_coefficients"]["16K"][k]["mean"] == 31 / 32 / 16
        assert result["earlier_coefficients"]["4K"][k]["mean"] == 0
    assert result["effects"]["16K_minus_4K"]["all"]["A_minus_D"]["mean"] == 31 / 32 / 8
    z["D"][0, 0, 0] -= 1
    with pytest.raises(ValueError, match="unpaired"):
        transfer.effects({"4K": (x, x), "16K": (y, z)}, gpu)


def test_full_vocabulary_must_be_finite():
    for row in (
        [0.0, float("-inf")],
        [0.0, float("inf")],
        [3e38, -3e38],
        [float("nan"), 0.0],
    ):
        with pytest.raises(ValueError):
            transfer.normalize(torch.tensor([row]))
    logits = torch.randn(5, 1025)
    assert torch.equal(
        transfer.normalize(logits), transfer.arithmetic.normalize(logits)
    )
    assert transfer.observe.__wrapped__.__globals__["evaluate_tile"] is transfer.tile
    assert transfer.tile.__globals__["normalize"] is transfer.normalize
    assert transfer.combine.__globals__["F"].log_softmax is transfer.normalize
    assert transfer.verify.__wrapped__.__globals__["one"] is transfer.literal_one


def test_unexpected_implementation_fails_before_development_read(monkeypatch):
    pin = transfer.implementation()
    assert len(pin) == 64 and transfer.implementation() == pin
    decision = dict(
        decision=transfer.GO,
        design=transfer.sha(transfer.HERE / "DESIGN.md"),
        fit="a",
        audit="b",
        receipt="c",
        implementation=pin,
    )
    monkeypatch.setattr(transfer, "read", lambda *_: decision)
    monkeypatch.setattr(transfer, "implementation", lambda: "other")
    monkeypatch.setattr(
        transfer.original.parent, "verified", lambda *_: pytest.fail("opened panel")
    )
    with pytest.raises(ValueError, match="registration"):
        transfer.material(None, None, "c" * 64)
