"""Tiny CPU equivalents only. Never start the CUDA runner."""

from dataclasses import replace

import pytest
import torch

from long_probe import checks, schema as s
from long_probe.kv import Work, difference

CPU = torch.device("cpu")


@pytest.mark.parametrize(
    "case",
    [
        s.Case("batched", 256, 64, 2, 2, 4),
        s.Case("empty", 256, 64, 2, 1, 4, pattern="empty"),
        s.Case("prior", 384, 64, 2, 2, 4, prior=128),
        s.Case("repeat", 1280, 64, 2, 1, 4, pattern="repeat", checkpoint=True),
    ],
)
def test_archive_eligibility_and_reverse(case):
    work = Work(case, 996, CPU)
    for method in s.METHODS:
        row = work.validate(method)
        s.valid(row, s.KV_FIELDS)
        assert all(row[k] * s.WORLD == n for k, n in s.expected_kv(case).items())
        assert row["sum_forward_diff"] == row["sum_gradient_diff"] == 0
        assert row["sum_invalid_reads"] == row["sum_reference_forward_diff"] == 0
        assert row["max_reference_grad_rel_l2"] <= 0.05
        assert all(t.grad is None for t in work.inputs)


def test_detect_future_and_perturbed_payload():
    work = Work(s.Case("small", 256, 64, 2, 1, 4), 817, CPU)
    outputs, grads = work.pair("grouped")
    with torch.no_grad():
        outputs[0][0, 0, 1, 0, 0, 0] += 8
        grads[1][0, 0, -1, -1, -1] += 8
        bad, future, abs_error, rel_error = work.independent(outputs, grads)
        assert bad == 1 and not future and abs_error > 7 and rel_error > 0.05
        work.indices[0][0, 0, 2] = 2
        with pytest.raises(ValueError):
            work.independent(outputs, grads)


def test_comparison_precision_and_nonfinite():
    x = torch.tensor([1.0], dtype=torch.float64)
    assert difference((x + 1e-10,), (x,))[1] > 0
    with pytest.raises(FloatingPointError):
        difference((x * float("nan"),), (x,))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 131072},
        {"prior": 8192},
        {"heads": 5},
        {"batch": 3},
        {"width": 65536, "batch": 2, "heads": 4},
        {"segment": 31},
        {"segment": 8192},
    ],
)
def test_reject_shapes(kwargs):
    with pytest.raises(ValueError):
        replace(s.GRID[0], **kwargs)


@pytest.mark.parametrize("kind", s.CORRECTION)
def test_positive_replay_and_cancellation(kind):
    row = checks.correction(kind, 211, CPU)
    s.valid(row, s.CORRECTION_FIELDS)
    assert row["sum_coordinates"] == 128 and row["sum_exact_bank_diff"] == 0
    assert row["max_replay_mass_rel"] < 1e-5
    assert row["max_replay_state_rel_l2"] < 1e-5
    assert row["max_replay_read_abs"] < 1e-5
    if kind in ("initial", "decay", "additive"):
        assert row["sum_flagged"] == 0
        assert row["max_gradient_rel_l2"] < 1e-5
    if kind == "adversarial":
        assert row["sum_flagged"] > 0 and row["max_mass_rel"] > 0.1


def test_traced_right_aligned_attention():
    factory = checks.attention.causal_lower_right
    row = checks.dense(32, 64, 101, CPU)
    assert factory is checks.attention.causal_lower_right
    s.valid(row, s.DENSE_FIELDS)
    assert row["sum_native_conflict"] in (0, 1)
    assert not row["sum_forward_diff"] and not row["sum_gradient_diff"]
    assert row["max_reference_abs"] < 1e-5 and row["max_future_abs"] == 0
    assert row["sum_forward_flops"] == 4 * 4 * 32 * 64 * 8
    assert row["sum_backward_flops"] == 2 * row["sum_forward_flops"]


@pytest.mark.parametrize("name", s.PREFIX)
def test_target_and_future_independence(name):
    row = checks.prefix(name, 211, CPU, width=256)
    s.valid(row, s.PREFIX_FIELDS)
    assert row["max_live_abs"] < 1e-5
    assert all(n == 0 for k, n in row.items() if k != "max_live_abs")


def test_shape_limits_before_any_allocation():
    with pytest.raises(ValueError):
        checks.prefix(s.PREFIX[0], 211, CPU, width=524288)
    with pytest.raises(ValueError):
        checks.dense(4096, 65536, 211, CPU)
    with pytest.raises(ValueError):
        checks.dense(32, 131072, 211, CPU)
