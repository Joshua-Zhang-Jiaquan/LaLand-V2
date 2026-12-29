"""First-order CPU regression only. All values are generated locally."""

import pytest
import torch

from architecture import memory, network
from architecture.archive import Pages
from long_audit.sparse_trial import GroupedPages
from joint_adjoint.model import qualify
from joint_adjoint.operator import compare, dimensions, same_bits
from joint_adjoint.positive import stress
from joint_adjoint.trial import Factors, Trial, factor_view, replay, unpack


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("style", ["uniform", "repeated", "invalid", "zero", "tied", "ragged"])
def test_backward_and_read_bits(dtype, style):
    result = compare(dtype=dtype, style=style, dim=64, cuts=5)
    assert result["verified_elements"] > 0


def test_zero_bit_mismatch_is_visible():
    with pytest.raises(AssertionError):
        same_bits(torch.tensor(0.0), torch.tensor(-0.0))


def test_gate_axis_and_policy_filter():
    # Size 16 occurs for both tiny gate history and K/V token count.
    for d in (8, 64):
        x = torch.randn(2, 4, 2, 2 * d, 1, dtype=torch.float64)
        view = factor_view(x)
        assert x.data_ptr() == view.data_ptr() and view.shape[-2:] == (16, d // 8)
        same_bits(x, unpack(view))
        assert type(Trial("kv").append(None, x)) is Pages
        assert type(Trial("joint").append(None, x)) is Factors
        kv = torch.zeros(2, 4, 2, 16, d, dtype=torch.bfloat16)
        assert type(Trial("joint").append(None, kv)) is GroupedPages
    for x in (torch.zeros(1, 4, 16, dtype=torch.long), torch.zeros(1, 4, 128)):
        assert type(Trial("joint").append(None, x)) is Pages


def test_imported_history_remains_differentiable():
    rng = torch.Generator().manual_seed(27)
    x = torch.randn(2, 8, 2, 128, 1, dtype=torch.float64, generator=rng, requires_grad=True)
    y = torch.randn(2, 2, 2, 128, 1, dtype=torch.float64, generator=rng, requires_grad=True)
    ids = torch.tensor([[[0, 0], [7, 9]], [[8, -1], [5, 5]]])
    before = x.detach().clone()

    def run(cls):
        bank = cls.append(Pages((x,)), y)
        out = bank.fetch(ids)
        assert bank.size(1) == 10 and bank.start == 0 and bank.size(3) == 128
        grads = torch.autograd.grad(out.square().sum(), (x, y))
        assert grads[0].count_nonzero() and grads[1].count_nonzero()
        return out, grads

    same_bits(run(Pages), run(Factors))
    same_bits(before, x)
    with pytest.raises(ValueError):
        Factors.append(Pages((x,), start=4), y)
    with pytest.raises(ValueError):
        factor_view(torch.zeros(1, 2, 2, 18, 1, dtype=torch.float64))
    with pytest.raises(ValueError):
        factor_view(x.float())


def test_exception_restores_module_lookups():
    old = network.archive
    with pytest.raises(RuntimeError):
        with replay("joint"):
            assert memory.Pages is not Pages
            raise RuntimeError("intentional failure in disposable CPU trial")
    assert network.archive is old and memory.Pages is Pages


@pytest.mark.parametrize(
    "arm,dtype",
    [("additive", torch.bfloat16), ("indexed", torch.bfloat16), ("lexical", torch.float32)],
)
def test_checkpoint_restore(arm, dtype):
    with torch.random.fork_rng(devices=[]):
        before = torch.get_rng_state()
        r = qualify(arm, dtype, blocks=5, group=2, segment=64 if arm == "additive" else 32)
        assert r["clean_restore_exact"] and r["traced_pair_exact"]
        assert r["trace_vs_clean_nonzero"]["native"] == r["trace_vs_clean_nonzero"]["joint"]
        assert r["raw_parameter_tensors"] > 0
        if arm == "indexed":
            assert r["gaussian_calls"] and r["norm"] > 1
        assert torch.equal(before, torch.get_rng_state())


def test_cost_and_metadata_bounds():
    report = dimensions(524288)
    assert report["kv_prefix_zero"] == 16.125 * 2**30
    assert report["fp64_prefix_zero"] == 4.03125 * 2**30
    assert report["kv_plus_history_leaf_bytes"] == 320 * 2**20
    cuts = 8
    b = compare(cuts=cuts, profile=True)
    depth = cuts.bit_length() - 1
    assert b["native"]["refs"] == 3 * cuts * depth // 2
    assert b["joint"]["refs"] == 3 * cuts * (cuts - 1 + 3 * depth) // 4
    assert b["native"]["sparse_logical_output_bytes"] == 0
    assert (
        b["joint"]["sparse_logical_output_bytes"] > b["joint"]["sparse_component_output_bytes"] > 0
    )
    # CPU-visible fresh storage is diagnostic. Avoid imposing hardware or
    # allocator performance thresholds in tests.


@pytest.mark.parametrize("mode", ["additive", "forget", "write", "gated"])
def test_initial_positive_reference(mode):
    r = stress("initial", mode)
    assert r["archive_exact"] and r["flagged"] == 0
    assert max(r["gradient_relative"].values()) < 1e-5
    assert r["query_mass_max_relative"] < 1e-5
    assert r["mixed_gradient_relative"] < 1e-5


def test_known_preexisting_cancellation_is_separate():
    bad = stress("adversarial", "gated")
    assert bad["archive_exact"] and bad["min_reference_mass"] > 0
    assert bad["flagged"] > 0 and bad["min_mass"] < 0
    additive = stress("adversarial", "additive")
    assert additive["archive_exact"] and additive["min_mass"] > 0
    # This case can show lost precision even with zero mass flags.
    assert additive["flagged"] == 0 and additive["query_mass_relative"] > 1e-4
    for row in (additive, bad):
        assert row["mixed_read_max_abs"] < 1e-5
        assert row["mixed_gradient_relative"] < 1e-5


def test_scheduled_fixed_cut():
    r = qualify("additive", torch.bfloat16, blocks=5, group=2, segment=64, fixed=True)
    assert r["replay_mode"] == "fixed segment" and r["group"] is None
    assert r["clean_restore_exact"] and r["traced_pair_exact"]


def test_trace_drift_kept_separate_from_native():
    from joint_adjoint.model import trace_delta

    zero = torch.tensor([0.0])
    clean = dict(
        rows=[],
        routes=[torch.tensor([0])],
        noise=[],
        mass=[],
        raw=zero,
        norm=zero,
        clipped=zero,
        after=(zero, zero, torch.tensor([2])),
    )
    changed = dict(clean, raw=zero + 1e-12)
    drift = trace_delta(clean, changed)
    assert drift.keys() == {"raw"} and drift["raw"]["bytes_different"] > 0
    with pytest.raises(AssertionError):
        trace_delta(clean, dict(changed, routes=[torch.tensor([1])]))
    with pytest.raises(AssertionError):
        trace_delta(clean, dict(changed, raw=zero + 1e-2))
