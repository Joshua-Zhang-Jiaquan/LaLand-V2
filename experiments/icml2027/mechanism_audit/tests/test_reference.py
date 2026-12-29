"""CPU differential and regression checks on fresh deterministic tensors."""

import pytest
import torch

from mechanism_audit import audit, online, protocol, recurrence, seed_reference, state


@pytest.mark.parametrize("policy", recurrence.POLICIES)
def test_fp64_sparse_partition_and_gradient(policy):
    stats = recurrence.compare(policy, seed=883)
    assert all(v["rel_l2"] < 5e-6 for v in stats.values())


@pytest.mark.parametrize("key", ["21", "22", "23", "24", "31", "32", "33"])
def test_fp64_refinement_and_gradient(key):
    result = state.compare(key)
    assert max(result[x]["rel_l2"] for x in ("output", "grad")) < 5e-6


@pytest.mark.parametrize("key", ["09", "11", "17", "22", "24", "stress"])
def test_full_replay_gradient_and_checkpoint(key):
    result = online.compare(key, extra=True)
    audit.checks(result)
    assert set(result) == {"packed", "stream", "singleton"}


@pytest.mark.parametrize("key", ["17", "22", "24", "27", "30", "stress"])
def test_no_future_influence_across_block_and_partial_boundaries(key):
    for cut in (128, 137, 159):
        check = protocol.causality(key, cut, seed=9191)
        assert check["max_abs_live_error"] < 1e-5
        assert check["max_abs_future_effect"] == 0.0


@pytest.mark.parametrize("key", ["22", "23", "24"])
def test_persistent_seed_sensitivity(key):
    samples = seed_reference.seed_effect(key)
    for result in samples:
        for item in ("latent", "plan", "first_logits"):
            assert (result[item] > 0) == (key == "24")


def test_frozen_teacher_condition_is_training_only():
    result = protocol.teacher()
    assert result["ce_gradient"] == result["token_ce"] == 0
    assert min(result["aux"], result["aux_gradient"]) > 0


def test_native_buffer_placement_receipt():
    # Meta checks emulate default-device construction. The independent launch
    # adapter can move the single CPU buffer before the teacher branch runs.
    for key, profile in protocol.placement().items():
        assert profile["project_device"] == "meta"
        assert profile["basis_shape"] == [640, 256 if key.startswith("1b") else 160]
        assert profile["unequal_buffers"] in ([], ["refiner.target_basis"])


def test_registration_matches_expected_initialization_contrasts():
    pairs = protocol.initialization()
    assert not any(
        pairs[k]["changed"] for k in ("08_17", "17_25", "17_27", "21_28", "21_31", "21_32")
    )
    assert set(pairs["08_09"]["changed"]) == {
        "copy_head." + k for k in ("slot", "source", "q.weight", "k.weight")
    }
    assert len(pairs["21_22"]["changed"]) == 12
    assert len(pairs["23_24"]["changed"]) == 13


@torch.no_grad()
@pytest.mark.parametrize("key", ["08", "20"])
def test_eviction_alters_which_router_labels_are_usable(key):
    m = online.build(key)
    rows, gold, _ = online.example(m, n=320)

    def evaluate(page):
        evidence = gold.clone()
        evidence[-1, -1, 0] = page
        return m(*rows, evidence=evidence, seeds=online.SEEDS, segment=64, ck=False)

    old, recent = evaluate(0), evaluate(3)
    # At page boundary 18, a 16-page FIFO can only nominate pages 2..16.
    assert torch.equal(old[0], recent[0])
    assert (float(old[1][-1]) == 0) == (key == "20")
    assert float(recent[1][-1]) > 0
