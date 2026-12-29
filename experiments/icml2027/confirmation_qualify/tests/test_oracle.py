"""CPU checks of the independent scalar oracle and actual synthetic input bindings."""

import pytest
import torch
from confirmation_schedule import latent
from confirmation_qualify import oracle, fixtures as f, protocol as p


def test_counter_products_use_an_independent_scalar_reference():
    oracle.guard()
    assert oracle.KEY == latent.TRAINING_KEY
    for key in (0, oracle.KEY, 2**64 - 1):
        for row in (0, 42, 2**32 - 1):
            for offset in (0, 1234567, 2**32 - p.GROUPS):
                got = latent.words([row], offset, p.GROUPS, "cpu", key=key).flatten().tolist()
                want = [
                    v for i in range(offset, offset + p.GROUPS) for v in oracle.block(row, i, key)
                ]
                assert got == want


@pytest.mark.parametrize("step", [128, 8834, 10882, 11394, 11650, 11778])
def test_production_sized_addresses_only_no_long_forward(step):
    expected = oracle.expected(43, step, 5)
    result = f.placement(43, step, 5, torch.device("cpu"))
    assert expected == result["observed"]
    assert (
        result["paired"] and result["regenerated"] and result["chunk_equal"] and result["finite"]
    )
    assert result["normal_error"] <= p.ABS_NOISE
    assert expected["offset"] + p.GROUPS == expected["width"] * p.BLOCK_DIM // 4
    assert expected["physical"] == [oracle.rows(43, step)[3][j] for j in expected["slots"]]


def test_each_rank_has_distinct_mask_and_subsequence_keys():
    vectors = [f.placement(42, 128, i, torch.device("cpu")) for i in range(8)]
    assert len({v["mask_sha256"] for v in vectors}) == 8
    for k in ("slots", "mask_keys", "latent_keys", "physical"):
        assert len({v for row in vectors for v in row["observed"][k]}) == 32
