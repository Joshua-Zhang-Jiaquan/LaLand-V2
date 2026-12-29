"""Constructed documents and mass reductions only."""

import numpy as np
import pytest
import torch

from chain_dev import mix, language
from chain_pointer.reader import read_prefix


def test_prefix_slots_exclude_current_block_and_future():
    doc = np.random.default_rng(12).integers(0, 128, size=4096)
    base, lexical = mix.language_pairs(doc)
    for j in (0, 3, 7):
        cut = len(doc) - 256 + 32 * j
        changed = doc.copy()
        changed[cut:] = 15
        others, route = mix.language_pairs(changed)
        assert lexical[:j + 1] == route[:j + 1]
        for a, b in zip(base[:j + 1], others[:j + 1], strict=True):
            for ref, got in zip(a, b, strict=True):
                np.testing.assert_array_equal(ref, got)
        one = mix.collect([base[j]])
        true = read_prefix(torch.as_tensor(doc[None, :cut]), one.positions)
        assert torch.equal(one.visible, true.visible)
        assert torch.equal(one.tokens, true.tokens)


def test_decomposition_and_clipping():
    ids = torch.tensor([[1, 1, -1, 3]])
    weights = torch.tensor([[[.2, .2, 0, .1], [0, .5, 0, .3], [0, 0, 0, 0]]], dtype=torch.double)
    mass = mix.Mass(ids, weights)
    gold = torch.tensor([[1, 4, 3]])
    base = torch.tensor([[.01, .20, .33]], dtype=torch.double)
    stats = language.contributions(mass, gold, -base.log(), torch.tensor([[1, 1, -1]]))
    expected = torch.tensor([[.75 * .01 + .2, .6 * .20, .33]], dtype=torch.double)
    torch.testing.assert_close(stats["delta"], base.log() - expected.log())
    torch.testing.assert_close(stats["delta"], stats["miss_penalty"] + stats["supported_delta"])
    assert stats["wrong_top"].sum() == stats["correct_top"].sum() == 1
    assert stats["address_supported"].sum() == 1


def test_underflow_and_fallback_have_finite_deltas():
    dist = mix.Mass(torch.tensor([[0, 4]]), torch.tensor([[[.5, .5], [0., 0.]]]).double())
    delta = dist.nll_delta(torch.tensor([[4, 4]]), torch.tensor([[9999., 9999.]]))
    assert delta.isfinite().all() and delta[0, 0] < -9900 and delta[0, 1] == 0
    with pytest.raises(ValueError):
        dist.matched(torch.tensor([[-1, 0]]))


def test_same_resample_used_for_both_contexts():
    values = {k: 0 for k in ("miss_penalty", "mass", "native_active", "touched", "use_both",
                              "correct_top", "wrong_top", "address_supported")}
    rows = [{"delta": i, "supported_delta": i, **values} for i in range(256)]
    result = language.summarize({"4096": rows, "16384": rows})
    assert result["additional_change_16k_minus_4k"]["interval95"] == [0., 0.]
    assert result["4096"]["equal_domain"]["mean"] == 127.5 / 256
