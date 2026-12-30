"""Evaluate small shapes without using the model-sized storage projection."""

import pytest
import torch

from architecture import Model, lexical
from row_retention import trace as t, worker
from selective_replay import meta


@pytest.mark.parametrize("decoder", t.DECODERS)
def test_one_segment_and_new_prefixes(decoder):
    before = (Model.prepare, Model._segment, Model._ce, lexical.lookup)
    state = torch.random.get_rng_state()
    rows = {}
    for schedule in t.SCHEDULES:
        base = meta.sample(decoder, schedule, size="tiny")
        first = t.sample(decoder, schedule, 1, size="tiny")
        assert all(first[k] == base[k] for k in first.keys() & base.keys())
        repeated = t.sample(decoder, schedule, 4, size="tiny")
        rows[schedule] = repeated
        assert repeated["carry"]["forward"] == [0, 64, 128, 192]
        assert repeated["carry"]["backward"] == [192, 128, 64, 0]
        assert repeated["carry"]["kv_bytes"] == 4 * first["carry"]["kv_bytes"]
        assert repeated["carry"]["raw_bytes"] == 4 * first["carry"]["raw_bytes"]
        assert repeated["carry"]["index_bytes"] == first["carry"]["index_bytes"]
        assert repeated["gradient_elements"] == first["trainable_parameters"]
        for k in (
            "matrix_flops",
            "forward_matrix_flops",
            "backward_matrix_flops",
            "replay_tiles",
            "forward_tiles",
            "nonzero_calls",
            "active_targets",
        ):
            assert repeated[k] == 4 * first[k]
        assert repeated["forward_casts"] == (
            4 * first["forward_casts"] if schedule == "native" else 1
        )
        assert repeated["replay_casts"] == 4 * first["replay_casts"]
    assert (
        rows["native"]["matrix_flops"]
        == rows["cast"]["matrix_flops"]
        > rows["head"]["matrix_flops"]
        > rows["both"]["matrix_flops"]
    )
    assert before == (Model.prepare, Model._segment, Model._ce, lexical.lookup)
    assert torch.equal(state, torch.random.get_rng_state())


def test_contract_rejects_altered_grid():
    assert len(worker.SETTINGS) == len(set(worker.SETTINGS)) == 24
    assert all(n == 1 for d, s, n in worker.SETTINGS[:8])
    for bad in (
        ("other", "native", 1),
        ("ar", "native", True),
        ("ar", "cast", 2),
        ("ar", "body", 4),
    ):
        with pytest.raises(ValueError, match="setting"):
            t.sample(*bad, size="tiny")
    with pytest.raises(ValueError, match="setting"):
        t.sample("ar", "native", 1, size="test")
