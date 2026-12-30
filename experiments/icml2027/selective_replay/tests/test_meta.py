"""Synthetic shape checks for selective replay with the native lexical and copy paths."""

import json

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from architecture import Model, lexical
from selective_replay import meta


@pytest.mark.parametrize("decoder,tiles", [("diffusion", [13, 13, 6]), ("ar", [13] * 4 + [12])])
def test_tiny_segment_grid(decoder, tiles):
    before = (Model.prepare, Model._segment, Model._ce, lexical.lookup, lexical._require)
    rng = torch.random.get_rng_state()
    rows = {name: meta.sample(decoder, name, size="tiny") for name in meta.SCHEDULES}
    assert before == (Model.prepare, Model._segment, Model._ce, lexical.lookup, lexical._require)
    assert torch.equal(rng, torch.random.get_rng_state())
    retained = {
        "native": (0, 0),
        "cast": (0, 0),
        "ce2": (0, 2),
        "layer1": (1, 0),
        "local": (1, 2),
        "head": (0, len(tiles)),
        "body": (4, 0),
        "both": (4, len(tiles)),
    }
    assert rows.keys() == retained.keys()
    for name, row in rows.items():
        assert json.loads(json.dumps(row, allow_nan=False)) == row
        assert (row["size"], row["decoder"], row["schedule"]) == ("tiny", decoder, name)
        assert row["synthetic"] and not row["outer_checkpoint"]
        assert row["positions"] == row["segment"] == 64
        assert row["group"] == 16 and row["stream_ce"] == 13
        assert row["active_targets"] == sum(tiles)
        assert row["forward_projection_tiles"] == tiles
        assert row["chunks"] == len(tiles)
        assert (row["planned_retained_layers"], row["planned_retained_chunks"]) == retained[name]
        assert row["nonzero_calls"] >= 2 and row["replay_projection_tiles"]
        assert row["forward_casts"] == (len(tiles) if name == "native" else 1)
        assert (row["replay_casts"] > 0) == (name == "native")
        for key in (
            "matrix_flops",
            "forward_matrix_flops",
            "forward_peak_bytes",
            "sampled_peak_bytes",
        ):
            assert type(row[key]) is int and row[key] > 0
        assert row["gradient_bucket_and_moments_bytes"] == 12 * row["trainable_parameters"]
        assert row["initial_bytes"] == 4 * row["parameters"] + 12 * row["trainable_parameters"]
        assert row["sampled_peak_bytes"] >= row["forward_peak_bytes"] >= row["initial_bytes"]
        assert row["dispatch_events"] > row["storage_samples"] >= 2
        assert row["forward_matrix_flops"] == rows["native"]["forward_matrix_flops"]
        assert row["matrix_flops"] == row["forward_matrix_flops"] + row["backward_matrix_flops"]
        assert row["backward_matrix_flops"] > 0

    # Each removed inner CE replay saves one D -> E and one E -> V product
    # for its actual targets, including the partial last tile. Segment replay remains.
    work = {name: row["matrix_flops"] for name, row in rows.items()}
    per_target = 2 * (32 * 16 + 16 * 96)
    assert work["native"] == work["cast"] > work["layer1"] > work["body"]
    assert work["cast"] - work["ce2"] == work["layer1"] - work["local"] == 26 * per_target
    assert work["cast"] - work["head"] == work["body"] - work["both"] == sum(tiles) * per_target


def test_predicates_accept_only_known_scalar_fake_bools():
    message = "lexical queries must be aligned to the segment start"
    with pytest.raises(ValueError, match="predicate"):
        meta._predicate(torch.tensor(True), message)
    with FakeTensorMode(allow_fallback_kernels=False):
        scalar = torch.ones((), dtype=torch.bool)
        meta._predicate(scalar, message)
        with pytest.raises(ValueError, match="predicate"):
            meta._predicate(scalar, "unknown check")
        for other in (scalar.long(), scalar.reshape(1)):
            with pytest.raises(ValueError, match="predicate"):
                meta._predicate(other, message)
        with pytest.raises(ValueError, match="fresh segment"):
            meta._fresh(
                torch.empty((1, 3, 16), dtype=torch.int32),
                torch.arange(2),
                0,
                None,
                None,
                1,
                skip=False,
                diagnostics=None,
                text_vocab=96,
            )


def test_reject_out_of_scope_metadata_cases():
    for args in (
        ("ar", "native", "200m"),
        ("unknown", "both", "tiny"),
        ("ar", "other", "tiny"),
        ("ar", ["native"], "tiny"),
    ):
        decoder, schedule, size = args
        with pytest.raises(ValueError, match="unknown"):
            meta.sample(decoder, schedule, size=size)
