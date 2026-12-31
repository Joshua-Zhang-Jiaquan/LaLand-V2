from copy import deepcopy
import json

import numpy as np
import pytest

from scope_mix.report import compute, same_inputs, count_work


def sample(stage):
    s = (10882, 11394)[stage]
    rng = np.random.default_rng(31 + stage)
    payload = rng.uniform(0.1, 4.0, size=(36, 2, 2, 4, 8, 32))
    masks = np.random.default_rng(41).integers(2, size=(36, 2, 2, 8)).astype(bool)
    masks[3] = False
    masks[0] = False
    masks[0, 1, 1, 2] = True
    payload[:, :, :, 1][~masks] = payload[:, :, :, 0][~masks]
    short = rng.uniform(0.5, 3.8, size=(36, 2, 8, 32))
    h = dict(
        step=s,
        checkpoint=s,
        profile=s,
        seed=42,
        gate_chains={"F2": list(range(stage + 3))},
    )
    archive = dict(
        binding=dict(
            native=h,
            source=s,
            source_receipt=s,
            design="D",
            version="id",
            implementation="stable",
            ordered="routes",
        ),
        receipt=s,
        histories=144,
        mutations=8,
        dense_positions=256,
        decoder_calls=144,
        vocabulary_tiles=576,
        projected=36864,
        native_terms=73728,
    )
    return archive, (payload, short, masks)


def test_replays_current_and_change():
    a, b = sample(0), sample(1)
    early = compute([a])
    both = compute([a, b])
    assert both["endpoints"][0] == early["endpoints"][0]
    assert early["results"]["current"] == both["results"]["previous"]
    assert both["results"]["change"]["transitions"]["original"]["current_only"] == 0
    assert both["endpoints"][1]["check"]["verified_estimates"] == 18
    json.dumps(both, allow_nan=False)
    with pytest.raises(ValueError):
        compute([b, a])


def test_rejects_unmatched_trajectory():
    a, b = sample(0)[0], sample(1)[0]
    same_inputs(a, b)
    for k in ("ordered", "design", "implementation", "version"):
        damaged = deepcopy(b)
        damaged["binding"][k] = "X"
        with pytest.raises(ValueError):
            same_inputs(a, damaged)
    b["binding"]["native"]["gate_chains"]["F2"][0] = -1
    with pytest.raises(ValueError):
        same_inputs(a, b)


def test_pricing_counts_whole_eight_block_gathers():
    record, (_, _, masks) = sample(0)
    cost = count_work(record, masks)
    assert cost["controls"]["distinct_pair_audits"] == 1
    assert cost["main"]["changed_blocks"] == int(masks.sum())
    assert cost["main"]["alternate_blocks_computed"] > cost["main"]["changed_blocks"]
    assert cost["total"] == dict(denoise=160, tiles=664, vocabulary_rows=42496)
    with pytest.raises(ValueError):
        count_work({**record, "vocabulary_tiles": 144}, masks)
