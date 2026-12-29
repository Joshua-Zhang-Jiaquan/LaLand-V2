from pathlib import Path
import numpy as np
import pytest
import torch

from chain_pointer.reader import Pair
from chain_transfer import audit, selector, gated_training


def test_start_and_end_implementations_agree():
    rng = np.random.default_rng(45)
    for choices in (1, 4, 300):
        x = torch.from_numpy(rng.integers(choices, size=(20, 3, 16)))
        x[:3, 2] = -1
        pos = torch.from_numpy(rng.integers(50, size=(20, 2)))
        pos[:3, 1] = -1
        pair = Pair(x[:, 0], x[:, 1:], pos)
        np.testing.assert_array_equal(audit.independent_features(pair), selector.features(pair))


def test_mass_coalescing_and_ambiguous_fallback():
    ids = np.array([[1, 3, 3, 5, -1]])
    dist = np.array([[[.3, .2, .25, 0, 0], [.5, .25, .25, 0, 0], [0, 0, .5, 0, 0]]])
    np.testing.assert_array_equal(audit.winners(dist, ids), [[3, -1, -1]])
    dist[0, 0, -1] = .01
    with pytest.raises(ValueError):
        audit.winners(dist, ids)


def test_artifacts_bound_to_code_and_training_only():
    import json
    inventory = Path(audit.__file__).parent / "evidence"
    path = inventory / "gated-training.json"
    data = json.loads(path.read_bytes())
    assert data["sources"] == gated_training.code()
    assert data["selector_sha256"] == audit.ARTIFACT
    assert data["generation"] is False and data["split"] == "training"
    assert gated_training.hash_file(path) == audit.REFERENCE
    receipt = json.loads((inventory / "audit.json").read_bytes())
    assert receipt["reference"] == audit.REFERENCE
    assert receipt["evaluator"] == gated_training.hash_file(audit.__file__)
    for key, value in receipt["totals"].items():
        tasks = data["training_only"]["additional"]["all_queries"]
        assert value == sum(task[key] for task in tasks.values())


def test_refuse_unverified_selector(tmp_path):
    path = tmp_path / "gate.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        audit.read_weights(path)
