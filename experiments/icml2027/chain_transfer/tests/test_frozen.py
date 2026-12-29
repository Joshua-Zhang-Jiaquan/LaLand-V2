"""All fixtures are artificial. No finalized corpus is needed for these tests."""

from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch

from chain_pointer.reader import read_prefix
from chain_pointer.receipts import fingerprint, STATE
from chain_transfer import training as t


def fixture():
    route = SimpleNamespace(lexical=(2, 1), protected=(2, 0))
    ids = np.arange(96, dtype=np.uint32)
    inputs = {name: t.take(ids, pair) for name, pair in t.positions(route, (0, 2)).items()}
    return (inputs, np.array([32, 33, 34, -2]), "related", True, (0, 2))


@pytest.mark.parametrize("pair", [(2, 0), (2, -1), (1, 4)])
def test_materialize_only_the_fenced_prefix(pair):
    sequence = np.arange(96, dtype=np.uint32)
    got = t.take(sequence, pair)
    expected = read_prefix(torch.as_tensor(sequence.astype(np.int64))[None], torch.tensor([pair]))
    for field, other in zip(got, expected, strict=True):
        np.testing.assert_array_equal(field, other.numpy()[0])


@pytest.mark.parametrize("pair", [(1, 1), (1, 5), (1, 7), (1, -3), (-1, 4)])
def test_forbidden_page_ids(pair):
    with pytest.raises(ValueError):
        t.take(np.arange(96), pair)


def test_predictions_independent_of_gold_width_or_task():
    row = fixture()
    other = (row[0], np.array([5, 2, 3, 8]), "span", False, (3,))
    net = t.synthetic_reader()
    combined = t.predict(net, [row, other])
    assert fingerprint(net) == STATE
    for name in combined:
        np.testing.assert_array_equal(combined[name][0], combined[name][1])


def test_metrics_exclude_padding_and_track_losses():
    row = fixture()
    outputs = {key: np.array([32, 33, 34, 35]) for key, _, _ in t.RECIPES}
    outputs["lexical"][1] = -1
    q = t.stats(row, outputs)
    assert q["protected_tokens_correct"] == q["labels"] == 3
    assert q["lexical_complete"] == 0 and q["protected_complete"] == 1
    assert q["gain_vs_lexical"] == 1 and q["lexical_fallback_tokens"] == 1
    outputs["lexical"][1] = 33
    outputs["protected"][0] = 10
    assert t.stats(row, outputs)["loss_vs_lexical"] == 1
    outputs["first_only"][0] = 32
    invalid = deepcopy(row)
    invalid[0]["first"][1][:] = 0
    with pytest.raises(ValueError):
        t.stats(invalid, outputs)


def test_refuses_unapproved_input_roots(tmp_path):
    with pytest.raises(ValueError):
        t.run(tmp_path)
