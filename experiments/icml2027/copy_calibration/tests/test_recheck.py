from collections import Counter
import numpy as np
import pytest
import torch

from chain_pointer.reader import Pair, Prediction
from copy_calibration import recheck as r


def test_one_lane_per_distinct_id():
    ids = torch.tensor([[9, 9, 5, -1], [3, 7, 3, 7]])
    mass = torch.zeros((2, 4, 4))
    mass[:, 0] = torch.tensor([0.25, 0.25, 0.25, 0.0])
    mass[:, 1] = torch.tensor([0.45, 0.0, 0.45, 0.0])
    mass[:, 2] = torch.tensor([0.5, 0.0, 0.0, 0.0])
    assert r.replay_top(mass, ids).tolist() == [[9, -1, -1, -1], [3, 3, -1, -1]]


def test_roundoff_sensitivity_can_affect_acceptance():
    ids = torch.zeros(1, 2, 16, dtype=torch.int64)
    p = Pair(torch.zeros((1, 16), dtype=torch.long), ids, torch.tensor([[3, 1]]))
    x = np.zeros((1, 16), dtype=np.int64)
    weights = [1] + [0] * 16
    addr = torch.zeros((1, 32, 32))
    addr[0, :4, 0] = 0.75
    addr[0, 0, 0] = 0.5
    addr[0, 0, 1] = 2**-27
    # In FP32 the first proposal ties the fallback. The same inputs differ in FP64.
    stats = Counter(max_deficit=0.0)
    top, current, other = r.reduce(p, Prediction(addr), x, weights, 0, stats)
    assert top.tolist() == [[-1, 0, 0, 0]] and current == [None] and other == [1]
    assert (
        stats["changed_slots"]
        == stats["changed_proposals"]
        == stats["changed_completeness"]
        == stats["changed_gate"]
        == 1
    )
    assert stats["max_deficit"] == 2**-26
    assert stats["changed_accepted_ids"] == 0


def test_reject_unexplained_id_disagreement():
    with pytest.raises(ValueError, match="summation"):
        r.rounding_gap([0.7, 0.3], [1, 2], 2, 1)
    with pytest.raises(ValueError, match="reference"):
        r.rounding_gap([0.7, 0.3], [1, 2], 1, 2)


def test_rank_is_document_based():
    a = [None] * (3072 * 16)
    a[:8] = [15] * 8
    a[8] = 10
    a[16] = 8
    a[31] = 9
    a[32] = 7
    assert sorted(r.document_maxima(a), reverse=True)[:4] == [15, 9, 7, -1]
    z = r.summarize(a, 7)
    assert z["active_documents"] == 2
    assert z["by_length"]["4096"]["active_blocks"] == 9
    assert z["by_length"]["16384"]["active_blocks"] == 2
    with pytest.raises(ValueError):
        r.document_maxima(a[:-1])
