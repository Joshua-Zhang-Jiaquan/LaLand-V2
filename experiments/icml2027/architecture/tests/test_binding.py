"""Synthetic checks for training-only diagnostics. No corpus reads."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from architecture.tests import distinct_probe, linked_audit


def test_distinct_training_fixture_respects_causal_boundaries():
    x, active, evidence = distinct_probe.streams(190)
    assert x.shape == (8, 512)
    assert active.sum() == 8 * 4 * 4
    for i in range(len(x)):
        used = set()
        for t in (6, 9, 12, 15):
            p = int(evidence[i, t, 0])
            start = t * 32
            assert p not in used and p * 16 + 16 <= start - 64
            used.add(p)
            key = x[i, start - 8 : start]
            answer = x[i, start : start + 4]
            assert len(set(key.tolist())) == 8 and len(set(answer.tolist())) == 4
            assert torch.equal(x[i, p * 16 : p * 16 + 8], key)
            assert torch.equal(x[i, p * 16 + 8 : p * 16 + 12], answer)
            assert (x[i, :start].unfold(0, 4, 1) == answer).all(-1).sum() == 1
            assert active[i, start : start + 4].all() and evidence[i, t, 1] == -1
    # Evaluation rows are freshly drawn and disjoint by seed.
    assert not torch.equal(x, distinct_probe.streams(900000)[0])


def test_visible_prefix_probe_tie_handling_and_checksum_guard(tmp_path):
    assert linked_audit.expected_hit(np.array([3, 3, 3, 4]), 1, 2) == pytest.approx(1 / 3)
    x = np.zeros(544, dtype=np.int64)
    x[128:136] = np.arange(1, 9)
    x[504:512] = x[128:136]
    baseline = linked_audit.probe_prefix(x, 512, 128)
    x[512:] = 7
    assert linked_audit.probe_prefix(x, 512, 128) == baseline
    assert baseline["ending_8_page_top2"] == 1
    p = tmp_path / "synthetic"
    p.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="unexpected training release"):
        linked_audit.verify(p, "0" * 64)


def test_aggregate_evidence_preserves_failed_conditions():
    path = Path(__file__).resolve().parents[1] / "evidence"
    training = json.loads((path / "linked_training.json").read_text())
    assert set(training) == set(linked_audit.RELEASES)
    assert sum(x["tasks"]["span"]["examples"] for x in training.values()) == 19744
    run = json.loads((path / "distinct_probe.json").read_text())
    assert run["rows"] == 128 and run["positions"] == 400 * 8 * 512
    final = run["records"][-1]
    assert final["page_hit"] == final["first_page"] + final["second_page"]
    assert final["reads"]["correct_second"]["exact"] == 1 / 128
    for key in ("head_off", "correct_head_off", "wrong", "correct_shuffled"):
        assert final["reads"][key]["exact"] == 0
