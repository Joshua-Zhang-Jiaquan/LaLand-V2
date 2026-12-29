"""Check symmetry of the diagnostic tied copy head and synthetic intervention."""

import json
from pathlib import Path

import torch

import architecture
from architecture.copy_read import CopyHead, CopyRead
from architecture.tests import distinct_probe, rank_probe


def test_shared_page_symmetry_and_trainability():
    torch.manual_seed(9)
    c = architecture.preset("tiny", copy_dim=64)
    head = CopyHead(c)
    torch.nn.init.normal_(head.relative)
    rank_probe.tie_head(head)
    ids = torch.randint(0, 40, (2, 1, 32))
    keys = torch.randn(2, 1, 32, 64)
    valid = torch.rand(2, 1, 32) > 0.1
    ids[..., 0] = 0
    valid[..., 0] = True
    h = torch.randn(2, 1, 32, c.d_model)
    logits = torch.randn(2, 1, 32, 40)

    def score(shift):
        read = CopyRead(
            ids.roll(shift, -1), keys.roll(shift, -2) + head.source, valid.roll(shift, -1)
        )
        return head.combine(logits, h, read, (slice(None), slice(None), slice(None)))

    a, b = score(0), score(16)
    torch.testing.assert_close(a, b)
    a[..., 0].sum().backward()
    for group in (head.parametrizations.source, head.parametrizations.relative):
        assert group.original.grad.isfinite().all() and group.original.grad.abs().sum() > 0


def test_shift_keeps_all_keys_contiguous_and_answers_intact():
    ids, _, pages = distinct_probe.streams(719)
    shifted = rank_probe.shift_sources(ids, 13).view(len(ids), -1, 32)
    original = ids.view_as(shifted)
    assert torch.equal(shifted[:, :, 16:], original[:, :, 16:])
    assert torch.equal(shifted[:, 6::3], original[:, 6::3])
    for b, t in (pages[..., 0] >= 0).nonzero():
        src = pages[b, t, 0] // 2
        pair = torch.cat([original[b, t - 1, -8:], original[b, t, :4]])
        assert any(torch.equal(shifted[b, src, j : j + 12], pair) for j in range(1, 5))


def test_counts_include_negatives_and_reproduce_frozen_untied_reference():
    path = Path(__file__).resolve().parents[1] / "evidence"
    base = json.loads((path / "distinct_probe.json").read_text())
    for name in ("untied", "tied"):
        result = json.loads((path / f"rank_{name}.json").read_text())
        if name == "untied":
            assert result["training"]["records"] == base["records"]
        for task in ("same_layout", "source_shifted"):
            scores = result[task]
            for values in scores.values():
                assert values["hit_first"] + values["hit_second"] <= 1.0
                assert values["exact_first_rank"] + values["exact_second_rank"] <= values["exact"]
            if task == "source_shifted":
                assert scores["boundary"]["hit_first"] == 1.0
                assert all(m["exact"] == 0 for m in scores.values())
