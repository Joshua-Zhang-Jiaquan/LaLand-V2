"""CPU equivalence with the pinned scorers, using generated IDs only."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from architecture import build_model, preset, routing
from content_reader import FrozenReader, panel
from evaluation import development as dev, lexical as audit


def fixture(method):
    torch.manual_seed(13)
    c = preset(
        "tiny",
        copy_dim=64,
        retrieval=method,
        supervision="none" if method == "lexical" else "evidence",
    )
    return (
        build_model(c).eval(),
        FrozenReader(),
        np.random.default_rng(83).integers(96, size=1024, dtype="<u4"),
    )


@pytest.mark.parametrize("method", tuple(audit.BUDGET))
@torch.inference_mode()
def test_one_live_bank_and_paired_generation_reproduce_original_controls(method):
    m, r, x = fixture(method)
    annotations = [
        dict(answer=(640, 644), evidence=[0, 128]),
        dict(answer=(864, 868), evidence=[128, 256]),
    ]
    with (
        patch.object(routing, "select", wraps=routing.select) as count,
        patch.object(r, "forward", wraps=r.forward) as read,
    ):
        records = panel.score_document(m, r, x, annotations, "update", 210000)
    assert count.call_count == read.call_count == 2
    expected = audit.score_document(m, x, annotations, "update", 210000, head_off=True)
    for (original, new), call in zip(
        zip(expected, records, strict=True), read.call_args_list, strict=True
    ):
        assert all(new[k] == v for k, v in original.items())
        assert len(call.args) == 3 and not call.kwargs
        assert [tuple(t.shape) for t in call.args] == [(1, 1, 16), (1, 1, 2, 16), (1, 1, 2, 16)]
    altered = x.copy()
    altered[640:] = (x[640:] + 3) % 96
    with patch.object(r, "forward", wraps=r.forward) as read2:
        panel.score_document(m, r, altered, annotations[:1], "update", 210000)
    assert all(
        torch.equal(a, b)
        for a, b in zip(read.call_args_list[0].args, read2.call_args.args, strict=True)
    )


@torch.inference_mode()
def test_source_and_query_shifts_and_removed_control_reproduce_primary():
    m, r, x = fixture("lexical")
    identity, inputs, labels = panel.inputs(x, 0, 3, n=1024)
    assert np.array_equal(inputs[0][:-16], inputs[-1][:-16])
    assert np.array_equal(inputs[0][-16:], np.roll(inputs[-1][-16:], 1))
    assert np.array_equal(labels[0], labels[-1])
    with patch.object(routing, "select", wraps=routing.select) as count:
        values = panel.binding(m, r, x, 0, 3, n=1024)
        assert count.call_count == len(panel.CONDITIONS)
    scores = values["scores"]
    reference = dev.retrieval_row(m, x, 1024, 0, 3)
    assert identity["source"] == reference["source"]
    assert scores["original"]["learned"]["first_nll"] == pytest.approx(reference["nll"])
    assert scores["original"]["learned"]["exact"] == reference["exact"]
    for name in ("removed", "latest", "unrelated"):
        assert scores[name]["learned"]["exact"] == reference[name]
    assert scores["latest"]["learned"]["stale"] == reference["stale"]


@pytest.mark.parametrize("bf16", [False, True])
@torch.inference_mode()
def test_all_causal_slots_include_inactive_outputs_and_match_pinned_language(bf16):
    m, r, x = fixture("indexed")
    seq = torch.as_tensor(np.stack((x, x[::-1])).astype("int64"))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        with patch.object(routing, "select", wraps=routing.select) as count:
            actual = panel.suffix(m, r, seq)
            assert count.call_count == 1
        expected = dev.score_suffix(m, seq, head_off=True)
    for x, y in zip(actual, expected, strict=True):
        assert x["untrained"]["tokens"] == 224 and x["untrained"]["active"] == 0
        assert x["trained"]["tokens"] == 32
        assert x["untrained"]["learned"] == x["untrained"]["frozen"]
        for mode, prefix in (("learned", ""), ("learned_head_off", "head_off_")):
            for k in ("nll", "accuracy", "masked"):
                assert x["all"][mode][k] == pytest.approx(y[prefix + k], abs=2e-6)
