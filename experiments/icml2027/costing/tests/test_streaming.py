"""The projected schedules must preserve objective terms and all gradients."""

from dataclasses import replace

import pytest
import torch

import architecture as a
from costing.probe import Case
from costing.streaming import estimate, projected_forward


@pytest.mark.parametrize("arm", ["evidence-copy", "flat-ar-copy", "indexed-loop"])
@pytest.mark.parametrize("mode", ["whole", "segment"])
@pytest.mark.parametrize("bf16", [False, True])
def test_projected_gradients(arm, mode, bf16):
    torch.manual_seed(319)
    net = Case(arm, "tiny").build()
    net.cfg = replace(net.cfg, ce_chunk=32)
    ids = torch.randint(net.cfg.text_vocab, (2, 224))
    answers = torch.zeros_like(ids, dtype=torch.bool)
    answers[1, 192:196] = True
    inputs = ids, *a.corruption(ids, answers, 21, decoder=net.cfg.decoder)
    evidence = torch.full((2, 7, 2), -1, dtype=torch.long)
    evidence[1, -1] = torch.tensor([0, 1])
    segment, group = (224, 1) if mode == "whole" else (64, 4)
    opts = dict(segment=segment, group=group, evidence=evidence)

    def run(proposed):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cpu", torch.bfloat16, enabled=bf16, cache_enabled=False):
            if proposed:
                out = projected_forward(
                    net,
                    inputs,
                    opts,
                    mode,
                    keep=int(mode == "whole"),
                    chunk=32,
                    limit=int(mode == "whole"),
                )
            else:
                out = net(*inputs, **opts)
            loss = 0.99 * out[0][0] / 224 + 0.01 * out[0][1] / 4 + 0.05 * out[1].mean()
        loss.backward()
        return [x.detach() for x in out] + [
            p.grad.clone() for p in net.parameters() if p.requires_grad
        ]

    old = run(False)
    new = run(True)
    for index, (current, reference) in enumerate(zip(new, old, strict=True)):
        if index < 4:
            torch.testing.assert_close(current, reference, rtol=0, atol=0)
        else:
            torch.testing.assert_close(current, reference, rtol=2e-7, atol=1e-10)


def test_replay_constraints_and_tiny_savings():
    row = Case("evidence-copy", "tiny", stream=(128, 1, 1))
    base = estimate(row)
    assert base["original_default_ce_and_replay"]
    for style in ("whole", "segment"):
        proposal = estimate(row, style)
        assert not proposal["original_default_ce_and_replay"]
        assert proposal["matrix_flops"] < base["matrix_flops"]
    with pytest.raises(ValueError, match="memory pressure"):
        estimate(row, "segment", limit=1)
    with pytest.raises(ValueError, match="one segment"):
        estimate(Case("evidence-copy", "tiny", stream=(64, 2, 2)), "whole")
    with pytest.raises(ValueError, match="no conditional"):
        estimate(row, "current", keep=1)


def test_documented_streamed_grid():
    import json
    from pathlib import Path
    from costing.streaming import sweep

    path = Path(__file__).resolve().parents[1] / "streaming.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for row, (case, mode, _, _) in zip(rows, sweep(), strict=True):
        assert row["size"] == case.size and row["mode"] == mode
        assert row["stream"] == list(case.stream) and row["stream_ce"] == case.stream_ce
        assert row["matrix_per_position"] == row["matrix_flops"] / row["positions"]
    for size in ("200m", "1b"):
        work = {r["mode"]: r["matrix_per_position"] for r in rows if r["size"] == size}
        assert work["whole"] < work["segment"] < work["current"]
