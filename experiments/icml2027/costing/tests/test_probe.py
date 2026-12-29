"""No production activations. Compare tiny shapes against real CPU autograd."""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from costing.probe import Case, probe
from costing.report import report


@pytest.mark.parametrize("arm", ("evidence-copy", "flat-ar-copy"))
def test_tiny_bf16_matrix_counts_match_independent_counter(arm):
    spec = Case(arm, "tiny")
    modeled = probe(spec)
    torch.manual_seed(602)
    model = spec.build()
    ids = torch.randint(model.cfg.text_vocab, (4, 128))
    step = torch.ones((4, 4), dtype=torch.long)
    mask = torch.zeros((4, 4, 32), dtype=torch.bool)
    weight = torch.zeros_like(mask, dtype=torch.float32)
    active = 448 if arm == "flat-ar-copy" else 304
    weight.flatten()[:active] = 1
    evidence = torch.full((4, 4, 2), -1, dtype=torch.long)
    with FlopCounterMode(display=False) as counter:
        with torch.autocast("cpu", torch.bfloat16, cache_enabled=False):
            result = model(ids, mask, step, weight, policy=spec.policy, evidence=evidence)
            loss = sum(v.sum() for v in result)
        forward = counter.get_total_flops()
        loss.backward()
    assert modeled["active_targets"] == active
    assert modeled["parameters"] == sum(x.numel() for x in model.parameters())
    assert modeled["forward_matrix_flops"] == forward
    assert modeled["matrix_flops"] == counter.get_total_flops()


def test_replay_exposes_work_and_preserves_target_count():
    kept = probe(Case("evidence-copy", "tiny", (1, 64, 1)))
    recomputed = probe(Case("evidence-copy", "tiny", (1, 64, 0)))
    assert kept["retained_chunks"] == kept["chunks"] == 5
    assert recomputed["retained_chunks"] == 0
    assert kept["forward_matrix_flops"] == recomputed["forward_matrix_flops"]
    assert recomputed["matrix_flops"] > kept["matrix_flops"]
    plain = probe(Case("evidence-copy", "tiny", stream=(64, 4, 4)))
    replay = probe(Case("evidence-copy", "tiny", stream=(64, 4, 2)))
    assert plain["active_targets"] == replay["active_targets"] == 160
    assert plain["matrix_flops"] < replay["matrix_flops"]


@pytest.mark.parametrize("arm", ("window", "dense"))
def test_attention_proxy_has_no_real_storage_or_global_side_effect(arm):
    import controls.attention as attn

    before = (attn.sdpa, attn.banded)
    rng = torch.random.get_rng_state()
    result = probe(Case(arm, "tiny"))
    assert result["synthetic"] and result["attention_proxy"]
    assert result["matrix_flops"] > result["forward_matrix_flops"]
    assert (attn.sdpa, attn.banded) == before
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_probe_refuses_unbounded_cases():
    assert Case("evidence-copy", "1b").policy == (1, 1024, 60)
    for args in (
        dict(arm="legacy", size="1b"),
        dict(arm="legacy", stream=(4096, 1, 1)),
        dict(arm="ar-copy", stream=(65536, 2, 1)),
        dict(arm="dense", stream=(128, 1, 1), policy=(1, 256, 60)),
        dict(arm="ar-copy", stream=(65, 1, 1)),
        dict(arm="dense", stream=(128, 5, 1)),
        dict(arm="dense", policy=(-1, 64, 50)),
    ):
        with pytest.raises(ValueError):
            Case(**args)


def test_public_calibration_and_documented_grid():
    recorded = json.loads((Path(__file__).resolve().parents[1] / "estimates.json").read_text())
    rebuilt = report(reversed(recorded["estimates"]))
    assert recorded["estimates"] == rebuilt["estimates"]
    assert recorded["calibration"] == rebuilt["calibration"]
    assert all(4 < row["residual_gib"] < 6 for row in rebuilt["calibration"]["trials"])
    larger = [r for r in recorded["estimates"] if r["size"] == "1b"]
    assert larger[0]["sampled_peak_gib"] < 70
    assert larger[-1]["before_ce_gib"] > 125
    with pytest.raises(ValueError):
        report(recorded["estimates"][:-1])
