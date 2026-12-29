"""Synthetic CPU shape, causal, replay and control checks."""

from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch

import architecture
import controls
from training import execution
from training.config import Recipe
from training.objective import placements
from long_training import contract as c, policy
from long_training.evidence import dense_counts

WHOLE = dict(mode="whole", chunk=1024, keep=8, limit_gib=60)
PIECE = dict(mode="segment", segment=4096, chunk=512)
LEX = dict(retrieval="lexical", supervision="none", copy_dim=64)
INDEX = dict(
    retrieval="indexed",
    memory="gated",
    copy_dim=64,
    decoder="ar",
    hierarchy=False,
    supervision="evidence",
    refinement="deterministic",
    rounds=2,
    location="persistent",
)
BASE = Recipe(id="source", steps=c.BASE, model="research", architecture=LEX)


def test_fixed_schedule_and_two_rows_per_rank():
    c.schedule_guard()
    assert c.TOKENS[c.BASE] - c.TOKENS[c.BASE - 1] == 15936 * 16
    assert c.TOKENS[c.PROFILE] == 4757120000 and c.TOKENS[c.LAST] == 6778774528
    rows = [{"answers": [[96, 100]] if i % 4 == 1 else []} for i in range(16)]
    assert all(placements(rows, r, 8, False) == [[r], [r + 8]] for r in range(8))
    with torch.device("meta"):
        original = BASE.build()
        extended = policy.build(BASE, policy.schedule(BASE, WHOLE))
    assert original.state_dict().keys() == extended.state_dict().keys()
    assert asdict(extended.cfg) == asdict(original.cfg)
    assert "long_execution" not in BASE.fixed()
    assert set(extended._schedules) == {65536}


@pytest.mark.parametrize(
    ("recipe", "spec"),
    [
        (BASE, dict(WHOLE, limit_gib=65)),
        (BASE, dict(WHOLE, keep=True)),
        (BASE, dict(PIECE, chunk=32)),
        (BASE, dict(PIECE, segment=65536)),
        (BASE, dict(PIECE, limit_gib=1)),
        (replace(BASE, architecture=INDEX), dict(PIECE, segment=16384)),
        (replace(BASE, architecture=dict(INDEX, size="1b")), PIECE),
        (replace(BASE, architecture=dict(LEX, size="1b")), WHOLE),
        (replace(BASE, stream={"65536": [4096, 16]}), WHOLE),
        (replace(BASE, stream={"65536": [65536, 16]}), {"mode": "stream"}),
        (replace(BASE, model="controls", architecture=dict(family="dense")), WHOLE),
        (BASE, dict(mode="sparse")),
        (BASE, dict(WHOLE, width=131072)),
    ],
)
def test_reject_ambiguity_and_unsafe_retention(recipe, spec):
    with pytest.raises(ValueError):
        policy.schedule(recipe, spec)


@pytest.mark.parametrize("spec", [WHOLE, PIECE])
def test_65536_shape_frontier_without_payload(spec):
    plan = policy.schedule(BASE, spec)
    n = policy.WIDTH
    cfg = architecture.preset("tiny", **LEX, max_seq=65536)
    calls = []

    def piece(ids, m, t, w, carry, start, ck, labels, teacher, seeds, p):
        assert (carry or 0) == start
        assert t.shape == (1, plan.segment // 32) and m.shape == w.shape == (
            1,
            plan.segment // 32,
            32,
        )
        assert labels.shape == (1, plan.segment // 32, 2)
        assert ids.shape == (1, plan.segment) and seeds == [793]
        assert teacher is None and ck == (plan.mode == "whole")
        calls.append((start, p))
        return torch.zeros((7, 1), device="meta"), start + ids.size(1)

    with torch.device("meta"):
        net = policy.ScheduledModel(cfg, {n: plan})
        ids = torch.empty((1, n), dtype=torch.long)
        mask = torch.zeros((1, n // 32, 32), dtype=torch.bool)
        levels = torch.ones((1, n // 32), dtype=torch.long)
        labels = torch.empty((1, n // 32, 2), dtype=torch.long)
        with (
            patch.object(net, "_segment", piece),
            patch.object(policy, "stream_checkpoint", lambda f, *args: f(*args)),
        ):
            z = net(ids, mask, levels, mask.float(), evidence=labels, seeds=[793])
    assert len(z) == 4 and [a for a, _ in calls] == list(range(0, n, plan.segment))
    assert all(p == (plan.keep, plan.chunk, plan.limit_gib) for _, p in calls)


@pytest.mark.parametrize(
    "cfg",
    [
        LEX,
        INDEX,
        dict(
            retrieval="indexed",
            supervision="none",
            refinement="diffusion",
            rounds=2,
            teacher_dim=16,
        ),
    ],
)
@pytest.mark.parametrize("mode", ["segment", "whole"])
@pytest.mark.parametrize("bf16", [False, True])
def test_loss_mask_and_all_gradients(cfg, mode, bf16):
    n = 256
    plan = (
        policy.Schedule("whole", n, 32, 1, 1)
        if mode == "whole"
        else policy.Schedule("segment", 64, 32)
    )
    conf = architecture.preset("tiny", **cfg, ce_chunk=32)
    torch.manual_seed(23)
    ref = architecture.build_model(conf)
    model = policy.ScheduledModel(conf, {n: plan})
    model.load_state_dict(ref.state_dict())
    ids = torch.randint(conf.text_vocab, (1, n))
    opts = dict(seeds=[405])
    if conf.refinement == "diffusion":
        opts["teacher"] = torch.randn(1, n, 16, requires_grad=True)
    for linked in (False, True):
        ans = torch.zeros_like(ids, dtype=torch.bool)
        if linked:
            ans[:, 96:100] = True
            ans[:, 192:196] = True
        if conf.supervision == "evidence":
            labels = torch.full((1, 8, 2), -1, dtype=torch.long)
            if linked:
                labels[0, 3] = torch.tensor([0, 1])
                labels[0, 6] = torch.tensor([0, 7])
            opts["evidence"] = labels
        x = (ids, *architecture.corruption(ids, ans, 405, decoder=conf.decoder))
        prior = tuple(v.clone() for v in x)

        def run(m):
            with torch.autocast("cpu", torch.bfloat16, enabled=bf16, cache_enabled=False):
                output = m(*x, **opts, segment=plan.segment)
                loss = (
                    output[0].sum() * (0.05 / 8 if linked else 0.95 / n)
                    + 0.025 * output[1].sum()
                    + 0.005 * output[3].sum()
                )
            loss.backward()
            return output

        expected = run(ref)
        actual = run(model)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(prior, x, rtol=0, atol=0)

        def gradients(m):
            return [p.grad for p in m.parameters() if p.requires_grad]

        assert all(g is not None and torch.isfinite(g).all() for g in gradients(model))
        torch.testing.assert_close(gradients(ref), gradients(model), rtol=2e-6, atol=1e-9)
        if "teacher" in opts:
            assert opts["teacher"].grad is None


def test_scoped_dense_constructor_restore_and_exact_derivatives():
    torch.manual_seed(409)
    cfg = controls.preset("tiny", family="dense")
    m = controls.build_model(cfg)
    ids = torch.randint(cfg.text_vocab, (1, 128))
    x = (ids, *controls.corruption(ids, torch.zeros_like(ids, dtype=torch.bool), 405))

    def pair(t):
        with execution.section(t, "forward"):
            z = m(*x, segment=64)
        with execution.section(t, "backward"):
            g = torch.autograd.grad(z[0].sum(), list(m.parameters()))
        return z, g

    original = pair(None)
    trace = execution.Trace(torch.device("cpu"))
    factory = controls.attention.causal_lower_right
    recipe = replace(BASE, model="controls", architecture=dict(family="dense"))
    with policy.trace_factory(recipe):
        observed = pair(trace)
    assert controls.attention.causal_lower_right is factory
    torch.testing.assert_close(original, observed, rtol=0, atol=0)
    assert trace.ops["forward"] and trace.ops["backward"]


def test_independent_visible_triangle_and_rectangular_work():
    cfg = dict(d_model=64, layers=2)
    ops = {}
    for phase, mul in (("forward", 4), ("backward", 10)):
        ops[phase] = {
            "aten._flash_attention.lower_right.bfloat16": dict(
                matrix_flops=mul * sum(range(1, 129)) * 64 * 2,
                calls=4,
                fused_attention_rectangle_flops=mul * (64 * 64 + 64 * 128) * 64 * 2,
            )
        }
    dense_counts(ops, cfg, 64, width=128, rows=1)
    ops["forward"]["aten._flash_attention.lower_right.bfloat16"]["matrix_flops"] += 1
    with pytest.raises(ValueError):
        dense_counts(ops, cfg, 64, width=128, rows=1)


@pytest.mark.parametrize("mode", [dict(mode="stream"), WHOLE, PIECE])
@pytest.mark.parametrize("location", ["local", "persistent"])
def test_latent_projection_tracks_the_accelerator_before_parent_restore(mode, location):
    cfg = replace(
        BASE,
        architecture=dict(LEX, refinement="diffusion", rounds=2, location=location),
        teacher_sha256="1" * 64,
    )
    with torch.device("meta"):
        original = cfg.build()
        prepared = policy.build(cfg, policy.schedule(cfg, mode))
    assert original.refiner.target_basis.device.type == "cpu"
    assert prepared.refiner.target_basis.is_meta
    assert all(t.is_meta for t in (*prepared.parameters(), *prepared.buffers()))
    assert prepared.state_dict().keys() == original.state_dict().keys()
    assert "refiner.target_basis" not in prepared.state_dict()
