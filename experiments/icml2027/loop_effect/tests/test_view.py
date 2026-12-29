"""Generated tiny CPU inputs only. Compare plans and the complete copy bank bitwise."""

from dataclasses import replace

import pytest
import torch
from torch.utils._pytree import tree_flatten, tree_map

from architecture import Model, preset
from loop_effect.view import ARMS, prepare


def same(a, b):
    aa, left = tree_flatten(a)
    bb, right = tree_flatten(b)
    assert left == right
    for x, y in zip(aa, bb, strict=True):
        if torch.is_tensor(x):
            assert x.dtype == y.dtype and x.shape == y.shape

            def bits(t):
                return t.contiguous().reshape(-1).view(torch.uint8)

            assert torch.equal(bits(x), bits(y))
        else:
            assert x == y


def reader(**options):
    settings = dict(
        retrieval="lexical", supervision="none", copy_dim=64, refinement="deterministic", rounds=2
    )
    cfg = preset("tiny", **(settings | options))
    model = Model(cfg).eval().requires_grad_(False)
    if model.copy_head is not None:
        # Exercise learned, position-dependent pointer scores.
        head = model.copy_head
        for p in (head.gate.weight, head.gate.bias, head.relative, head.gate_slot):
            p.normal_(0, 0.2)
    return model


@pytest.fixture
def sample():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7261)
        yield reader(), torch.randint(0, 29, (2, 6, 32))


def reference(m, base, blocks, rot, past, query, seed):
    args = dict(training_labels=False, past=past, read_only=query, seeds=seed)
    two, bank, pair = m.prepare(blocks, rot, **args)[:3]
    one = m.prepare(blocks, rot, diagnostics={"rounds": 1}, **args)[0]
    bypass = base.prepare(blocks, rot, **args)[0]
    _, _, values, ok, _, _ = bank
    pooled = (values * ok[:, :, None, :, None]).sum(3) / ok.sum(-1).clamp_min(1)[:, :, None, None]
    ref = m.refiner
    cond = ref.project(bypass) + ref.exact(pooled.flatten(2)).unsqueeze(2)
    project = bypass + ref.output(ref.norm(cond))
    return dict(bypass=bypass, project=project, one=one, two=two), bank, pair


@pytest.mark.parametrize("bf16", [False, True])
def test_native_suffix_and_masked_read(sample, bf16):
    m, blocks = sample
    base = Model(replace(m.cfg, refinement="none", rounds=1)).eval().requires_grad_(False)
    base.load_state_dict({k: p for k, p in m.state_dict().items() if not k.startswith("refiner.")})
    before = {name: p._version for name, p in m.named_parameters()}
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        past = m.commit(blocks[:, :2].flatten(1))
        saved = tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, past)
        masked = torch.full_like(blocks[:, :1], m.cfg.mask_id)
        rng = torch.get_rng_state()
        for carry, x, query in (
            (None, blocks, False),
            (past, blocks[:, 2:], False),
            (past, masked, True),
            (None, masked, True),
        ):
            rot = m.rotation(x, 0 if carry is None else 64)
            result = prepare(m, x, rot, carry, seed=(8, 12), read_only=query)
            plans, bank, pair, metrics = result
            assert tuple(plans) == ARMS == ("bypass", "project", "one", "two")
            assert len(bank) == 6 and pair.shape == (*x.shape[:2], 2)
            same(result[:3], reference(m, base, x, rot, carry, query, (8, 12)))
            assert set(metrics) == {"plan_rms", "project_rms", "first_rms", "second_rms"}
            last = 0
            for key, value in zip(
                ("plan", "project", "first", "second"), plans.values(), strict=True
            ):
                expected = (value.double() - last).square().mean((-2, -1)).sqrt()
                assert expected.shape == x.shape[:2] and expected.isfinite().all()
                if not query:
                    assert (expected > 0).any()
                same(metrics[key + "_rms"], expected)
                last = value.double()
            if query and carry is not None:
                assert bank[5].valid.any()
                same(result, prepare(m, blocks[:, :1], rot, carry, read_only=True, seed=99))
        same(past, saved)
        same(rng, torch.get_rng_state())
    assert before == {name: p._version for name, p in m.named_parameters()}


@pytest.mark.parametrize("bf16", [False, True])
def test_inclusive_current_block_isolation(sample, bf16):
    m, x = sample
    changed = x.clone()
    changed[:, 3:] += 35
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        rot = m.rotation(x)
        left, right = (prepare(m, z, rot, None) for z in (x, changed))
        same(tree_map(lambda t: t[:, :4], left), tree_map(lambda t: t[:, :4], right))
        assert all(not torch.equal(left[0][k][:, 4:], right[0][k][:, 4:]) for k in ARMS)


@pytest.mark.parametrize(
    "change",
    [
        dict(location="persistent"),
        dict(refinement="diffusion"),
        dict(tied=False),
        dict(rounds=1),
        dict(copy_dim=0),
        dict(retrieval="recent"),
        dict(hierarchy=False),
        dict(decoder="ar"),
    ],
)
def test_invalid_arms(sample, change):
    _, x = sample
    m = reader(**change)
    with torch.inference_mode(), pytest.raises(ValueError, match="S21"):
        prepare(m, x, m.rotation(x), None)


def test_invalid_context(sample):
    m, x = sample
    rot = m.rotation(x)
    with torch.no_grad(), pytest.raises(ValueError, match="inference_mode"):
        prepare(m, x, rot, None)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="read-only"):
            prepare(m, x, rot, None, read_only=True)
        with pytest.raises(ValueError, match="clean suffix"):
            prepare(m, torch.full_like(x, m.cfg.mask_id), rot, None)
        with pytest.raises(ValueError, match="evaluation"):
            prepare(m.train(), x, rot, None)
        with pytest.raises(ValueError, match="freeze"):
            prepare(m.eval().requires_grad_(True), x, rot, None)
