"""Flat AR plan identities and causality on generated tiny inputs only."""

from dataclasses import replace

import pytest
import torch
from torch.utils._pytree import tree_flatten, tree_map

from architecture import Model, preset
from ar_effect.view import ARMS, prepare
from loop_effect import view as original


def same(a, b):
    aa, left = tree_flatten(a)
    bb, right = tree_flatten(b)
    assert left == right
    for x, y in zip(aa, bb, strict=True):
        if torch.is_tensor(x):
            assert x.shape == y.shape and x.dtype == y.dtype
            assert torch.equal(
                x.contiguous().reshape(-1).view(torch.uint8),
                y.contiguous().reshape(-1).view(torch.uint8),
            )
        else:
            assert x == y


def snapshot(obj):
    return tree_map(lambda t: t.clone() if torch.is_tensor(t) else t, obj)


def reader(**changes):
    options = dict(
        hierarchy=False,
        decoder="ar",
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        refinement="deterministic",
        rounds=2,
        encoder_layers=1,
        denoiser_layers=1,
    )
    return Model(preset("tiny", **(options | changes))).eval().requires_grad_(False)


@pytest.fixture
def sample():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4287)
        m = reader()
        head = m.copy_head
        for p in (head.gate.weight, head.gate.bias, head.relative, head.gate_slot):
            p.normal_(0, 0.2)
        yield m, torch.randint(0, 29, (2, 6, 32))


def reference(m, base, x, rot, past, query):
    kw = dict(training_labels=False, past=past, read_only=query, seeds=(8, 12))
    two, bank, pair = m.prepare(x, rot, **kw)[:3]
    one, bank1, pair1 = m.prepare(x, rot, diagnostics={"rounds": 1}, **kw)[:3]
    bypass, bank0, pair0 = base.prepare(x, rot, **kw)[:3]
    same((bank, pair), (bank1, pair1))
    same((bank, pair), (bank0, pair0))
    # Include automatic recency as well as both lexical pages in the value summary.
    _, _, values, valid, _, _ = bank0
    count = valid.sum(-1).clamp_min(1)[:, :, None, None]
    mean = (values * valid[:, :, None, :, None]).sum(3) / count
    ref = m.refiner
    z0 = ref.project(bypass) + ref.exact(mean.flatten(2)).unsqueeze(2)
    project = bypass + ref.output(ref.norm(z0))
    return dict(bypass=bypass, project=project, one=one, two=two), bank, pair


@pytest.mark.parametrize("bf16", [False, True])
def test_native_trajectory_and_immutable_prefix(sample, bf16):
    m, blocks = sample
    base = Model(replace(m.cfg, refinement="none", rounds=1)).eval().requires_grad_(False)
    base.load_state_dict({k: p for k, p in m.state_dict().items() if not k.startswith("refiner.")})
    weights = snapshot(m.state_dict())
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        past = m.commit(blocks[:, :2].flatten(1))
        masked = torch.full_like(blocks[:, :1], m.cfg.mask_id)
        saved = snapshot((past, blocks, masked))
        rng = torch.get_rng_state()
        for carry, x, query in (
            (None, blocks, False),
            (past, blocks[:, 2:], False),
            (past, masked, True),
            (None, masked, True),
        ):
            offset = 0 if carry is None else 64
            rot = m.rotation(x, offset)
            result = prepare(m, x, rot, carry, seed=(8, 12), read_only=query)
            plans, bank, pair, rms = result
            assert tuple(plans) == ARMS == ("bypass", "project", "one", "two")
            assert len(bank) == 6 and pair.shape == (*x.shape[:2], 2)
            same(result[:3], reference(m, base, x, rot, carry, query))
            if carry is not None:
                pos = 4 + 2 * torch.arange(x.size(1)).view(1, -1, 1)
                assert ((pair >= 0) & (pair < pos - 1)).all()
                assert (pair[..., 0] != pair[..., 1]).all()
                pages = blocks.reshape(2, -1, 16)
                ids = pages[torch.arange(2)[:, None, None], pair]
                same(bank[5].ids, ids.flatten(2))
                assert bank[5].valid.all()
            names = ("plan_rms", "project_rms", "first_rms", "second_rms")
            assert set(rms) == set(names)
            prev = 0
            for key, plan in zip(names, plans.values(), strict=True):
                expected = (plan.double() - prev).square().mean((-2, -1)).sqrt()
                assert expected.shape == x.shape[:2] and expected.isfinite().all()
                if not query:
                    assert (expected > 0).any()
                same(rms[key], expected)
                prev = plan.double()
            if query:
                same(result, prepare(m, blocks[:, :1], rot, carry, read_only=True, seed=99))
            same((past, blocks, masked), saved)
        same(rng, torch.get_rng_state())
    same(m.state_dict(), weights)


@pytest.mark.parametrize("bf16", [False, True])
def test_block_exclusion_and_ar_right_shift(sample, bf16):
    m, x = sample
    changed = x.clone()
    changed[:, 3, 7:] += 35
    changed[:, 4:] += 35
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        rot = m.rotation(x)
        left, right = (prepare(m, z, rot, None) for z in (x, changed))
        # Current and future tokens cannot affect the plan, bank or route for block 3.
        full = changed.clone()
        full[:, 3, :7] += 35
        complete = prepare(m, full, rot, None)
        same(tree_map(lambda t: t[:, :4], left), tree_map(lambda t: t[:, :4], complete))
        same(tree_map(lambda t: t[:, :4], left), tree_map(lambda t: t[:, :4], right))
        time = x.new_ones(x.shape[:2])

        def scores(tokens, prepared, arm):
            plans, bank, _, _ = prepared
            h = m.denoise(tokens, time, rot, plans[arm], bank)[0]
            return m.score_slots(h, bank, (slice(None), 3, slice(0, 9)))

        for arm in ARMS:
            assert not torch.equal(left[0][arm][:, 4:], right[0][arm][:, 4:])
            before = scores(x, left, arm)
            after = scores(changed, right, arm)
            assert before.isfinite().all() and after.isfinite().all()
            same(before[:, :8], after[:, :8])
            assert not torch.equal(before[:, 8], after[:, 8])


@pytest.mark.parametrize(
    "change",
    [
        dict(hierarchy=True),
        dict(decoder="diffusion"),
        dict(location="persistent"),
        dict(refinement="diffusion"),
        dict(refinement="none", rounds=1),
        dict(tied=False),
        dict(rounds=1),
        dict(copy_dim=0),
        dict(retrieval="recent"),
        dict(adjusted=False),
        dict(memory="gated"),
        dict(correction="uncorrected"),
    ],
)
def test_reject_other_readers(sample, change):
    _, x = sample
    m = reader(**change)
    with torch.inference_mode(), pytest.raises(ValueError, match="S30"):
        prepare(m, x, m.rotation(x), None)


def test_private_binding_and_invalid_inputs(sample):
    m, x = sample
    rot = m.rotation(x)
    with torch.no_grad(), pytest.raises(ValueError, match="inference_mode"):
        prepare(m, x, rot, None)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="S21"):
            original.prepare(m, x, rot, None)
        with pytest.raises(ValueError, match="read-only"):
            prepare(m, x, rot, None, read_only=True)
        with pytest.raises(ValueError, match="clean suffix"):
            prepare(m, torch.full_like(x, m.cfg.mask_id), rot, None)
        with pytest.raises(ValueError, match="aligned blocks"):
            prepare(m, x, m.rotation(x[:, :1]), None)
        past = m.commit(x[:, :2].flatten(1))
        with pytest.raises(ValueError, match="carry"):
            prepare(m, x, rot, past._replace(latent=past.last))
        with pytest.raises(ValueError, match="evaluation"):
            prepare(m.train(), x, rot, None)
        with pytest.raises(ValueError, match="freeze"):
            prepare(m.eval().requires_grad_(True), x, rot, None)


def test_reject_wrong_weights_and_cell(sample):
    m, x = sample
    rot = m.rotation(x)
    with torch.inference_mode():
        with pytest.raises(ValueError, match="FP32"):
            prepare(m.bfloat16(), x, rot, None)
        m.float()
        m.refiner.cells[0].gate = None
        with pytest.raises(ValueError, match="S30"):
            prepare(m, x, rot, None)
