from unittest.mock import patch
import pytest
import torch
from architecture import corruption, lexical
from state_loop.model import ARMS, make


def tiny(arm):
    torch.manual_seed(42)
    return make(arm, "tiny")


@pytest.mark.parametrize("arm", ARMS)
def test_matched(arm):
    m = tiny(arm)
    torch.testing.assert_close(tiny("P1").state_dict(), m.state_dict(), atol=0, rtol=0)
    with torch.device("meta"):
        for size, count in (("200m", 200693443), ("1b", 994395715)):
            assert sum(p.numel() for p in make(arm, size).parameters()) == count


@pytest.mark.parametrize("kind", ["P", "D"])
@torch.no_grad()
def test_feedback_only_on_predictive_state(kind):
    m = tiny(kind + "2").eval()
    one = tiny(kind + "1").eval()
    x = torch.randint(96, (1, 10, 32))
    x[:, -1, :8] = x[:, 2, :8]
    r = m.refiner

    def go(net, **flags):
        p, bank, pages, _, carry = net.prepare(
            x, net.rotation(x), training_labels=False, diagnostics=flags
        )
        return p, bank[5].bias, pages, carry

    with (
        patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup,
        patch.object(r.query, "forward", wraps=r.query.forward) as query,
        patch.object(r.cells[0], "forward", wraps=r.cells[0].forward) as cell,
    ):
        two = go(m)
    assert lookup.call_count == query.call_count == 1 and cell.call_count == 2
    a, b = (call.args for call in cell.call_args_list)
    assert a[1] is b[1] and a[2] > b[2] and not torch.equal(a[0], b[0])
    assert bool(a[0].count_nonzero()) == (kind == "D")
    single = go(one)
    short = go(m, rounds=1)
    frozen = go(m, no_feedback=True)
    assert torch.equal(single[0], short[0])
    for other in (single, frozen):
        assert not torch.equal(two[0], other[0])
        assert torch.equal(two[1], other[1]) and torch.equal(two[2], other[2])
        torch.testing.assert_close(two[3], other[3], atol=0, rtol=0)


@pytest.mark.parametrize("arm", ARMS)
def test_teacher_is_loss_only_and_streamed_gradients(arm):
    m = tiny(arm)
    ids = torch.randint(96, (1, 320))
    teacher = torch.randn(1, 320, m.cfg.d_model, requires_grad=True)
    args = corruption(ids, torch.zeros_like(ids), 81, decoder="ar")

    def grad(policy, target):
        m.zero_grad(set_to_none=True)
        y, _, _, aux = m(
            ids, *args, teacher=target, segment=64, group=2, policy=policy, seeds=42
        )
        (y.sum() / ids.numel() + 0.1 * aux).backward()
        assert teacher.grad is None
        gradients = {}
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
                gradients[name] = p.grad
        return y.detach(), aux.detach(), gradients

    packed = grad((1, 1024, 0), teacher)
    changed = grad((1, 1024, 0), -teacher)
    assert torch.equal(packed[0], changed[0]) and not torch.equal(packed[1], changed[1])
    torch.testing.assert_close(packed, grad(None, teacher), rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_causal_isolation_and_decoding(arm):
    m = tiny(arm).eval()
    ids = torch.randint(96, (1, 320))
    other = ids.clone()
    other[:, 291:] = (other[:, 291:] + 1) % 96

    def score(row):
        x = row.view(1, -1, 32)
        rot = m.rotation(x)
        plan, bank, *_ = m.prepare(x, rot, training_labels=False)
        h = m.denoise(x, None, rot, plan, bank)[0]
        return m.score_slots(h, bank, (slice(None), 9, 3))

    original = score(ids)
    assert torch.equal(original, score(other))
    carry = m.commit(ids[:, :288])
    pred = m.predict(carry, generate=False, prefix=ids[:, 288:291])[0]
    torch.testing.assert_close(pred, original, atol=5e-6, rtol=1e-5)


def test_fixed_teacher_horizon_and_cost():
    from campaign.matrix import TEACHER_DIGEST
    from state_loop.recipe import design, Recipe, schedule

    for arm in ARMS:
        final = Recipe(**design(arm))
        assert final.teacher_sha256 == TEACHER_DIGEST and final.state_weight == 0.01
        assert final.seed == 42 and final.steps == 11778
        for step in schedule.STOPS:
            recipe = Recipe(**design(arm, step))
            assert recipe.fixed() == final.fixed()
        with torch.device("meta"):
            cfg = final.build().cfg
            assert cfg.dynamics == final.dynamics
            assert cfg.rounds == final.architecture["rounds"] and not cfg.hierarchy
        for override in (dict(seed=43), dict(teacher_sha256="c" * 64), dict(steps=512)):
            with pytest.raises(ValueError):
                Recipe(**dict(design(arm), **override))


@pytest.mark.parametrize("arm", ["P2", "D2"])
def test_transition_math_and_bfloat_restart(arm):
    import math
    from training.train import optimizer
    from training.qualification import sample
    from copy import deepcopy

    m = tiny(arm)
    x = torch.randint(96, (1, 10, 32))
    r = m.refiner
    history = []

    def capture(_, args, result):
        history.append((args[0].detach(), result.detach()))

    with torch.no_grad():
        hook = r.cells[0].register_forward_hook(capture)
        m.prepare(x, m.rotation(x), training_labels=False, seeds=42)
        hook.remove()
        z, v = history[0]
        expected = (z - v) / math.sqrt(2) if arm == "D2" else z + 0.5 * v
        torch.testing.assert_close(history[1][0], expected)
    ids = x.flatten(1)
    teacher = torch.randn(1, 320, m.cfg.d_model)
    args = corruption(ids, torch.zeros_like(ids), 81, decoder="ar")

    def advance(net, opt):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            y, _, _, aux = net(
                ids, *args, teacher=teacher, seeds=42, policy=(1, 1024, 0)
            )
            loss = y.sum() / ids.numel() + 0.01 * aux
        loss.backward()
        opt.step()
        return sample(net, opt)

    opt = optimizer(m, False)
    advance(m, opt)
    restored = tiny(arm)
    restored.load_state_dict(m.state_dict())
    other = optimizer(restored, False)
    other.load_state_dict(deepcopy(opt.state_dict()))
    before = advance(m, opt)
    assert torch.isfinite(before).all() and torch.equal(
        before, advance(restored, other)
    )
