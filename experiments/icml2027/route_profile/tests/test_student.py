"""Compare a real tiny optimizer trajectory and ordered synthetic CPU ranks."""

from hashlib import sha256

import pytest
import torch

from architecture import preset
from route_profile import driver, probe, student
from stream_cast import replay, candidate as cast


def train(model, data):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    for index, sample in enumerate(data, 1):
        opt.zero_grad(set_to_none=True)
        with model.one_row() as seen:
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                z = model(*sample, segment=64, group=16)
                loss = z[0].sum() / sample[0].numel() + z[1].sum()
            loss.backward()
        assert seen.casts == seen.backward == 1 and seen.replay >= seen.forward > 0
        if isinstance(model, student.Student):
            counts = model.take(1, sample[0].numel(), 64)
            active = int(model.mode == "saved")
            assert counts == [active, 4, 4, 256 * active, active]
            assert model._route is None and model._lease is None and model._counting is None
        grad = replay.gradients(model)
        opt.step()
        yield z, grad, replay.adam(model, opt, index), model.state_dict()


def make():
    return preset("tiny", retrieval="lexical", supervision="none", copy_dim=64, ce_chunk=13)


def test_true_cast_and_route_trajectory():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(423)
        cfg = make()
        base = cast.Research(cfg)
        models = [base, *(student.Student(cfg, mode) for mode in student.MODES)]
        for m in models[1:]:
            m.load_state_dict(base.state_dict(), strict=True)
        inputs = [replay.sample(cfg, 917 + j, bool(j)) for j in range(2)]
        for trio in zip(*(train(m, inputs) for m in models), strict=True):
            for paired in trio[1:]:
                replay.exact(trio[0], paired, "changed trajectory")


@pytest.mark.parametrize("mode", student.MODES)
def test_reject_lost_scope_or_counts(mode):
    m = student.Student(make(), mode)
    with pytest.raises(RuntimeError, match="interruption"), m.one_row():
        raise RuntimeError("interruption")
    assert not m.visits and m._lease is None and m._route is None and m._counting is None
    with pytest.raises(ValueError, match="missing route"):
        m.take(4, 16384, 4096)
    m.visits = [student.Counts(forward=4, replay=3)]
    with pytest.raises(ValueError, match="visits"):
        m.take(1, 16384, 4096)


def test_meta_inventory():
    with torch.random.fork_rng(devices=[]):
        variants = [driver.build(k, torch.device("meta")) for k in ("baseline", *student.MODES)]
    inventory = [driver.capacity.accounting(m) for m in variants]
    assert all(v == inventory[0] for v in inventory)
    assert inventory[0]["parameters"] == 1011829793
    assert inventory[0]["checkpoint_tensor_bytes"] == 12138812868
    assert inventory[0]["trainable_tensors"] == 270
    with pytest.raises(ValueError, match="archive"):
        driver.source("a" * 64)


@pytest.mark.parametrize("shape", probe.CONTROLS)
def test_ordered_cpu_digests(shape):
    ids = probe.benchmark.fixture(16384, shape)
    assert sha256(probe.ordered(ids)).hexdigest() == probe.CONTROLS[shape]


def test_wrong_rank_after_top_two(monkeypatch):
    fn = probe.plan.shortlists

    def corrupt(*args, **kw):
        ranks = fn(*args, **kw)
        ranks[0, -1, -1] = 1345
        return ranks

    monkeypatch.setattr(probe.plan, "shortlists", corrupt)
    with pytest.raises(ValueError, match="ordered shortlist"):
        probe.ordered(probe.benchmark.fixture(16384, "mixed"))
