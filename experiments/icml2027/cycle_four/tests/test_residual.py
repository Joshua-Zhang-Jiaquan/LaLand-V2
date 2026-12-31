"""Synthetic causal, numerical and training checks for cycle-four readers."""

from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch

from architecture import corruption, lexical
from cycle_four.model import ARMS, make, preset
from cycle_three import model as previous
from data import read
from iterative.local import archive_bytes
from training.qualification import sample
from training.store import publish, restore
from training.train import optimizer


def tiny(arm):
    torch.manual_seed(83)
    return make(arm, "tiny")


@pytest.mark.parametrize("arm", ARMS)
def test_unchanged_control_weights_rng_and_optimizer_order(arm):
    torch.manual_seed(83)
    control = previous.Model(previous.preset(arm[0] + "1", "tiny"))
    state = torch.get_rng_state()
    net = tiny(arm)
    assert torch.equal(torch.get_rng_state(), state)
    assert list(control.state_dict()) == list(net.state_dict())
    for (k, a), (j, b) in zip(control.named_parameters(), net.named_parameters(), strict=True):
        assert k == j and torch.equal(a, b) and a.requires_grad == b.requires_grad
    if arm.endswith("1"):
        assert net.cfg == control.cfg and type(net) is type(control)
    else:
        assert asdict(net.cfg) == {**asdict(control.cfg), "rounds": 2, "correction_logit": -3.0}
    with torch.device("meta"):
        for size, expected in (("200m", 200693283), ("1b", 994395459)):
            model = make(arm, size)
            assert model.cfg == preset(arm, size)
            assert sum(model.owners().values()) == expected < 1_000_000_000
            assert model.cfg.max_seq == 524288


@pytest.mark.parametrize("family", ["F", "H"])
@torch.no_grad()
def test_delta_changes_only_new_evidence(family):
    net = tiny(family + "2").eval()
    ref = tiny(family + "1").eval()
    x = torch.randint(96, (1, 10, 32))
    x[:, -1, :12] = x[:, 1, :12]
    rot = net.rotation(x)

    def evaluate(model, **flags):
        p, bank, *_ = model.prepare(x, rot, training_labels=False, diagnostics=flags)
        return p, bank[5].bias

    one = evaluate(ref)
    assert all(torch.equal(a, b) for a, b in zip(one, evaluate(net, no_feedback=True)))
    assert all(torch.equal(a, b) for a, b in zip(one, evaluate(net, rounds=1)))
    r = net.refiner
    with (
        patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup,
        patch.object(r.cells[0], "forward", wraps=r.cells[0].forward) as cell,
        patch.object(r.query, "forward", wraps=r.query.forward) as query,
        patch.object(r.key, "forward", wraps=r.key.forward) as key,
    ):
        two = evaluate(net)
    assert lookup.call_count == key.call_count == cell.call_count == 1
    assert query.call_count == 2
    q1, q2 = (call.args[0] for call in query.call_args_list)
    assert not torch.equal(q1, q2)
    for a, b in zip(one, two, strict=True):
        assert 0 < (a - b).norm() < 0.05 * a.norm()
    # Hold the first query fixed despite the second step's changed latent and
    # gate inputs. An update that re-adds old evidence would fail this check.
    with patch.object(r.query, "forward", return_value=r.query(q1)):
        held = evaluate(net)
    assert all(torch.equal(a, b) for a, b in zip(one, held))


@pytest.mark.parametrize("arm", ["F2", "H2"])
@torch.no_grad()
def test_interventions_prefix_fence_and_archive(arm):
    m = tiny(arm).eval()
    row = torch.randint(96, (1, 320))
    row[:, 282:297] = row[:, 16:31]
    alt = row.clone()
    alt[:, 291:] = (alt[:, 291:] + 1) % 96

    def packed(ids):
        x = ids.view(1, -1, 32)
        rot = m.rotation(x)
        plan, bank, *_ = m.prepare(x, rot, training_labels=False)
        h = m.denoise(x, None, rot, plan, bank)[0]
        return m.score_slots(h, bank, (slice(None), 9, 3))

    assert torch.equal(packed(row), packed(alt))
    state = m.commit(row[:, 128:288], state=m.commit(row[:, :128]))
    size = archive_bytes(state)
    ref = tiny(arm[0] + "1").eval()
    assert size == archive_bytes(ref.commit(row[:, 128:288], state=ref.commit(row[:, :128])))

    def predict(model, **diag):
        return model.predict(
            state, generate=False, prefix=row[:, 288:291], diagnostics=diag
        )[0]

    torch.testing.assert_close(predict(m), packed(row), atol=5e-6, rtol=1e-5)
    for flags in ({}, {"no_alignment": True}, {"no_copy": True}, {"no_memory": True}):
        assert torch.equal(predict(ref, **flags), predict(m, no_feedback=True, **flags))
    assert torch.equal(predict(m, no_memory=True), predict(ref, no_memory=True))
    assert not torch.equal(predict(m), predict(m, no_alignment=True))
    force = torch.tensor([[[1, 3]]])
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as lookup:
        _, _, ids, _, new = m.predict(
            state, prefix=row[:, 288:319], diagnostics={"force": force}, return_state=True
        )
    assert torch.equal(ids, force[:, 0])
    assert [x.kwargs["skip"] for x in lookup.call_args_list] == [False, True]
    assert new.keys.size(1) == state.keys.size(1) + 2
    assert archive_bytes(state) == size


def backward(model, ids, packed, *, bf16=False, segment=64, group=2):
    model.zero_grad(set_to_none=True)
    args = corruption(ids, torch.zeros_like(ids), 81, decoder="ar")
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        loss, _, _, _ = model(
            ids, *args, policy=(1, 1024, 0) if packed else None, segment=segment, group=group
        )
        cost = loss.sum() / ids.numel()
    cost.backward()
    gradients = {}
    for k, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), k
            gradients[k] = p.grad
    return cost.detach(), gradients


@pytest.mark.parametrize("arm", ["F2", "H2"])
def test_streamed_replay_gradient_parity(arm):
    model = tiny(arm)
    ids = torch.randint(96, (1, 352))
    ids[:, 185:196] = ids[:, :11]
    packed = backward(model, ids, True)
    streamed = backward(model, ids, False)
    torch.testing.assert_close(packed, streamed, rtol=2e-4, atol=2e-6)


@pytest.mark.parametrize("arm", ARMS)
def test_every_parameter_in_bf16_restart_sample(arm, tmp_path):
    m = tiny(arm)
    ids = torch.randint(96, (1, 256))
    ids[:, 121:136] = ids[:, 1:16]
    opt = optimizer(m, False)
    backward(m, ids, True, bf16=True)
    opt.step()
    record = dict(step=1, tokens=524288, config=asdict(m.cfg))
    path = tmp_path / "step-000001.pt"
    publish(path, m, opt, record)
    other = tiny(arm)
    opt2 = optimizer(other, False)
    restore(path, other, opt2, record, read(tmp_path / "latest.json")["sha256"])
    samples = []
    for model, adam in ((m, opt), (other, opt2)):
        backward(model, ids, False, bf16=True)
        adam.step()
        snap = sample(model, adam)
        assert torch.isfinite(snap).all()
        samples.append(snap)
    assert torch.equal(*samples)
    torch.testing.assert_close(m.state_dict(), other.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(opt.state_dict(), opt2.state_dict(), atol=0, rtol=0)


def test_staged_configuration():
    with pytest.raises(ValueError):
        replace(preset("F2"), correction_logit=1.0)
    with pytest.raises(ValueError):
        preset("HF")


def staged_probe(arm, width):
    """One synthetic row at an actual curriculum width, including backward and AdamW."""
    model = tiny(arm)
    # The historical tiny preset limits length to 16K. Lift only its validation
    # limit for this shape test. The training-size presets already cover 524K.
    model.cfg = replace(model.cfg, max_seq=524288)
    model.refiner.cfg = model.cfg
    ids = torch.randint(96, (1, width))
    ids[:, -36:-21] = ids[:, 16:31]
    opt = optimizer(model, False)
    loss, _ = backward(model, ids, width == 16384, bf16=True, segment=4096, group=16)
    opt.step()
    snap = sample(model, opt)
    assert torch.isfinite(loss) and torch.isfinite(snap).all()
    return loss.item(), snap.numel()


if __name__ == "__main__":
    # Run with python -m cycle_four.tests.test_residual for the longer CPU audit.
    torch.set_num_threads(1)
    for i, width in enumerate((16384, 15936, 65536, 131072, 262144, 524288)):
        arm = ("F2", "H2")[i % 2]
        print(arm, width, *staged_probe(arm, width), flush=True)
