from dataclasses import asdict, replace
from unittest.mock import patch

import pytest
import torch
import architecture
from architecture import lexical
from campaign.matrix import catalog
from iterative.campaign import Recipe, design, registry, cycle_plan, scored
from iterative.model import ARMS, REPAIRS, Model, preset
from iterative.local import archive_bytes
from training.train import optimizer
from training.store import publish, restore
from data import read


def make(arm, repair=None):
    torch.manual_seed(42)
    return Model(preset(arm, "tiny", repair))


def train_step(m, ids, ck, teacher=None):
    m.zero_grad(set_to_none=True)
    args = architecture.corruption(ids, torch.zeros_like(ids), 42, decoder="ar")
    ce, _, _, aux = m(ids, *args, teacher=teacher, ck=ck, segment=64, group=1, seeds=[72])
    obj = ce.mean() / ids.numel() + 0.01 * aux.mean()
    obj.backward()
    assert torch.isfinite(obj)
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    return ce.detach(), aux.detach()


def test_legacy_and_shared_rng():
    old = catalog("17-lexical")["30-flat-ar-loop"]
    torch.manual_seed(42)
    original = architecture.build_model(architecture.preset(**{**old, "size": "tiny"})).eval()
    ids = torch.randint(original.cfg.text_vocab, (1, 160))
    for arm in ARMS:
        m = make(arm).eval()
        weights = m.state_dict()
        for k, p in original.state_dict().items():
            assert torch.equal(weights[k], p), k
        if arm == "A0":
            m.load_state_dict(original.state_dict(), strict=True)
            assert torch.equal(
                m.predict(m.commit(ids), generate=False)[0],
                original.predict(original.commit(ids), generate=False)[0],
            )


@pytest.mark.parametrize("arm,repair", [(k, None) for k in ARMS] + [("A4", k) for k in REPAIRS])
def test_grad_and_replay(arm, repair):
    m = make(arm, repair)
    ids = torch.randint(m.cfg.text_vocab, (1, 160))
    teacher = (
        torch.randn(1, 160, m.cfg.d_model, requires_grad=True)
        if m.cfg.teacher_supervision
        else None
    )
    result = train_step(m, ids, False, teacher)
    grads = [p.grad.clone() for p in m.parameters() if p.requires_grad]
    replay = train_step(m, ids, True, teacher)
    torch.testing.assert_close(result, replay, atol=0, rtol=0)
    for p, g in zip([p for p in m.parameters() if p.requires_grad], grads, strict=True):
        torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-5)
    if teacher is not None:
        assert teacher.grad is None
        ce, aux = train_step(m, ids, False, -teacher)
        assert torch.equal(ce, result[0]) and not torch.equal(aux, result[1])


@torch.no_grad()
def test_interventions_and_commit():
    m = make("A4").eval()
    ids = torch.randint(m.cfg.text_vocab, (1, 160))
    state = m.commit(ids)
    size = archive_bytes(state)
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as look:
        out, _, _, _ = m.predict(state, generate=False)
        assert look.call_count == 1

    def get(**kwargs):
        return m.predict(state, generate=False, diagnostics=kwargs)[0]

    assert torch.equal(get(no_feedback=True), make("A3").eval().predict(state, generate=False)[0])
    assert not torch.equal(out, get(no_feedback=True))
    assert torch.equal(get(no_memory=True), get(no_linear=True, no_sparse=True, no_copy=True))
    assert torch.equal(out, get())
    force = torch.tensor([[[1, 3]]])
    assert torch.equal(
        m.predict(state, generate=False, diagnostics=dict(force=force))[2], force[:, 0]
    )
    with pytest.raises(ValueError):
        get(force=torch.tensor([[[2, 10]]]))
    assert archive_bytes(state) == size
    with patch.object(lexical, "lookup", wraps=lexical.lookup) as look:
        *_, next_state = m.predict(state, return_state=True)
        assert look.call_count == 2
        assert look.call_args_list[1].kwargs["skip"] is True
    assert next_state.keys.size(1) == state.keys.size(1) + 2


@pytest.mark.parametrize("repair", [None, *REPAIRS])
@torch.no_grad()
def test_prefix_isolation(repair):
    m = make("A4", repair).eval()
    ids = torch.randint(m.cfg.text_vocab, (1, 192))
    alt = ids.clone()
    alt[:, 145:] = (alt[:, 145:] + 1) % m.cfg.text_vocab

    def logits(row):
        x = row.view(1, -1, 32)
        rot = m.rotation(x)
        plan, bank, *_ = m.prepare(x, rot, training_labels=False)
        h, *_ = m.denoise(x, None, rot, plan, bank)
        return m.score_slots(h, bank, (0, 4, 17))

    torch.testing.assert_close(logits(ids), logits(alt), atol=0, rtol=0)


def test_qualification_restart(tmp_path):
    m = make("A6")
    ids = torch.randint(m.cfg.text_vocab, (1, 160))
    teacher = torch.randn(1, 160, m.cfg.d_model)
    opt = optimizer(m, False)
    train_step(m, ids, False, teacher)
    opt.step()
    path = tmp_path / "step-000001.pt"
    record = dict(step=1, tokens=524288, config=asdict(m.cfg))
    publish(path, m, opt, record)
    other = make("A6")
    opt2 = optimizer(other, False)
    restore(path, other, opt2, record, read(tmp_path / "latest.json")["sha256"])
    for model, adam in ((m, opt), (other, opt2)):
        train_step(model, ids, True, teacher)
        adam.step()
    for p, q in zip(m.parameters(), other.parameters(), strict=True):
        assert torch.equal(p, q)
    torch.testing.assert_close(opt.state_dict(), opt2.state_dict(), atol=0, rtol=0)


def test_registry():
    arms = registry()["arms"]
    assert len(arms) == 9 and arms["A0"]["parameters"] == 200198305
    assert [k for k, v in arms.items() if v["conditional"]] == ["A5"]
    for arm in arms:
        cfg = Recipe(**design(arm))
        assert cfg.fixed() == replace(cfg, steps=2048).fixed()
        assert bool(cfg.teacher_sha256) == (arm in ("A6", "A7"))
        with pytest.raises(ValueError):
            replace(cfg, answer_weight=0.01)
    assert cycle_plan(["a" * 64], [[("A4", None)]])
    with pytest.raises(ValueError):
        cycle_plan(["a" * 64, "a" * 64], [[], []])
    with pytest.raises(ValueError):
        cycle_plan(["a" * 64], [[(arm, None) for arm in list(arms)[:5]]])
    with pytest.raises(ValueError):
        scored({}, {}, "invalid")
