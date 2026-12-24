import io

import pytest
import torch

from laland.hl_config import VARIANTS, recipe
from laland.hl_memory import select_pages
from laland.hl_model import Pair


@pytest.mark.parametrize("mode", VARIANTS)
@pytest.mark.parametrize("history", [False, True])
@torch.no_grad()
def test_stream(mode, history):
    torch.manual_seed(87)
    model = Pair(recipe("tiny", page=2, topk=2, capacity=3), mode, history).eval()
    x = torch.randint(101, (2, 83))
    kw = dict(documents=["a", "b"], seed=91)
    logits = model(x, **kw)
    changed = x.clone()
    changed[:, 17:] = (x[:, 17:] + 1) % 101
    torch.testing.assert_close(model(changed, **kw)[:, :17], logits[:, :17], atol=8e-5, rtol=2e-5)
    s = model.initial(2, **kw)
    chunks = []
    for a, b in zip([0, 6, 8, 16, 17, 31, 51], [6, 8, 16, 17, 31, 51, 83]):
        y, s = model.prefill(x[:, a:b], s)
        chunks.append(y)
        if mode != "low":
            assert s.anchors == (b + 7) // 8
        if b == 6:
            assert s.slot == 6
            saved = io.BytesIO()
            torch.save(vars(s), saved)
            saved.seek(0)
            s = type(s)(**torch.load(saved, weights_only=True))
    torch.testing.assert_close(logits, torch.cat(chunks, 1), atol=8e-5, rtol=2e-5)
    if history and mode != "low":
        assert s.keys.shape[1] == 3 and s.pending_count == 1
    state = model.initial(2, **kw)
    for i in range(20):
        y, state = model.step(x[:, i], state)
        torch.testing.assert_close(y[:, 0], logits[:, i], atol=8e-5, rtol=2e-5)
    f = state.fork()
    f.early[0][0].zero_()
    assert state.early[0][0].abs().sum() > 0
    y, r = model.prefill(x.flip(0)[:, 20:], state.detach().reorder([1, 0]))
    torch.testing.assert_close(y, logits.flip(0)[:, 20:], atol=8e-5, rtol=2e-5)
    assert r.reset().position == 0 and not r.reset().early


def test_page_ties():
    q = torch.ones(1, 4, 3)
    keys = torch.ones(1, 8, 3)
    idx = select_pages(q, keys, torch.tensor([0, 1, 5, 8]), 4, 2, 2)
    assert idx.tolist() == [[[-1, -1], [0, -1], [1, 2], [4, 5]]]


@torch.no_grad()
def test_default_visibility():
    p = Pair(recipe("tiny")).eval()
    _, s = p.prefill(torch.zeros(1, 129, dtype=torch.long))
    assert (s.selected[:, 15] < 0).all() and s.selected[0, 16, 0] == 0


@torch.no_grad()
def test_generation():
    p = Pair(recipe("tiny"), "diffusion").eval()
    prompts = [[2, 3, 5], [1], [5, 6, 1]]
    ids = ["x", "y", "z"]
    out = p.generate(prompts, limit=9, documents=ids)
    for idx, prompt in enumerate(prompts):
        solo = p.generate([prompt], limit=9, documents=[ids[idx]])
        assert solo[0] == out[idx]
        assert len(p.generate([prompt], limit=9, eos=solo[0][0], documents=[ids[idx]])[0]) == 1
    assert p.generate([[1]], limit=0) == [[]]


@pytest.mark.parametrize("mode", VARIANTS)
@torch.no_grad()
def test_mixed_precision_state(mode):
    p = Pair(recipe("tiny"), mode).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, state = p.prefill(torch.randint(101, (2, 140)))
    assert torch.isfinite(logits).all()
    assert all(
        memory.dtype == torch.float32 for memory, _ in (*state.early, *state.high, *state.late)
    )


@torch.inference_mode()
def test_reserved_ids_excluded_in_loss_generation_and_restore(tmp_path):
    from laland.hl_checkpoint import model_at, publish_pair
    from laland.hl_config import ownership
    from laland.hl_objective import Objective

    config = dict(recipe("tiny"), text_vocab=97)
    pair = Pair(config, "low").eval()
    objective = Objective(pair)
    x = torch.tensor([[1, 2, 3, 96]])
    valid = torch.tensor([[False, True, True, True]])
    pair.low.embed.weight[97:].fill_(10000)
    logits = pair(x)
    assert logits.shape[-1] == 101 and logits[..., 97:].isneginf().all()
    expected = torch.nn.functional.cross_entropy(logits[0, :-1, :97], x[0, 1:], reduction="sum")
    loss = objective(x, valid, ["a"], [0], 42, 0)[0]
    torch.testing.assert_close(loss[0], expected)
    with pytest.raises(IndexError):
        pair(torch.tensor([[97]]))
    run = dict(config=config, variant="low", history=False, world=1)
    saved = publish_pair(tmp_path, run, 0, objective.state_dict(), {}, ownership(pair), 1.0)
    restored, _ = model_at(saved)
    assert torch.equal(logits, restored(x))
    assert max(restored.generate(x, limit=6)[0]) < 97
