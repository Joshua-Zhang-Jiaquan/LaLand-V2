import pytest
import torch
from torch.nn import functional as F

import model
from evaluation.inference import choose, continuation_nll, generate, prefill, read


def network(opts):
    torch.manual_seed(311)
    if opts is None:
        return model.LaLaLanD(model.tiny(True)).eval()
    arch = pytest.importorskip("architecture")
    return arch.build_model(arch.preset("tiny", **opts)).eval()


@pytest.mark.parametrize(
    "opts",
    [
        None,
        {},
        {"decoder": "ar"},
        {"retrieval": "indexed", "memory": "gated"},
        {"refinement": "diffusion", "rounds": 2, "location": "persistent"},
    ],
)
@torch.inference_mode()
def test_partial_prompts_and_batch_invariance(opts):
    m = network(opts)
    x = torch.randint(96, (2, 127))
    seeds = (101, 202)
    ctx = prefill(m, x, seeds)
    assert ctx.prefix.shape == (2, 31)
    tokens, done, count = generate(m, ctx, 8)
    assert count == 66 and not any(done) and all(len(v) == 8 for v in tokens)
    for i, seed in enumerate(seeds):
        single = prefill(m, x[i : i + 1], seed)
        row, _, _ = generate(m, single, 8)
        assert row[0] == tokens[i]
    target = torch.randint(96, (2, 4))
    nll = continuation_nll(m, ctx, target)
    for k in range(4):
        observed = torch.cat((x, target[:, :k]), dim=1)
        logits = read(m, prefill(m, observed, seeds))[0]
        expected = F.cross_entropy(logits, target[:, k], reduction="none")
        torch.testing.assert_close(nll[:, k], expected, atol=1e-5, rtol=1e-5)
    new = target.clone()
    new[:, 1:] = (new[:, 1:] + 5) % 96
    torch.testing.assert_close(nll[:, 0], continuation_nll(m, ctx, new)[:, 0])


@pytest.mark.parametrize("opts", [None, {}, {"decoder": "ar"}])
def test_early_eos_and_prompt_capacity(opts):
    m = network(opts)
    x = torch.tensor([[12, 14, 19, 23]])
    ctx = prefill(m, x)
    called = []
    y, _, count = generate(m, ctx, 3, first_block=lambda: called.append(True))
    assert count == 28 and len(y[0]) == 3 and called == [True]
    y, done, count = generate(m, ctx, 3, eos=y[0][0])
    assert y == [[]] and done == [True] and count == 28
    with pytest.raises(ValueError):
        generate(m, ctx, m.cfg.max_seq)
    with pytest.raises(ValueError):
        prefill(m, x + 96)
    with pytest.raises(ValueError):
        prefill(m, x, seeds=(1, 2))


def test_pilot_exact_prediction_and_uneven_choices():
    m = network(None)
    x = torch.randint(96, (1, 128))
    ctx = prefill(m, x)
    first, y, pages, diag, _ = read(m, ctx, generate=True)
    expected = m.predict(ctx.state)
    torch.testing.assert_close(first, expected[0])
    torch.testing.assert_close(y, expected[1])
    torch.testing.assert_close(pages, expected[2])
    assert diag["candidates"].shape[-1] == 40
    options = [torch.tensor([[10]]), torch.tensor([[30, 31]])]
    _, summed = choose(m, ctx, options, "sum")
    _, avg = choose(m, ctx, options, "mean")
    torch.testing.assert_close(summed / torch.tensor([[1, 2]]), avg)
    single = [o[:, :1] for o in options]
    decision, scores = choose(m, ctx, single, "sum")
    torch.testing.assert_close(scores, -first.log_softmax(-1)[:, [10, 30]])
    assert decision[0] == scores.argmin(-1)[0]
