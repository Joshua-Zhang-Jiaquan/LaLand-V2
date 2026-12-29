"""Prefix isolation, equivariance, finite differences and learned behavior."""

import pytest
import torch
from chain_pointer.fixtures import batch
from chain_pointer.panel import cases, identical
from chain_pointer.probe import learn
from chain_pointer.reader import (
    N,
    SLOTS,
    Pair,
    Prediction,
    Relay,
    RetunedContent,
    diagonal,
    likelihood,
    read_prefix,
)


def random_model(model, seed=8307):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, dtype=p.dtype, generator=g) * 0.35)
    return model


def small_group():
    blocks = [
        batch(61000 + k, name, layout="any", rows=4)
        for k, name in enumerate(("chain", "near", "missing_near", "update"))
    ]
    return Pair(*(torch.cat(v) for v in zip(*(b.pair for b in blocks), strict=True))), torch.cat(
        [b.gold for b in blocks]
    )


@pytest.mark.parametrize(
    "options", [{}, dict(monotone=True), dict(second=False), dict(fragments=True)]
)
def test_autograd_against_per_tensor_central_differences(options):
    pair, labels = small_group()
    model = random_model(Relay(**options).double())

    def loss():
        return -likelihood(model(pair), pair, labels).log().mean()

    loss().backward()
    g = torch.Generator().manual_seed(26)
    with torch.no_grad():
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, name
            direction = torch.randn(p.shape, dtype=p.dtype, generator=g)
            direction = direction / direction.norm()
            expected = (p.grad * direction).sum()
            base = p.clone()
            eps = 1e-5
            p.copy_(base + eps * direction)
            pos = loss()
            p.copy_(base - eps * direction)
            neg = loss()
            p.copy_(base)
            observed = (pos - neg) / (2 * eps)
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=2e-8, msg=name)


def test_independent_scalar_weighted_diagonal():
    gen = torch.Generator().manual_seed(9)
    left = torch.randint(3, (2, 2, N), generator=gen)
    match = left[..., None] == left.flip(1).unsqueeze(-2)
    weights = torch.rand(2, 2, N, generator=gen, dtype=torch.double)
    expected = torch.zeros_like(weights)
    for b in range(2):
        for p in range(2):
            for i in range(N):
                for j in range(N):
                    value = 0.0
                    for k in range(min(i, j) + 1):
                        if not match[b, p, i - k, j - k]:
                            break
                        value += float(weights[b, p, j - k])
                    expected[b, p, i] = max(expected[b, p, i], value)
    torch.testing.assert_close(diagonal(match, weights), expected)


@pytest.mark.parametrize(
    "model", [Relay(), Relay(monotone=True), Relay(fragments=True), RetunedContent()]
)
def test_relabel_order_and_irrelevant_history(model):
    model = random_model(model).eval()
    prefix = torch.randint(8, (2, 512), generator=torch.Generator().manual_seed(72))
    ids = torch.tensor([[3, 13], [7, 6]])
    selected = read_prefix(prefix, ids)

    def run(pair):
        return model(pair).address

    expected = run(selected)
    swapped = run(selected.reverse())
    torch.testing.assert_close(swapped.unflatten(-1, (2, N)).flip(-2).flatten(-2), expected)
    converted = read_prefix(199999 - prefix * 7, ids)
    assert torch.equal(run(converted), expected)
    change = prefix.clone().unflatten(-1, (-1, N))
    for i in range(len(change)):
        for j in range(change.size(1) - 1):
            if j not in ids[i].tolist():
                change[i, j] += 5000
    assert torch.equal(run(read_prefix(change.flatten(1), ids)), expected)
    moved = selected._replace(positions=ids * 13 + 27)
    assert torch.equal(run(moved), expected)


@pytest.mark.parametrize("invalid", [[5, 5], [2, -2], [30, 31], [32, 33]])
def test_fence(invalid):
    with pytest.raises(ValueError):
        read_prefix(torch.ones(1, 512, dtype=torch.long), torch.tensor([invalid]))


def test_missing_and_padding():
    prefix = torch.arange(96).repeat(2, 1)
    for k in (0, 32, 96):
        empty = read_prefix(prefix[:, :k], torch.full((2, 2), -1))
        pred = Relay()(empty)
        assert pred.address.count_nonzero() == 0
        assert (pred.top(empty) == -1).all()
    pair = read_prefix(prefix, torch.tensor([[1, -1], [-1, 1]]))
    stale = pair.tokens.clone()
    stale[~pair.valid] = prefix[:, -16:].reshape(-1)
    model = random_model(Relay())
    assert torch.equal(model(pair).address, model(pair._replace(tokens=stale)).address)


def test_duplicate_sum_and_fallback():
    pair = Pair(
        torch.zeros(1, N, dtype=torch.long),
        torch.arange(32).reshape(1, 2, N),
        torch.tensor([[4, 2]]),
    )
    pair.tokens[0, 1, 3] = 9
    mass = torch.zeros(1, 2, 32)
    mass[0, 0, [9, 19, 21]] = torch.tensor([0.29, 0.25, 0.35])
    mass[0, 1, 5] = 0.23
    out = Prediction(mass)
    assert out.top(pair).tolist() == [[9, -1]]
    score = likelihood(out, pair, torch.tensor([[9, -1]]))
    torch.testing.assert_close(score, torch.tensor([[0.54, 0.77]]))


def test_no_untrained_slot_emission():
    m = Relay()
    cases = batch(88002, "chain")
    (-likelihood(m(cases.pair), cases.pair, cases.gold).log().mean()).backward()
    assert not m.emit.grad[:, :].isnan().any()
    assert m.emit.grad[4:].count_nonzero() == 0
    with torch.no_grad():
        m.emit[:4, 3] = 1.0
    out = m.eval()(cases.pair)
    assert out.address[:, 4:].count_nonzero() == 0
    assert out.address[:, :4].count_nonzero() > 0


def test_gradient_learns_both_steps_from_answers_only():
    m = Relay()
    nll = learn(m, seed=31000, steps=140, rows=24)
    assert nll["140"] < nll["1"] * 0.2
    m.eval()
    trials = cases(78000, 32)
    for name in ("direct", "update", "chain", "shift_3"):
        pair, gold, _ = trials[name]
        reply = m(pair).top(pair)
        assert int((reply[:, :4] == gold).all(-1).sum()) >= 30
    pair, gold, _ = trials["chain"]
    assert int((m(pair, no_relay=True).top(pair)[:, :4] == gold).all(-1).sum()) == 0
    a, b = trials["ambiguous_chain"], trials["ambiguous_direct"]
    assert identical(a.pair, b.pair) and (a.gold != b.gold).all()
    assert torch.equal(m(a.pair).address, m(b.pair).address)
    assert m(a.pair).address.shape == (32, SLOTS, 2 * N)


def test_model_size():
    count = lambda m: sum(x.numel() for x in m.parameters())
    assert (count(Relay()), count(Relay(monotone=True)), count(Relay(fragments=True))) == (
        1030,
        69,
        1031,
    )
    assert count(RetunedContent()) == 8195


def test_fixed_replica_long_prefix_gather_and_replay():
    from chain_pointer.receipts import synthetic_reader

    before = torch.get_rng_state()
    m = synthetic_reader()
    assert torch.equal(torch.get_rng_state(), before)
    assert not any(p.requires_grad for p in m.parameters())
    pair, targets, _ = batch(902704, "chain", rows=256, layout="unseen", high=True)
    output = m(pair)
    assert torch.equal(output.top(pair)[:, :4], targets)
    assert not output.address[:, 4:].count_nonzero()
    # A distant pair in a clean synthetic 524K prefix tests index handling only.
    # This makes no claim about long-context retrieval.
    prefix = torch.zeros(1, 524288, dtype=torch.long)
    pages = prefix.view(1, -1, N)
    positions = torch.tensor([[1, pages.size(1) - 2]])
    if pair.positions[0, 0] > pair.positions[0, 1]:
        positions = positions.flip(1)
    pages[0, positions[0]] = pair.tokens[0]
    pages[0, -1] = pair.visible[0]
    assembled = read_prefix(prefix, positions)
    torch.testing.assert_close(m(assembled).address, output.address[:1])


def test_frozen_predecessor_repeats_shift_failure():
    from content_reader import FrozenReader

    samples = cases(79000, 32)
    reference = FrozenReader()
    for i in range(5):
        pair, target, _ = samples[f"shift_{i}"]
        y = reference(pair.visible, pair.tokens, pair.valid).top()[0]
        assert int((y[:, :4] == target).all(-1).sum()) == (32 if i == 0 else 0)


def test_negative_overlap_competes_with_abstention():
    from chain_pointer.receipts import synthetic_reader

    m = synthetic_reader()
    examples = cases(80001, 32)
    chain = examples["ambiguous_chain"]
    natural = examples["ambiguous_direct"]
    out = m(chain.pair).top(chain.pair)[:, :4]
    alternate = m(natural.pair).top(natural.pair)[:, :4]
    assert torch.equal(out, alternate)
    assert not ((out == chain.gold).all(-1) & (alternate == natural.gold).all(-1)).any()
