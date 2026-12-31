"""Small CPU references. Neither the recursion nor the dense readout uses the optimizer."""

import math


def _sequential(nll, fixed=False):
    """Ordinary probability arithmetic, renormalized after each observed symbol."""
    import torch

    prior = torch.full_like(nll[..., 0, :], 0.5, dtype=torch.float64)
    weights, costs = [], []
    for loss in nll.double().unbind(-2):
        weights.append(prior.log())
        joint = prior * (-loss).exp()
        evidence = joint.sum(-1)
        costs.append(-evidence.log())
        if not fixed:
            prior = joint / evidence.unsqueeze(-1)
    return torch.stack(weights, -2), torch.stack(costs, -1)


def _close(observed, expected, *, atol=3e-5, rtol=3e-6):
    import torch

    # Compare the actual quantized inputs against an independent FP64 calculation.
    if observed.dtype == torch.bfloat16:
        atol, rtol = 0.004, 0.005
    torch.testing.assert_close(observed.double(), expected.double(), atol=atol, rtol=rtol)


def test_sequential_partial_answers_bound_and_reset():
    import torch
    from cue_mixture import block_loss, losses, posterior

    gen = torch.Generator().manual_seed(1739)
    raw = 6 * torch.rand((2, 3, 32, 2), generator=gen, dtype=torch.float64)
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        x = raw.to(dtype)
        for fixed in (False, True):
            weights, costs = _sequential(x, fixed)
            _close(posterior(x, fixed=fixed), weights)
            _close(losses(x, fixed=fixed), costs)
        _close(losses(x)[..., 0], losses(x, fixed=True)[..., 0])
        for length in (1, 3, 4, 31, 32):
            prefix = x[..., :length, :]
            total = block_loss(prefix)
            reference = _sequential(prefix)[1].sum(-1)
            _close(total, reference)
            _close(losses(prefix).sum(-1), reference)
            best = prefix.double().sum(-2).amin(-1)
            # Allow one final rounding of the bound to the output type.
            upper = (best + math.log(2)).to(total.dtype).double()
            assert (total.double() <= upper + 5e-5).all()
        # A single block has no leading axes. It retains no state from its neighbors.
        _close(block_loss(x[1, 2]), _sequential(x[1, 2])[1].sum())
        _close(posterior(x[1, 2]), posterior(x)[1, 2])


def test_no_current_or_future_token_in_weights():
    import torch
    from cue_mixture import losses, posterior

    x = torch.rand(2, 32, 2, generator=torch.Generator().manual_seed(91))
    for t in (0, 1, 15, 31):
        altered = x.clone()
        altered[:, t:] = torch.tensor([100.0, 0.0])
        assert torch.equal(posterior(x)[:, : t + 1], posterior(altered)[:, : t + 1])
        assert torch.equal(losses(x)[:, :t], losses(altered)[:, :t])
    x.requires_grad_()
    derivative = torch.autograd.grad(posterior(x)[0, 4, 0], x)[0]
    assert derivative[0, :4].abs().sum() > 0
    assert not derivative[0, 4:].any() and not derivative[1].any()


def test_recovery_from_extreme_odds_is_not_a_per_position_oracle():
    import torch
    from cue_mixture import block_loss, losses, posterior

    # At slot 1 the B prior underflows in probability space. Its contribution
    # nevertheless equals A's, and both hypotheses must recover at slot 2.
    x = torch.tensor([[0.0, 1024.0], [1024.0, 0.0]] * 2)
    bit = math.log(2)
    _close(posterior(x), torch.tensor([[-bit, -bit], [0.0, -1024.0]] * 2))
    _close(losses(x), torch.tensor([bit, 1024.0 - bit] * 2), atol=1e-4, rtol=0)
    _close(losses(x, fixed=True), torch.full((4,), bit))
    _close(block_loss(x), torch.tensor(2048.0))


def test_gradients_include_updating_the_weights_and_exact_ties():
    import torch
    from cue_mixture import block_loss, losses

    x = torch.rand(3, 7, 2, generator=torch.Generator().manual_seed(55), dtype=torch.float64)
    x[0].fill_(1.0)
    x.requires_grad_()

    def gradient(value):
        return torch.autograd.grad(value.sum(), x)[0]

    # Nonuniform outer weights keep the test sensitive to a detached posterior.
    scale = torch.linspace(0.3, 1.7, 7)
    for fixed in (False, True):
        expected = _sequential(x, fixed)[1]
        _close(gradient(scale * losses(x, fixed=fixed)), gradient(scale * expected))
    actual = gradient(block_loss(x))
    _close(actual, gradient(_sequential(x)[1]))
    _close(actual[0], torch.full_like(actual[0], 0.5))


def _dense(terms, logits, ids):
    """Materialize a small shared vocabulary and sum every occurrence of each ID."""
    import torch

    base = logits.double().softmax(-1) * terms.log_keep.double().exp().unsqueeze(-1)
    source = (terms.log_copy.double().unsqueeze(-1) + terms.pointer.double()).exp()
    return torch.scatter_add(base, -1, ids, source)


def test_fused_logits_target_likelihood_and_gradients_with_padding():
    import torch
    from architecture.copy_read import Terms
    from cue_mixture import block_loss, fuse, losses, posterior

    gen = torch.Generator().manual_seed(6039)
    shape = (2, 2, 5)
    params = tuple(
        torch.randn(*dims, generator=gen, requires_grad=True)
        for dims in ((*shape, 11), (2, *shape, 32), (2, *shape))
    )
    vocab, pointer, gate = params
    # Shared source IDs include repeated zero, a legitimate ID also used to pad.
    ids = torch.randint(0, 5, (*shape[:2], 1, 32), generator=gen)
    ids[..., :2] = 0
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, 0] = False
    valid[0, 1, ..., 8:] = False
    ids = ids.masked_fill(~valid, 0).expand(*shape, 32)
    present = valid.any(-1).expand(shape)

    def terms(scores, z):
        return Terms(
            scores.masked_fill(~valid, -1e30).log_softmax(-1),
            torch.where(present, torch.nn.functional.logsigmoid(-z), 0.0),
            torch.where(present, torch.nn.functional.logsigmoid(z), -torch.inf),
        )

    a, b = (terms(s, z) for s, z in zip(pointer, gate, strict=True))
    channels = torch.stack([_dense(p, vocab, ids) for p in (a, b)], -2)
    # Some targets can only be read from the vocabulary, others have several sources.
    y = torch.tensor([0, 10, 2, 0, 9]).expand(shape)
    x = -channels.gather(-1, y[..., None, None].expand(*shape, 2, 1)).squeeze(-1).log()
    ref_weights, ref_loss = _sequential(x)
    reference = (channels * ref_weights.exp().unsqueeze(-1)).sum(-2)
    merged = fuse(a, b, posterior(x.float()))
    assert isinstance(merged, Terms) and merged.pointer.shape == ids.shape
    assert merged.log_copy.shape == merged.log_keep.shape == shape
    assert torch.isneginf(merged.log_copy[~present]).all()
    _close(merged.pointer[present].logsumexp(-1), torch.zeros_like(merged.log_copy[present]))
    actual = _dense(merged, vocab, ids)
    _close(actual.sum(-1), torch.ones(shape), atol=2e-6)
    _close(actual, reference, atol=2e-6)
    dense_loss = -actual.gather(-1, y.unsqueeze(-1)).squeeze(-1).log()
    _close(dense_loss, ref_loss)
    _close(losses(x.float()), ref_loss)
    _close(block_loss(x.float()), ref_loss.sum(-1))
    grads = torch.autograd.grad(dense_loss.sum(), params, retain_graph=True)
    expected = torch.autograd.grad(ref_loss.sum(), params)
    for got, want in zip(grads, expected, strict=True):
        assert got.isfinite().all()
        _close(got, want, atol=3e-6, rtol=2e-5)


def test_fusion_retains_a_rare_branch_in_log_space():
    import torch
    from architecture.copy_read import Terms
    from cue_mixture import fuse

    pointer = torch.full((2, 32), -math.log(32))
    rare, common = torch.full((2,), -1024.0), torch.zeros(2)
    a = Terms(pointer, common, rare)
    b = Terms(pointer, rare, common)
    result = fuse(a, b, torch.tensor([[0.0, -1024.0], [-1024.0, 0.0]]))
    tiny = math.log(2) - 1024
    _close(result.log_copy, torch.tensor([tiny, 0.0]), atol=1e-4, rtol=0)
    _close(result.log_keep, torch.tensor([0.0, tiny]), atol=1e-4, rtol=0)
