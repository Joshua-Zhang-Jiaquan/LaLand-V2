"""Synthetic-only proposal for isolating seed drift during persistent prefix commitment."""

import torch

from evaluation import linked
from .online import build, example


@torch.no_grad()
def rebuild(m, pieces, seed=None):
    """Rebuild one clean history with the original cuts, holding the per-row seed fixed."""
    state = None
    for part in pieces:
        assert part.ndim == 2 and part.size(0) == 1 and part.size(1) % 32 == 0
        if seed is None:
            state = m.commit(part, state)
        else:
            state = m.commit(part, state, seeds=seed)
    return state


@torch.no_grad()
def paired(m, pieces, r):
    """Two clean prefills. Same read seed, lexical route and generation schedule."""
    default = rebuild(m, pieces)
    aligned = rebuild(m, pieces, r)
    explicit = rebuild(m, pieces, 42)
    for name in ("last", "prior", "full"):
        assert torch.equal(getattr(default, name), getattr(aligned, name))
    if default.latent is not None:
        assert torch.equal(default.latent, explicit.latent)
    for name in ("copy_ids", "keys", "values"):
        assert torch.equal(getattr(default, name).dense(), getattr(aligned, name).dense())
    old, route = linked._read(m, default, r, "learned")
    new, other = linked._read(m, aligned, r, "learned")
    assert route == other
    y, logits, _ = linked._predict(m, old, r)
    z, paired, _ = linked._predict(m, new, r)

    def drift(left, right):
        return float((left - right).abs().max()) if left is not None else 0.0

    return (
        old,
        new,
        dict(
            latent=drift(default.latent, aligned.latent),
            plan=drift(old[1], new[1]),
            first_logits=drift(logits, paired),
            different_tokens=int((y != z).sum()),
        ),
    )


@torch.no_grad()
def seed_effect(key):
    m = build(key).eval()
    x = example(m)[0][0][:1]
    results = []
    for q, boundaries in enumerate(((0, 128), (0, 128, 192))):
        r = 210000 + 100 * 1 + q
        slices = [x[:, a:b] for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
        old, new, stats = paired(m, slices, r)
        # Targets remain unavailable to both prefills and both preparations.
        target = x[0, boundaries[-1] : boundaries[-1] + 4]
        a, b = [linked._score(m, prepared, r, target, None) for prepared in (old, new)]
        stats["causal_nll_delta"] = b["causal_nll"] - a["causal_nll"]
        results.append(stats)
    return results
