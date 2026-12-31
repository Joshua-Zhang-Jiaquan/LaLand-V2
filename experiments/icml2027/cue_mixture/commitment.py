"""A pure-pointer alignment hypothesis with one scalar of posterior state."""

import torch
from torch.nn import functional as F

from architecture.copy_read import Terms
from data import check
from . import block_loss, losses, heads

MODES = ("commitment", "fixed_commitment", "literal")


def pure(term):
    return Terms(
        term.pointer,
        torch.full_like(term.log_keep, -torch.inf),
        torch.zeros_like(term.log_copy),
    )


def pointer_logp(term, ids, valid, y):
    """Zero likelihood for an absent token. Avoid a singular logsumexp backward."""
    matches = (ids == y[..., None]) & valid
    values = term.pointer.masked_fill(~matches, -1.0e30)
    return torch.logsumexp(values, -1).masked_fill(~matches.any(-1), -torch.inf)


def cost(base_cost, term, ids, valid, y, *, fixed=False):
    """Per-slot costs under a conditional pure pointer with a full-vocabulary base."""
    x = torch.stack([base_cost, -pointer_logp(term, ids, valid, y)], -1)
    return losses(x, fixed=fixed), None if fixed else block_loss(x)


def full_blocks(m, h, read, labels, vocab_nll):
    """Fully supervised 32-token blocks only. Never treat response padding as a target."""
    check(
        h.shape[:-1] == labels.shape == vocab_nll.shape
        and h.ndim == 4
        and labels.size(2) == 32,
        "invalid teacher shape",
    )
    gate, a, b = heads.channels(m, h, read, labels)
    inds = read.ids.unsqueeze(2)
    valid = read.valid.unsqueeze(2)
    base = -heads.target(a, inds, valid, labels, -vocab_nll)
    z = torch.stack([base, -pointer_logp(b, inds, valid, labels)], -1)
    return torch.where(gate, block_loss(z), base.sum(-1))


@torch.inference_mode()
def generate(m, prepared, modes=MODES):
    """Use the visible answer prefix only. Never update hypotheses across blocks."""
    check(not m.training and modes and set(modes) <= set(MODES), "wrong modes")
    read = prepared[2][5]
    check(read.ids.shape == (1, 1, 32), "single query required")
    initial = torch.zeros(1, device=read.ids.device)
    paths = {name: ((), initial, ()) for name in modes}
    for k in range(4):
        groups = {}
        for mode, (prefix, odds, probabilities) in paths.items():
            groups.setdefault(prefix, []).append((mode, odds, probabilities))
        for prefix, names in groups.items():
            y = read.ids.new_full((1, 1, 32), m.cfg.mask_id)
            y[0, 0, :k] = y.new_tensor(prefix)
            h, _, mass = m.denoise(y, y.new_ones((1, 1)), *prepared)
            check(torch.isfinite(mass).all(), "nonfinite memory")
            active, a, b = heads.channels(m, h, read, y)
            a, b = heads.at(a, k), heads.at(b, k)
            vocab = F.log_softmax(m.logits(h[:, 0, k]).float(), dim=-1)
            for name, odds, probabilities in names:
                ptr = a if name == "literal" else b
                score = heads.mix(
                    a, pure(ptr), odds, active[:, 0], name == "fixed_commitment"
                )
                token, lp = heads.choose(vocab, read, score)
                check(
                    torch.isfinite(lp).all() and 0 <= int(token) < m.cfg.text_vocab,
                    "invalid commitment",
                )
                base = heads.target(
                    a,
                    read.ids[:, 0],
                    read.valid[:, 0],
                    token,
                    vocab.gather(-1, token[:, None]).squeeze(-1),
                )
                proposal = pointer_logp(ptr, read.ids[:, 0], read.valid[:, 0], token)
                # Once a token has zero likelihood the pure source remains impossible.
                updated = odds + (proposal - base)
                paths[name] = (
                    prefix + (int(token),),
                    updated,
                    probabilities + (min(1.0, float(lp.exp())),),
                )
    result = {
        k: dict(ids=list(p), confidence=z[0], probabilities=list(z))
        for k, (p, _, z) in paths.items()
    }
    if {"commitment", "fixed_commitment"} <= set(paths):
        left, right = (result[k] for k in MODES[:2])
        check(
            left["ids"][0] == right["ids"][0]
            and left["confidence"] == right["confidence"],
            "first choice changed",
        )
    return result
