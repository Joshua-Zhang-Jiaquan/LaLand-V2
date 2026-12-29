"""Paired active-slot causal scorer and independent dense probability arithmetic."""

import torch
from torch.nn import functional as F

from chain_dev import mix
from data import check
from evaluation.development import slot_logits


ARMS = ("neural", "original", "guarded", "shuffle")


def distributions(logits, ids, items, target):
    """Return dense FP64 target losses and teacher-forced winners in small chunks."""
    check(
        logits.ndim == 2
        and logits.shape[0] == len(ids) == len(target)
        and ids.shape[1] == 32
        and mix.BETA == 0.5
        and ((ids >= -1) & (ids < logits.shape[1])).all()
        and torch.isfinite(logits).all(),
        "wrong neural outputs",
    )
    check(
        tuple(items) == ARMS[1:]
        and all(
            w.dtype == torch.float64
            and w.shape == ids.shape
            and torch.isfinite(w).all()
            and bool((w >= 0).all())
            and not w[ids < 0].count_nonzero()
            and (w.sum(-1) <= 1 + 1e-12).all()
            for w in items.values()
        ),
        "invalid address support",
    )
    dense = []
    choices = []
    for i in range(0, len(ids), 2):
        chunk = slice(i, i + 2)
        probs = logits[chunk].double().softmax(-1)
        selected = []
        wins = []
        for arm in ARMS:
            q = probs
            if arm != "neural":
                weight = items[arm][chunk]
                total = weight.sum(-1, keepdim=True)
                q = probs * (1 - total / 2)
                q.scatter_add_(-1, ids[chunk].clamp_min(0), weight / 2)
            check((q.sum(-1) - 1).abs().max() < 1e-11 and (q >= 0).all(), "unnormalized prediction")
            wins.append(q.argmax(-1))
            selected.append(-q.gather(1, target[chunk, None]).squeeze(1).log())
        choices.append(torch.stack(wins, 1))
        dense.append(torch.stack(selected, 1))
    return torch.cat(dense), torch.cat(choices)


def score(ready, arms, gold):
    check(
        gold.shape == (2, 8, 32)
        and gold.dtype == torch.long
        and gold.device.type == "cpu"
        and tuple(arms) == ARMS[1:]
        and all(torch.equal(v.ids, ready.mass.ids) for v in arms.values()),
        "wrong scoring shapes",
    )
    check((gold >= 0).all() and (gold < ready.model.cfg.text_vocab).all(), "invalid scoring ID")
    y = gold[:, :, :4].flatten(0, 1)
    steps = []
    dense = []
    top = []
    for k in range(4):
        clean = gold.clone()
        clean[:, :, k:] = ready.model.cfg.mask_id
        h, _, _ = ready.model.denoise(clean, clean.new_full((2, 8), 4), *ready.prepared)
        logits = slot_logits(ready.model, h, ready.prepared[2], k).flatten(0, 1)
        steps.append(F.cross_entropy(logits, y[:, k], reduction="none").double())
        values = {key: item.value[:, k] for key, item in arms.items()}
        with torch.autocast("cpu", enabled=False):
            q, choice = distributions(logits, ready.mass.ids, values, y[:, k])
        dense.append(q)
        top.append(choice)
        del logits, h
    base = torch.stack(steps, -1)
    value = [base] + [base + item.nll_delta(y, base) for item in arms.values()]
    sparse = torch.stack(value, dim=-1)
    error = (sparse - torch.stack(dense, dim=1)).abs().amax((1, 2))
    check(torch.isfinite(sparse).all() and (error <= 5e-5).all(), "dense and sparse disagreement")
    return (
        sparse.view(2, 8, 4, 4),
        torch.stack(top, dim=1).view(2, 8, 4, 4),
        error.view(2, 8).amax(-1),
    )


def summarize(loss, choices, y, ref, error):
    check(loss.shape == choices.shape == (8, 4, 4) and y.shape == (8, 4), "incomplete document")
    idle = ref["inactive_nll"]
    by_cell = loss.sum((0, 1)).tolist()
    check(
        abs(idle + by_cell[0] - ref["native_nll"]) <= 1e-7
        and abs(idle + by_cell[1] - ref["mixed_nll"]) <= 1e-7,
        "different active loss totals",
    )
    hits = choices == y[..., None]
    top = {}
    for k, name in enumerate(ARMS):
        acc = hits[:, :, k]
        before = hits[:, :, 1]
        top[name] = dict(
            hits=int(acc.sum()),
            wins=int((acc & ~before).sum()),
            losses=int((before & ~acc).sum()),
            changed=int((choices[:, :, k] != choices[:, :, 1]).sum()),
        )
    return dict(active=by_cell, inactive=idle, top=top, max_dense_error=float(error))
