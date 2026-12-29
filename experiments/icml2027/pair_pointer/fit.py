"""Synthetic final-answer cross entropy on one supplied pair."""

import torch
from chain_pointer.reader import likelihood
from .fixtures import make
from .reader import Companion


def fit(seed, *, steps=400, rows=32):
    model = Companion()
    learned = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(learned, lr=0.055, betas=(0.9, 0.95), weight_decay=0.0)
    history = {}
    for j in range(steps):
        q = make(seed + j, rows=rows)
        result = model(q.pair)
        nll = -likelihood(result, q.pair, q.gold).clamp_min(1e-24).log().mean()
        opt.zero_grad(set_to_none=True)
        nll.backward()
        torch.nn.utils.clip_grad_norm_(learned, 1.0, error_if_nonfinite=True)
        opt.step()
        if j in (0, 49, 99, 199, steps - 1):
            history[str(j + 1)] = float(nll.detach())
    return model.eval(), history
