"""Stage-opening subtraction diagnostic. No mutation of banks, gradients or recurrence."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

_records = ContextVar("positive_memory_checks", default=None)
MULTIPLIER = 16


@contextmanager
def sample(target):
    """Scope collection to the instrumented forward. Exclude backward recomputation."""
    token = _records.set(target)
    try:
        yield
    finally:
        _records.reset(token)


def observe(state, original, bg):
    rows = _records.get()
    if rows is None:
        return
    with torch.no_grad():
        current = state[..., -1].detach().float()
        base = original[..., -1].detach().float()
        valid = (bg > 0)[..., None, None].expand_as(current)
        finite = torch.isfinite(current) & torch.isfinite(base)
        threshold = base.abs() * (MULTIPLIER * torch.finfo(torch.float32).eps)
        rows.append(
            torch.stack(
                [
                    valid.sum(),
                    (valid & ~finite).sum(),
                    (valid & (current <= 0)).sum(),
                    (valid & ((current <= threshold) | ~finite)).sum(),
                ]
            )
        )


def summary(rows):
    if not rows:
        return None
    n, nonfinite, nonpositive, flagged = torch.stack(rows).sum(0).tolist()
    return dict(
        coordinates=n,
        nonfinite=nonfinite,
        nonpositive=nonpositive,
        flagged=flagged,
        eps_multiple=MULTIPLIER,
        batches=len(rows),
    )
