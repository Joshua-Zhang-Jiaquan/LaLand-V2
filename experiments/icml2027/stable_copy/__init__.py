"""Training-only CPU reference for a two-level vocabulary normalization."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from architecture.copy_read import CopyHead
from confirmation_training.binding import bind
from copy_state import check

LIMIT = 0.00002
TILE = 1024


def normalize(scores, dim=-1):
    """FP32 centered, grouping the vocabulary in contiguous runs of 1,024."""
    check(
        scores.device.type == "cpu"
        and scores.dtype == torch.float32
        and scores.ndim == 2
        and dim in (-1, 1)
        and min(scores.shape) > 0,
        "expected a CPU FP32 vocabulary matrix",
    )
    centered = scores - scores.amax(1, keepdim=True)
    masses = centered.exp()
    padding = (-scores.size(1)) % TILE
    if padding:
        masses = F.pad(masses, (0, padding), value=0.0)
    norm = masses.reshape(len(scores), -1, TILE).sum(-1).sum(-1, keepdim=True).log()
    check(torch.isfinite(norm).all(), "invalid logits or normalizer")
    return centered - norm


# Private binding. The original duplicate-ID assembly and public method are untouched.
combine = bind(CopyHead.combine, F=SimpleNamespace(log_softmax=normalize))


def select(logp, labels):
    return logp.gather(-1, labels[:, None]).squeeze(-1)


def evaluate_tile(head, logits, h, read, mask, y):
    """Same BF16 output logits for both normalization paths."""
    exact = select(logits.double().log_softmax(-1), y)
    approximate = select(normalize(logits.float()), y)
    old = head.combine(logits, h, read, mask)
    original = select(old.float().log_softmax(-1), y)
    del old
    assembled = combine(head, logits, h, read, mask)
    dense = select(normalize(assembled.float()), y)
    return exact, approximate, -dense.double(), -original.double()


def errors(reference, target, dense, original):
    for x in (target, dense, original):
        check(
            x.shape == reference.shape
            and x.dtype == torch.float64
            and torch.isfinite(x).all(),
            "nonfinite or unmatched output",
        )
    check(
        target.min() >= -1.0e-6 and dense.min() >= -1.0e-6,
        "negative likelihood",
    )
    records = {
        "target": (target - reference).abs(),
        "dense": (dense - reference).abs(),
        "mutual": (target - dense).abs(),
        "original": (original - reference).abs(),
    }
    result = {k: float(v.max()) for k, v in records.items()}
    result["original_exceedances"] = int((records["original"] > 0.0002).sum())
    return result
