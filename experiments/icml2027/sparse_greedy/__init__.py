"""Exact greedy readout with a shared dense vocabulary and sparse additive masses."""

from typing import NamedTuple
import torch


class Choice(NamedTuple):
    ids: torch.Tensor
    log_prob: torch.Tensor


def check(valid, why):
    if not valid:
        raise ValueError(why)


def coalesce(keys, weights):
    """Sorted segmented inclusive sum in log space. Only segment ends are valid."""
    ids, order = torch.sort(keys, dim=-1, stable=True)
    values = weights.gather(-1, order)
    stride = 1
    while stride < ids.size(1):
        through = ids[:, stride:] == ids[:, :-stride]
        newer = values[:, stride:]
        joined = torch.logaddexp(values[:, :-stride], newer)
        values = torch.cat(
            (values[:, :stride], torch.where(through, joined, newer)), dim=-1
        )
        stride *= 2
    ends = torch.cat(
        (ids[:, 1:] != ids[:, :-1], torch.ones_like(ids[:, -1:], dtype=torch.bool)),
        dim=1,
    )
    return ids, values, ends


def validate(logits, keep, ids, mass, tile):
    check(
        logits.ndim == 2
        and min(logits.shape) > 0
        and logits.dtype
        in (torch.float64, torch.float32, torch.bfloat16, torch.float16),
        "vocabulary logits",
    )
    check(
        isinstance(tile, int) and not isinstance(tile, bool) and tile > 0, "tile size"
    )
    check(
        ids.dtype == torch.long
        and ids.ndim == 2
        and ids.shape == mass.shape
        and len(logits) == len(ids),
        "sparse geometry",
    )
    kind = torch.float64 if logits.dtype == torch.float64 else torch.float32
    check(
        keep.shape == (len(logits),) and mass.dtype == keep.dtype == kind,
        "log mass precision",
    )
    check(all(t.device == logits.device for t in (keep, ids, mass)), "device mismatch")
    check(((0 <= ids) & (ids < logits.shape[1])).all(), "sparse ID")
    z = torch.logaddexp(keep, torch.logsumexp(mass, dim=-1))
    eps = 1e-10 if kind == torch.float64 else 2e-5
    check((z.abs() <= eps).all(), "invalid channel mass")


@torch.inference_mode()
def choose(logits, log_keep, ids, log_mass, *, tile=8192):
    """One row per token. A masked sparse slot must have mass −inf and a legal ID.

    The vocabulary normalizer streams over bounded tiles. The sparse reduction
    keeps every copy contribution, including multiple entries for the base winner.
    This reference checks its inputs synchronously. It is not a fused GPU kernel.
    """
    validate(logits, log_keep, ids, log_mass, tile)
    hi, top = logits.max(dim=-1, keepdim=True)
    hi = hi.to(log_keep.dtype)
    normalizer = torch.zeros_like(hi)
    # Subtract before normalizing to handle offsets much larger than log(vocabulary).
    extent = min(tile, max(1, logits.shape[1] // 2))
    for raw in logits.split(extent, dim=-1):
        x = raw.to(log_keep.dtype) - hi
        normalizer.add_(x.exp_().sum(dim=-1, keepdim=True))
    check((torch.isfinite(normalizer) & (normalizer > 0)).all(), "invalid vocabulary")
    keys, weight, ends = coalesce(
        torch.cat((ids, top), dim=1),
        torch.cat((log_mass, torch.full_like(hi, -torch.inf)), dim=1),
    )
    base = (logits.gather(1, keys).to(log_keep.dtype) - hi) - normalizer.log()
    score = torch.logaddexp(log_keep[:, None] + base, weight).masked_fill(
        ~ends, -torch.inf
    )
    value, j = score.max(-1, keepdim=True)
    return Choice(keys.gather(1, j).squeeze(1), value.squeeze(1))


def from_terms(logits, read, terms, selection, *, tile=8192):
    """Use the frozen copy head's log weights without another fit or projection."""
    ids = read.ids.unsqueeze(2).expand_as(terms.pointer)[selection]
    valid = read.valid.unsqueeze(2).expand_as(terms.pointer)[selection]
    log_mass = (
        terms.pointer[selection] + terms.log_copy[selection][:, None]
    ).masked_fill(~valid, -torch.inf)
    return choose(logits, terms.log_keep[selection], ids, log_mass, tile=tile)
