"""Offline arithmetic check that excludes exact pages before FP64 aggregation."""

import math
import torch
import model as block
from donor_65.members import require
from .state import PAGE, cutoff


def enumerate_states(keys, values, pos, selected):
    """Independent slow oracle. No production rolling sum or global subtraction."""
    require(
        keys.start == values.start == 0
        and [x.shape for x in keys.chunks] == [x.shape for x in values.chunks],
        "unmatched archive",
    )
    first = keys.chunks[0]
    b, _, h, _, d = first.shape
    q = len(pos)
    require(0 < int(pos[0]) <= int(pos[-1]) <= keys.size(1), "position outside prefix")
    start = cutoff(int(pos[0]))
    require(cutoff(int(pos[-1])) == start, "mixed cuts")
    numerator = torch.zeros(b, q, 2, h, 2 * d, d + 1, dtype=torch.float64)
    counts = torch.zeros(b, q, 2, dtype=torch.long)
    offset = 0
    for ck, cv in zip(keys.chunks, values.chunks, strict=True):
        for k, v in zip(ck.split(64, 1), cv.split(64, 1), strict=True):
            size = k.size(1)
            if offset >= int(pos[-1]):
                break
            p = torch.arange(offset, offset + size)
            # A legal background page predates the latest page, and is neither promotion.
            keep = (p < pos[None, :, None] - 1) & (selected[:, :, :, None] != p).all(2)
            membership = torch.stack([keep & (p >= start), keep & (p < start)], dim=2)
            counts += membership.long().sum(3) * PAGE
            with block.fp32(k):
                feature = block.phi(k).double()
                value = torch.cat(
                    [v.double(), torch.ones_like(v[..., :1], dtype=torch.float64)],
                    dim=-1,
                )
                per = feature.transpose(-1, -2) @ value
                tmp = torch.bmm(
                    membership.reshape(b, 2 * q, size).double(), per.flatten(2)
                )
                numerator += tmp.reshape_as(numerator)
            offset += size
    return numerator, counts, start


def reference(oracle, rule):
    sums, counts, boundary = oracle
    local, remote = sums.unbind(2)
    fraction = 1.0
    if boundary and rule == "recent":
        fraction = 0.0
    elif boundary and rule == "capped":
        fraction = min(1.0, 16384 / (16 * boundary))
    g = counts.sum(2)
    normalizer = counts[:, :, 0] + fraction * counts[:, :, 1].double()
    require((normalizer > 0).all(), "empty reference")
    volume = (g / normalizer)[..., None, None, None]
    return (local + fraction * remote) * volume, g


def compare(oracle, rule, bank):
    x, counts = reference(oracle, rule)
    require(torch.equal(counts, bank[-1]), "unaligned weighted count")
    observed = bank[0].double()
    require(
        x.shape == observed.shape
        and torch.isfinite(observed).all()
        and torch.isfinite(x).all(),
        "nonfinite bank",
    )
    peak = float((x - observed).abs().max())
    errors = {}
    for name, s in (("mass", slice(-1, None)), ("values", slice(None, -1))):
        truth = x[..., s]
        scale = truth.abs().amax((-2, -1))
        delta = (truth - observed[..., s]).abs().amax((-2, -1))
        require(
            (delta <= 2e-6 + 2e-5 * scale).all(), "FP64 background reference mismatch"
        )
        errors[name] = float((delta / scale.clamp_min(0.1)).max())
    count_error = float(
        (
            observed[..., -1].sum(-1) / math.sqrt(observed.size(-2))
            - counts.double()[:, :, None]
        )
        .abs()
        .max()
    )
    return dict(peak=peak, normalized=errors, count_error=count_error)
