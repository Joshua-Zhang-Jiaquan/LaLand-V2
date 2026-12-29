"""Batched CPU inference reference for the byte-packed read.

Batch axes are [batch, kv_head]. Group query heads into the query length.
Provide only valid exact keys for each item, with equal lengths per batch.
"""

import torch
import low_precision as lp


def _matmul(x, y, strict):
    # Keep the same tree as the scalar reference. Avoid allocating a full
    # batch of outer products for long queries.
    def tile(a):
        products = a.unsqueeze(-2) * y.transpose(-2, -1).unsqueeze(-3)
        return lp._tree_sum(products, strict)

    size = max(1, (1 << 21) // (x.shape[0] * x.shape[1] * y.shape[-1] * x.shape[-1]))
    return torch.cat([tile(t) for t in x.split(size, -2)], -2)


@torch.no_grad()
def packed_bank(state, keys, values):
    """Pack a precomputed disjoint complement. Its last column stores mass."""
    if state.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        raise ValueError("Expected rank-four state, keys and values")
    if keys.shape[:-1] != values.shape[:-1] or state.shape != (
        *keys.shape[:2],
        2 * keys.shape[-1],
        values.shape[-1] + 1,
    ):
        raise ValueError("Incompatible bank dimensions")
    if (state[..., -1] < 0).any():
        raise ValueError("Negative background mass")
    return lp.PackedPlan(
        lp.pack(state[..., :-1]),
        lp.pack(state[..., -1:]),
        lp.pack(keys),
        lp.pack(values),
    )


def unpack_bank(plan):
    return (
        torch.cat((plan.moment.unpack(), plan.mass.unpack()), -1),
        plan.keys.unpack(),
        plan.values.unpack(),
    )


@torch.no_grad()
def read(plan, queries, active_keys, active_values, log_scales, *, strict=True):
    """Quantize BF16 inputs, evaluate grouped reads and return packed outputs."""
    state, pk, pv = unpack_bank(plan)
    if (
        queries.ndim != 4
        or queries.shape[:2] != pk.shape[:2]
        or queries.shape[-1] != pk.shape[-1]
        or log_scales.shape != (*queries.shape[:-1], 1)
        or active_keys.shape[:-1] != active_values.shape[:-1]
        or active_keys.shape[:2] != pk.shape[:2]
        or active_keys.shape[-1] != pk.shape[-1]
        or active_values.shape[-1] != pv.shape[-1]
    ):
        raise ValueError("Incompatible grouped query or active block")
    if not (pk.shape[2] + active_keys.shape[2]):
        raise ValueError("Expected at least one exact key")
    q = lp.rounded(queries)
    keys = torch.cat((pk, lp.rounded(active_keys)), -2)
    values = torch.cat((pv, lp.rounded(active_values)), -2)
    scores = (
        _matmul(q, keys.transpose(-1, -2), strict) / q.new_tensor(q.shape[-1]).sqrt()
    )
    f = lp._feature(q)
    if strict:
        scores, f = lp.rounded(scores), lp.rounded(f)
    raw = _matmul(f, state, strict)
    mass = raw[..., -1:]
    if not torch.isfinite(raw).all() or (mass < 0).any():
        raise ArithmeticError("Invalid background")
    safe = mass.masked_fill(mass == 0, 1)
    bg = (safe.log() + lp.rounded(log_scales)).masked_fill(mass == 0, -torch.inf)
    probs = torch.cat((bg, scores), -1).softmax(-1)
    a, b = probs[..., :1], probs[..., 1:]
    if strict:
        a, b = lp.rounded(a), lp.rounded(b)
    return lp.pack(a * (raw[..., :-1] / safe) + _matmul(b, values, strict))


def select(scores, ids, count=2):
    """Stable approximate rank with a certified fallback for close decisions.

    Quantize each row with invalid candidates excluded. If the top boundary
    is within twice the maximum quantization error, rerank that row using
    the original scores. Valid IDs must be unique. Return the selected IDs
    in original score order and a fallback flag per row.
    """
    if (
        scores.ndim != 2
        or scores.shape != ids.shape
        or ids.dtype != torch.long
        or not 0 < count <= scores.shape[-1]
    ):
        raise ValueError("Expected a score matrix and matching long IDs")
    valid = ids.ge(0)
    if (valid.sum(-1) < count).any():
        raise ValueError("Not enough candidates")
    clean = scores.masked_fill(~valid, 0)
    unpacked = lp.pack(clean).unpack()
    x = unpacked.masked_fill(~valid, -torch.inf)
    order = x.argsort(dim=-1, descending=True, stable=True)
    ix = order[:, :count].clone()
    fallback = torch.zeros(len(ids), device=ids.device, dtype=torch.bool)
    if count < x.shape[-1]:
        sorted_x = x.gather(1, order)
        margin = sorted_x[:, count - 1] - sorted_x[:, count]
        # Packing is monotone within a row: a strict boundary cannot invert.
        # Include a conservative near-tie band for future format changes.
        err = (clean - unpacked).abs().amax(-1)
        fallback = margin <= 2 * err
        if fallback.any():
            orig = scores[fallback].masked_fill(~valid[fallback], -torch.inf)
            ix[fallback] = orig.argsort(dim=-1, descending=True, stable=True)[:, :count]
    # Restore stable ordering even for ties confined to the selected set.
    ix = ix.sort(dim=-1).values
    final = scores.gather(1, ix).argsort(dim=-1, descending=True, stable=True)
    return ids.gather(1, ix.gather(1, final)), fallback
