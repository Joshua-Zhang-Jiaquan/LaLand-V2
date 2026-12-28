"""Block floating point prototype for the single-head diffusion operator.

All payloads and exponents in a packed plan are signed bytes. BF16 is the
explicit work dtype. This is a numerical simulation, not a native INT8 kernel.
"""

from typing import NamedTuple
from contextlib import contextmanager

import torch
from torch import Tensor

WORK = torch.bfloat16


class Block8(NamedTuple):
    data: Tensor
    exponent: Tensor

    def unpack(self):
        return self.data.to(WORK) * self.exponent.to(WORK).exp2()

    def nbytes(self):
        return self.data.numel() + self.exponent.numel()


def pack(x):
    """One power-of-two scale per final-axis vector. Do not widen float inputs."""
    if x.dtype != WORK or x.ndim < 1 or x.shape[-1] == 0 or not torch.isfinite(x).all():
        raise ValueError("Expected finite BF16 vectors with a nonempty last axis")
    peak = x.abs().amax(-1, keepdim=True)
    _, exp = torch.frexp(peak)
    if (exp > 127).any():
        raise OverflowError("Value outside the supported BF16 scaling range")
    e = (exp - 7).clamp_min(-126).to(torch.int8)
    raw = (x / e.to(WORK).exp2()).round().clamp(-127, 127).to(torch.int8)
    return Block8(raw, e)


def rounded(x):
    """Round to the storage grid with a straight-through gradient."""
    y = pack(x.detach()).unpack()
    return y + (x - x.detach()) if x.requires_grad else y


def _feature(x):
    d = x.new_tensor(x.shape[-1])
    return torch.cat((x.softmax(-1), (-x).softmax(-1)), dim=-1) * (d / 2).sqrt()


def _tree_sum(x, round_reductions=False):
    """Pairwise over the last axis, with BF16 tensor results at every level."""
    if round_reductions:
        x = rounded(x)
    while x.shape[-1] > 1:
        n = x.shape[-1] // 2
        s = x[..., : 2 * n : 2] + x[..., 1 : 2 * n : 2]
        x = torch.cat((s, x[..., -1:]), -1) if x.shape[-1] % 2 else s
        if round_reductions:
            x = rounded(x)
    return x.squeeze(-1)


def _mm(a, b, round_reductions):
    # Reference only. This materializes the products to expose rounding.
    return _tree_sum(a[:, None, :] * b.T[None, :, :], round_reductions)


def _validate(k, v, log_d, w, ids):
    if k.ndim != 2 or v.ndim != 2:
        raise ValueError("Use token-by-channel keys and values")
    n, d = k.shape
    if v.shape[0] != n or log_d.shape != (n, 2 * d) or w.shape != (n,):
        raise ValueError("Incompatible dimensions")
    if any(
        x.device != k.device or x.dtype != WORK or not torch.isfinite(x).all()
        for x in (k, v, log_d, w)
    ):
        raise ValueError("Use finite BF16 tensors on one device")
    if (log_d > 0).any() or (w <= 0).any():
        raise ValueError("Nonpositive log decay and positive write gates required")
    if (
        ids.ndim != 1
        or ids.device != k.device
        or ids.dtype != torch.long
        or (ids < 0).any()
        or (ids >= n).any()
        or len(ids.unique()) != len(ids)
    ):
        raise ValueError("Select distinct committed token indices")


def _round_state(z):
    # A large value must never set the scale for a small positive mass.
    return torch.cat([rounded(z[..., :-1]), rounded(z[..., -1:])], -1)


def pack_decay(log_decay):
    """Natural-log input to a signed-byte base-two log. Half-lives are exact."""
    return pack(log_decay / log_decay.new_tensor(2).log())


def _fold(k, v, log_d, w, ids, round_levels, *, base2=False):
    """Compose adjacent affine segments, excluding exact writes before summing.

    The final state for a segment is exp(log_d) * initial + z. Log decays
    combine even when selected writes are excluded. There is no running clock
    subtraction. The final column of z is the normalization mass.
    """
    _validate(k, v, log_d, w, ids)
    k, v = rounded(k), rounded(v)
    n, d = k.shape
    if n == len(ids):
        return k.new_zeros(2 * d, v.size(1) + 1), k[ids], v[ids]
    log_d = rounded(log_d if base2 else log_d / log_d.new_tensor(2).log())
    # A gate is one scalar per token. Keep its own exponent.
    weight = rounded(w[:, None]).index_fill(0, ids, 0)
    aug = torch.cat((v, torch.ones_like(v[:, :1])), dim=-1)
    z = (_feature(k) * weight).unsqueeze(-1) * aug.unsqueeze(1)
    while len(z) > 1:
        m = (len(z) // 2) * 2
        right = log_d[1:m:2]
        merged = right.exp2().unsqueeze(-1) * z[:m:2] + z[1:m:2]
        delta = log_d[:m:2] + right
        if round_levels:
            merged = _round_state(merged)
            delta = rounded(delta)
        z = torch.cat((merged, z[m:]), 0)
        log_d = torch.cat((delta, log_d[m:]), 0)
    return z[0], k[ids], v[ids]


class PackedPlan(NamedTuple):
    moment: Block8
    mass: Block8
    keys: Block8
    values: Block8

    def nbytes(self):
        return sum(x.nbytes() for x in self)


@torch.no_grad()
def prepare(keys, values, log_decay, write, selected, *, round_levels=True):
    """Build a byte-only reusable plan for one fixed set of exact tokens."""
    state, k, v = _fold(keys, values, log_decay, write, selected, round_levels)
    return _store(state, k, v)


def _store(state, k, v):
    return PackedPlan(pack(state[:, :-1]), pack(state[:, -1:]), pack(k), pack(v))


@torch.no_grad()
def prepare_packed(keys, values, log2_decay, write, selected, *, round_levels=True):
    """Use pack_decay for decay and one scalar per row for the write gates."""
    return _store(
        *_fold(
            keys.unpack(),
            values.unpack(),
            log2_decay.unpack(),
            write.unpack().squeeze(-1),
            selected,
            round_levels,
            base2=True,
        )
    )


def _read(
    state, k, v, q, ak, av, log_c, round_reductions=False, split_probabilities=True
):
    if (
        q.ndim != 2
        or log_c.shape != (len(q),)
        or ak.ndim != 2
        or av.ndim != 2
        or len(ak) != len(av)
    ):
        raise ValueError("Invalid query, active block or calibration dimensions")
    if not len(k) + len(ak):
        raise ValueError("At least one exact key is required")
    q = rounded(q)
    keys = torch.cat((k, rounded(ak)))
    values = torch.cat((v, rounded(av)))
    scores = _mm(q, keys.T, round_reductions) / q.new_tensor(q.shape[-1]).sqrt()
    features = _feature(q)
    if round_reductions:
        features = rounded(features)
        scores = rounded(scores)
    linear = _mm(features, state, round_reductions)
    mass = linear[:, -1:]
    if (mass < 0).any() or not torch.isfinite(linear).all():
        raise ArithmeticError("Invalid residual state")
    # When all surviving linear mass underflows to zero use the exact path.
    # No 0/0 and no log of zero in the backward graph.
    safe = torch.where(mass > 0, mass, 1)
    background = (safe.log() + rounded(log_c[:, None])).masked_fill(
        mass == 0, -torch.inf
    )
    probs = torch.cat((background, scores), -1).softmax(-1)
    if round_reductions:
        # The background can take almost all the probability. Avoid making
        # each small exact weight share its large quantization interval.
        probs = (
            torch.cat((rounded(probs[:, :1]), rounded(probs[:, 1:])), dim=-1)
            if split_probabilities
            else rounded(probs)
        )
    result = probs[:, :1] * (linear[:, :-1] / safe) + _mm(
        probs[:, 1:], values, round_reductions
    )
    return result


@torch.no_grad()
def read(
    plan,
    query,
    active_keys,
    active_values,
    log_scale,
    *,
    round_reductions=True,
    split_probabilities=True,
):
    """Read from packed state and packed activations, returning packed outputs."""
    return pack(
        _read(
            torch.cat([plan.moment.unpack(), plan.mass.unpack()], -1),
            plan.keys.unpack(),
            plan.values.unpack(),
            query.unpack(),
            active_keys.unpack(),
            active_values.unpack(),
            log_scale.unpack().squeeze(-1),
            round_reductions,
            split_probabilities,
        )
    )


def training_read(
    k, v, log_d, w, ids, q, ak, av, log_c, *, round_levels=True, round_reductions=True
):
    """Fake-quantized training proxy with BF16 input gradients. No optimizer."""
    state, keys, values = _fold(k, v, log_d, w, ids, round_levels)
    return rounded(
        _read(
            _round_state(state),
            keys,
            values,
            q,
            ak,
            av,
            log_c,
            round_reductions=round_reductions,
        )
    )


def route(scores, valid):
    """Rank candidates from byte scores and normalize legal pairs in BF16."""
    from reference import pair_policy

    x = scores.unpack()
    pairs, logp = pair_policy(x, valid)
    best = pairs[logp.argmax(-1)]
    return best, pack(logp.exp())


@contextmanager
def byte_checkpoints():
    """Quantize finite BF16 activations saved for backward. Keep indices exact."""

    def save(x):
        if not x.is_floating_point():
            return x
        if x.dtype != WORK:
            raise ValueError("Unexpected floating activation above BF16")
        if not x.numel():
            return (None, x.shape, x.device)
        # Save the softmax zero-mass sentinel separately when necessary.
        if torch.isnan(x).any() or torch.isposinf(x).any():
            raise ArithmeticError("Invalid activation")
        sentinel = torch.isneginf(x)
        has_neg = bool(sentinel.any())
        return (
            pack(
                x.masked_fill(sentinel, 0)
                if x.ndim
                else x.view(1).masked_fill(sentinel, 0)
            ),
            x.shape,
            sentinel if has_neg else None,
        )

    def load(item):
        if isinstance(item, Tensor):
            return item
        data, shape, extra = item
        if data is None:
            return torch.empty(shape, dtype=WORK, device=extra)
        x = data.unpack().view(shape)
        return x if extra is None else x.masked_fill(extra, -torch.inf)

    with torch.autograd.graph.saved_tensors_hooks(save, load):
        yield
