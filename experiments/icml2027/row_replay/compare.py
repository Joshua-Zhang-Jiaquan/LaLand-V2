"""Whole-mapping CPU comparisons for generated replay diagnostics."""

import math
from collections.abc import Mapping

import torch


_CHUNK = 65536
_BITS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_ALLOWED = {
    torch.bool,
    torch.float32,
    torch.bfloat16,
    torch.uint8,
    torch.uint16,
    torch.uint32,
    torch.uint64,
    *_BITS.values(),
}


def _flat(t):
    t = t.reshape(-1).resolve_neg()
    # A singleton or expanded input can still have a non-unit element stride.
    return t if t.stride(0) == 1 else t.clone(memory_format=torch.contiguous_format)


def _chunks(x, y):
    # Splitting before flattening avoids a full copy for transposes and expanded views.
    if x.numel() <= _CHUNK:
        yield _flat(x), _flat(y)
        return
    axis = next(i for i, n in enumerate(x.shape) if n > 1)
    step = max(1, _CHUNK * x.size(axis) // x.numel())
    for start in range(0, x.size(axis), step):
        n = min(step, x.size(axis) - start)
        yield from _chunks(x.narrow(axis, start, n), y.narrow(axis, start, n))


def _large_delta(x, y, unsigned):
    # Subtract the high and low words separately. FP64 conversion alone can hide
    # a unit difference above 2**53, and signed subtraction can overflow.
    mask = 2**32 - 1
    a, b = x >> 32, y >> 32
    if unsigned:
        a, b = a & mask, b & mask
    return (a - b).double() * 2**32 + ((x & mask) - (y & mask)).double()


def _valid(t):
    return (
        isinstance(t, torch.Tensor)
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and not t.is_nested
        and t.dtype in _ALLOWED
        and t.numel() > 0
    )


def metrics(reference, trial):
    """Compare active tensor pairs as one vector. Count shared None entries separately.

    Exactness uses element bits in logical order. Signed zeros differ in bits but
    have zero numerical distance. Undefined ratios and cosines are JSON nulls.
    """
    if (
        not isinstance(reference, Mapping)
        or not isinstance(trial, Mapping)
        or reference.keys() != trial.keys()
        or not all(isinstance(k, str) and k for k in reference)
    ):
        raise ValueError("expected matching tensor names")
    used = unused = elements = different = changed = 0
    maximum = 0.0
    sums = []
    for key in sorted(reference):
        x, y = reference[key], trial[key]
        if x is None and y is None:
            unused += 1
            continue
        if not _valid(x) or not _valid(y) or x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("expected matching nonempty CPU tensors and unused entries")
        used += 1
        elements += x.numel()
        count = 0
        bits = _BITS[x.element_size()]
        for left, right in _chunks(x.detach(), y.detach()):
            a, b = left.view(bits), right.view(bits)
            count += (a != b).count_nonzero().item()
            u, v = left.double(), right.double()
            uu, vv = u.dot(u).item(), v.dot(v).item()
            if not math.isfinite(uu + vv):
                raise ValueError("nonfinite tensor")
            delta = _large_delta(a, b, left.dtype == torch.uint64) if bits == torch.int64 else u - v
            maximum = max(maximum, delta.abs().max().item())
            sums.append((uu, vv, u.dot(v).item(), delta.dot(delta).item()))
        different += int(count > 0)
        changed += count
    if not used:
        raise ValueError("no active tensors")
    xx, yy, xy, dd = (math.fsum(column) for column in zip(*sums))
    relative = math.sqrt(dd / xx) if xx else (None if dd else 0.0)
    cosine = None
    if xx and yy:
        cosine = max(-1.0, min(1.0, xy / math.sqrt(xx * yy)))
    return dict(
        tensors=used,
        unused=unused,
        elements=elements,
        different_tensors=different,
        different_elements=changed,
        max_absolute=maximum,
        relative_l2=relative,
        cosine=cosine,
        exact=changed == 0,
    )
