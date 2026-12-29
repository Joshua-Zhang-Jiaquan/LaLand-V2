"""Untimed measurements from isolated bindings of the two original scorer functions."""

import inspect
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

from data import check
from . import protocol as p
from .protocol import native, scorer

TRACE = np.dtype([("masked", "<f4"), ("ce", "<f4"), ("correct", "u1"), ("changed", "u1")])
SHAPE = (len(p.LENGTHS), p.BATCHES, len(p.METHODS), p.BATCH, p.SUFFIX)


def _bound(fn, **bindings):
    """Reuse bytecode with private globals. Never install hooks on shared modules."""
    base = inspect.unwrap(fn)
    f = FunctionType(
        base.__code__,
        {**base.__globals__, **bindings},
        base.__name__,
        base.__defaults__,
        base.__closure__,
    )
    f.__kwdefaults__ = base.__kwdefaults__
    return f


def call(model, x, method, suffix=p.SUFFIX):
    """Exact uninstrumented call used inside the timer."""
    if method == "native":
        return native.score_suffix(model, x, suffix)
    check(type(method) is int and method in p.METHODS, "unsupported width")
    return scorer.score_suffix(model, x, suffix, width=method)


def _restore(buffer, seq, suffix, serial):
    b = len(seq)
    blocks = suffix // 32
    count = b * suffix
    extra = b * blocks * 31 if serial else count
    check(
        all(v.ndim == 1 for v in buffer) and sum(v.numel() for v in buffer) == count + extra,
        "unexpected scorer invocation",
    )
    values = torch.cat(buffer)
    masked = values[:count].view(b, blocks, 32)
    rest = values[count:]
    if serial:
        # The first call scores the entire all-mask block. Then k=1..31 are
        # separate calls with each replica in row-major document and block order.
        causal = torch.cat((masked[:, :, :1], rest.view(31, b, blocks).permute(1, 2, 0)), 2)
    else:
        causal = rest.view_as(masked)
    return masked.flatten(1), causal.flatten(1)


@torch.no_grad()
def observe(model, x, method, suffix=p.SUFFIX):
    """Capture loss, correctness and argmax changes without saving any answer IDs."""
    tapped = []

    def metrics(logits, y):
        loss, correct = native._metrics(logits, y)
        tapped.append((loss, correct, logits.argmax(-1), y))
        return loss, correct

    block = _bound(native._block_scores, _metrics=metrics)
    serial = method == "native"
    if serial:
        run = _bound(native.score_suffix, _metrics=metrics, _block_scores=block)
        rows = run(model, x, suffix)
    else:
        check(type(method) is int and method in p.METHODS, "unsupported width")
        losses = _bound(scorer.losses, native=SimpleNamespace(_block_scores=block))
        run = _bound(scorer.score_suffix, losses=losses)
        rows = run(model, x, suffix, width=method)
    (masked, causal), (_, correct), (_, argmax), (target, y) = (
        _restore(column, x, suffix, serial) for column in zip(*tapped, strict=True)
    )
    check(
        torch.equal(target, x[:, -suffix:])
        and torch.equal(y, target)
        and torch.equal(argmax == y, correct)
        and causal.dtype == masked.dtype == torch.float32,
        "changed token order, correctness or loss precision",
    )
    trace = np.zeros((len(x), suffix), dtype=TRACE)
    for name, values in (("masked", masked), ("ce", causal), ("correct", correct)):
        trace[name] = values.cpu().numpy()
    return rows, trace, argmax


def batch(model, x, suffix=p.SUFFIX, *, on_method=None):
    results = []
    traces = []
    reference = None
    for method in p.METHODS:
        if on_method is not None:
            on_method(method)
        rows, trace, ids = observe(model, x, method, suffix)
        if reference is None:
            reference = ids
        trace["changed"] = (reference != ids).cpu().numpy()
        results.append(rows)
        traces.append(trace)
    return results, np.array(traces, dtype=TRACE)
