"""Untimed, current-slot-only fingerprints for aligned comparisons in one thread."""

from contextlib import contextmanager
from hashlib import sha256

import torch

from read_time_131 import Session as Native, check


_PARTS = ("qkv", "out", "gate_up", "down")


def _labels(layers):
    return tuple(
        f"body.{i}.{name}.{edge}"
        for i in range(layers)
        for name in _PARTS
        for edge in ("input", "output")
    )


def _digest(x, slot):
    # The native projection sees all 32 slots. Incremental calls see only
    # the new slot, or a clamped prefix ending with the current slot.
    check(
        x.device.type == "cpu"
        and x.ndim == 4
        and x.shape[:2] == (1, 1)
        and x.size(2) in (32, 1, slot + 1)
        and x.dtype in (torch.float32, torch.bfloat16),
        "unexpected projection layout",
    )
    row = x[0, 0, slot if x.size(2) == 32 else -1].detach().contiguous()
    h = sha256(f"{row.dtype}|{row.numel()}|".encode("ascii"))
    h.update(memoryview(row.view(torch.uint8).numpy()))
    return h.hexdigest()


@contextmanager
def trace(net, session):
    """Record eight ordered hex digests per layer per accepted decision.

    Arm hooks only after prefill. Consume one session synchronously inside
    this scope. No token IDs, activations or model objects enter records.
    """
    check(
        isinstance(session, Native) and session.reader.base.net._net is net and not net.training,
        "expected matching eval-mode F2 session",
    )
    labels = _labels(len(net.body))
    offset = session.count
    initial = session.reader.base.position
    records = []
    handles = []

    def observe(i, name):
        prefix = f"body.{i}.{name}."

        def record(module, args, output):
            pos = session.count - offset
            check(session.reader.base.position == initial + pos, "unexpected neural position")
            if i == 0 and name == "qkv":
                check(len(records) == pos, "unexpected second projection")
                records.append({})
            check(pos >= 0 and len(records) == pos + 1, "unexpected projection index")
            item = records[-1]
            check(
                len(item) < len(labels) and labels[len(item)] == prefix + "input",
                "unexpected projection order",
            )
            slot = (initial + pos) % 32
            item[prefix + "input"] = _digest(args[0], slot)
            item[prefix + "output"] = _digest(output, slot)

        return record

    try:
        for i, layer in enumerate(net.body):
            for name in _PARTS:
                handles.append(getattr(layer, name).register_forward_hook(observe(i, name)))
        yield records
        check(
            len(records) == session.count - offset and all(tuple(r) == labels for r in records),
            "incomplete trace",
        )
    finally:
        for handle in handles:
            handle.remove()


def first_change(left, right):
    """First projection boundary with a different current-row fingerprint."""
    labels = _labels(len(left) // 8)
    check(
        labels
        and tuple(left) == tuple(right) == labels
        and all(
            type(v) is str and len(v) == 64 and not set(v) - set("abcdef0123456789")
            for r in (left, right)
            for v in r.values()
        ),
        "invalid ordered trace",
    )
    return next((k for k in labels if left[k] != right[k]), None)
