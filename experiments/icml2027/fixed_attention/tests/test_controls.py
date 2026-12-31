"""Generated clean histories, one block with frozen QKV and two live blocks."""

from collections import Counter
from contextlib import contextmanager
from unittest import TestCase

import numpy as np
import torch
from torch.nn import functional as F

from architecture.decoder import causal_layer
from read_incremental.tests.test_session import (
    student,
    ids,
    tiny,
    exact_state,
    observe,
    errors,
    forced,
)
from read_time_131 import Session as Native
from read_incremental import Session as Incremental
from fixed_attention import Session, KeyWidth, QueryRows, _attention, _init


class Variable(Incremental):
    __init__ = _init(keys=False, rows=False)


SHAPES = {
    "incremental": (False, False),
    "keys": (True, False),
    "rows": (False, True),
    "both": (True, True),
}


@contextmanager
def execution(bf16):
    with (
        torch.inference_mode(),
        torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16, cache_enabled=False),
    ):
        yield


def isolate(bf16):
    # Derive K,V and per-slot Q from exactly one native projection. Replay
    # every causal prefix of this block under all four shape combinations.
    net = student()
    layer = net.body[0]
    with execution(bf16):
        s = tiny(Native, net, ids(256), "D")
        s.reader.emit()
        rot, _, bank, _ = s.reader.base.read
        state, rk, rv, valid, bg = bank[:5]
        if not (bg > 0).all():
            raise AssertionError("need a live background")
        x = torch.randn(1, 1, 32, net.cfg.d_model, generator=torch.Generator().manual_seed(91))
        actual = []
        hook = layer.out.register_forward_pre_hook(lambda m, a: actual.append(a[0]))
        try:
            _, (q, k, v, log_c), _ = causal_layer(layer, x, rot, bank[:5])
        finally:
            hook.remove()
        native = actual[0].view(1, 1, 32, net.cfg.n_heads, net.cfg.dh).transpose(2, 3)
        result = {name: {"changed_slots": 0, "max_abs": 0.0} for name in SHAPES}
        for i in range(32):
            mem = (
                state,
                torch.cat((rk, k[..., :i, :]), 3),
                torch.cat((rv, v[..., :i, :]), 3),
                F.pad(valid, (0, i), value=True),
                bg,
            )
            for name, (keys, rows) in SHAPES.items():
                active = slice(i, i + 1)
                out, scale, mass = _attention(
                    layer,
                    q[..., active, :],
                    k[..., active, :],
                    v[..., active, :],
                    mem,
                    keys=keys,
                    rows=rows,
                )
                torch.testing.assert_close(scale, log_c[..., active, :], rtol=0, atol=1e-6)
                if not ((mass >= 0) & (mass <= 1)).all():
                    raise AssertionError("invalid fraction")
                delta = (out.float() - native[..., active, :].float()).abs().max().item()
                if not np.isfinite(delta):
                    raise AssertionError("nonfinite result")
                row = result[name]
                row["max_abs"] = max(delta, row["max_abs"])
                row["changed_slots"] += int(delta > 0)
        return result


@contextmanager
def body_work(net):
    work = Counter()
    handles = []

    def hook(name):
        def record(layer, args, out):
            work[name] += args[0].size(-2)

        return record

    try:
        for layer in net.body:
            for name in ("out", "gate_up", "down"):
                handles.append(getattr(layer, name).register_forward_hook(hook(name)))
        with observe(net) as counts:
            yield work, counts
    finally:
        for h in handles:
            h.remove()


def trial(key, bf16):
    net = student()
    prefix = ids(256)
    prefix[-1] = (prefix[-1] + 17) % 96
    observed = np.random.default_rng(94).integers(0, 96, 64).tolist()
    sessions = (Native, Incremental, Variable, KeyWidth, QueryRows, Session)
    with execution(bf16):
        readers = {cls: tiny(cls, net, prefix, key, 128 if key == "A" else 256) for cls in sessions}
        results = {name: {} for name in ("incremental", "KeyWidth", "QueryRows", "Session")}
        for begin in (0, 32):
            token = observed[begin : begin + 32]
            native = forced(readers[Native], token)
            for cls, name in zip(
                sessions[1:],
                ("incremental", "variable", "KeyWidth", "QueryRows", "Session"),
                strict=True,
            ):
                s = readers[cls]
                with body_work(net) as (work, queries):
                    actual = forced(s, token)
                exact_state(readers[Native].reader.base.state, s.reader.base.state)
                if cls is Incremental:
                    baseline = actual
                if cls is Variable:
                    if any(errors(baseline, actual).values()):
                        raise AssertionError("changed variable control")
                    continue
                if (
                    any(v != 32 * len(net.body) for v in work.values())
                    or queries["reads"] != 1
                    or queries["queries"] != s.n
                    or any(queries[i] != 32 for i in range(len(net.body)))
                    or s.meter != readers[Incremental].meter
                    or s.meter["block_kv_bytes"] != 0
                ):
                    raise AssertionError(
                        "expected incremental work, copied prefix and clean commit"
                    )
                for k, v in errors(native, actual).items():
                    old = results[name].get(k, 0)
                    results[name][k] = old + v if k == "argmax_changes" else max(old, v)
        return results


class Controls(TestCase):
    def test_frozen_qkv(self):
        for bf16 in (False, True):
            modes = isolate(bf16)
            self.assertEqual(modes["both"]["changed_slots"], 0)
            for row in modes.values():
                self.assertLess(row["max_abs"], 0.004 if bf16 else 1e-5)

    def test_two_blocks(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for bf16 in (False, True):
            for key in ("A", "D"):
                with self.subTest(bf16=bf16, key=key):
                    rows = trial(key, bf16)
                    for stats in rows.values():
                        self.assertEqual(stats.pop("argmax_changes"), 0)
                        self.assertLess(max(stats.values()), 0.05 if bf16 else 0.0001)

    def test_partial_and_empty_prefix(self):
        net = student()
        with execution(True):
            for length in (0, 49, 95):
                x = ids(length)
                native = tiny(Native, net, x, "D")
                y = ids(32 - length % 32)
                original = forced(native, y)
                for cls in (Session, KeyWidth, QueryRows):
                    other = tiny(cls, net, x, "D")
                    actual = forced(other, y)
                    self.assertLess(max(errors(original, actual).values()), 0.05)
                    self.assertEqual(other.meter["body_positions_per_layer"], 32)
                    self.assertEqual(other.meter["commits"], 1)
                    exact_state(native.reader.base.state, other.reader.base.state)


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            {
                name: dict(frozen=isolate(b), live=trial("D", b))
                for name, b in (("fp32", False), ("bf16", True))
            },
            indent=2,
        )
    )
