"""Single-thread generated F2 and index checks. No checkpoint, corpus or job."""

from collections import Counter
from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._pytree import tree_flatten

from confirmation_training.binding import bind
from cycle_four import model
from read_incremental import Session, Native
from read_time_131 import CONFIG, PREFIX, QueryView
from iterative.reader import feedback_enabled


def student():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(410)
        net = model.make("F2", "tiny").eval()
        with torch.no_grad():
            head = net.copy_head
            for layer in (head.shift, head.reliability, head.gate):
                layer.weight.normal_(std=0.08)
                layer.bias.normal_(std=0.16)
            for tensor in (head.relative, head.gate_slot, head.slot):
                tensor.normal_(std=0.18)
    return net.requires_grad_(False)


def ids(length):
    values = np.random.default_rng(42).integers(0, 96, length).tolist()
    if length >= 160:
        values[-16:] = values[32:48]
    return values


def tiny(cls, net, prefix, key, retained=None):
    # Only vary the two lengths in a private copy. Use the original
    # 131072-ID index, seed, offset, 256-decision limit and query counts.
    width = len(prefix) if retained is None else retained
    configs = {k: (width, n) for k, (_, n) in CONFIG.items()}
    prefill = bind(Native.__init__, PREFIX=len(prefix), CONFIG=configs)
    init = prefill if cls is Native else bind(cls.__init__, _prefill=prefill)
    instance = cls.__new__(cls)
    init(instance, net, prefix, key)
    return instance


def exact_state(a, b):
    x, sx = tree_flatten(a)
    y, sy = tree_flatten(b)
    if sx != sy:
        raise AssertionError("different carry layout")
    for left, right in zip(x, y, strict=True):
        if torch.is_tensor(left):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif left != right:
            raise AssertionError("different carry metadata")


@contextmanager
def observe(net):
    counts = Counter()
    handles = []

    def hook(key, positions=False):
        def record(layer, args, out):
            counts[key] += args[0].size(-2) if positions else 1

        return record

    try:
        handles.append(net.refiner.register_forward_hook(hook("reads")))
        handles.append(net.refiner.query.register_forward_hook(hook("queries")))
        for j, layer in enumerate(net.body):
            handles.append(layer.qkv.register_forward_hook(hook(j, True)))
        yield counts
    finally:
        for handle in handles:
            handle.remove()


def forced(session, values):
    emissions = []
    read = session.reader.base
    emit = read.emit

    def capture():
        raw = emit()
        emissions.append(raw)
        return raw

    with patch.object(read, "emit", capture):
        steps = list(session.teacher_forced(values))
    return emissions, steps


def errors(left, right):
    raw_a, steps_a = left
    raw_b, steps_b = right
    peak = Counter()
    for a, b, s, t in zip(raw_a, raw_b, steps_a, steps_b, strict=True):
        if (
            a.ids != b.ids
            or a.valid != b.valid
            or (s.position, s.id, s.lexical) != (t.position, t.id, t.lexical)
        ):
            raise AssertionError("wrong visible support or accepted token")
        for name in ("logits", "pointer", "log_keep", "log_copy"):
            x, y = getattr(a, name), getattr(b, name)
            np.testing.assert_array_equal(np.isfinite(x), np.isfinite(y))
            v = np.isfinite(x)
            err = np.max(np.abs(np.asarray(x)[v] - np.asarray(y)[v]), initial=0)
            peak[name] = max(peak[name], float(err))
        peak["nll"] = max(peak["nll"], max(abs(x - y) for x, y in zip(s.nll, t.nll, strict=True)))
        peak["odds"] = max(peak["odds"], abs(s.prior_log_odds - t.prior_log_odds))
        peak["argmax_changes"] += int(s.greedy != t.greedy)
    return peak


def precision_trial(key, bf16):
    net = student()
    x = ids(256)
    keep = 128 if key in "AB" else 256
    with (
        torch.inference_mode(),
        torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
    ):
        native = tiny(Native, net, x, key, keep)
        cached = tiny(Session, net, x, key, keep)
        exact_state(native.reader.base.state, cached.reader.base.state)
        summary = Counter()
        for block in range(2):
            y = x[48 + 32 * block : 80 + 32 * block]
            with observe(net) as ref:
                original = forced(native, y)
            with observe(net) as count:
                trial = forced(cached, y)
            expected = {
                "reads": 1,
                "queries": CONFIG[key][1],
                **{i: 32 for i in range(len(net.body))},
            }
            native_work = {**expected, **{i: 1024 for i in range(len(net.body))}}
            if (
                dict(count) != expected
                or dict(ref) != native_work
                or not all(r.lexical for r in trial[1])
            ):
                raise AssertionError("unexpected query or decoder work")
            for name, value in errors(original, trial).items():
                summary[name] = (
                    summary[name] + value if name == "argmax_changes" else max(summary[name], value)
                )
            exact_state(native.reader.base.state, cached.reader.base.state)
            end = 32 * (block + 1)
            meter = cached.meter
            if not (
                cached.reader.base.state.copy_ids.dense()[0, -2:].flatten().tolist() == y
                and cached.reader.base.position == keep + end
                and cached.reader.position == cached.index.position == len(x) + end
                and meter["blocks"] == meter["commits"] == block + 1
                and meter["body_positions_per_layer"]
                == meter["accepted"]
                == meter["vocab_positions"]
                == end
                and meter["pointer_positions"] == 32 * end
                and meter["block_kv_peak_bytes"] > 0
                and meter["block_kv_bytes"] == 0
            ):
                raise AssertionError("wrong commit or counters")
        return dict(summary)


class Compare(TestCase):
    def test_slots_and_commit(self):
        self.assertEqual(torch.get_num_threads(), 1)
        for bf16 in (False, True):
            for key in CONFIG:
                with self.subTest(bf16=bf16, key=key):
                    peak = precision_trial(key, bf16)
                    self.assertEqual(peak.pop("argmax_changes"), 0)
                    self.assertLess(max(peak.values()), 0.05 if bf16 else 0.0001)

    @torch.inference_mode()
    def test_generation_and_partial_prefill(self):
        net = student()
        for key, start in (("C", 81), ("B", 0), ("D", 31)):
            with self.subTest(key=key):
                x = ids(start)
                a, b, c = (tiny(cls, net, x, key) for cls in (Native, Session, Session))
                n = 64 - start % 32
                generated = list(b.generate(n))
                self.assertEqual(generated, list(c.teacher_forced(r.id for r in generated)))
                self.assertEqual([r.id for r in generated], [r.id for r in a.generate(n)])
                self.assertTrue(all(r.id == r.greedy for r in generated))
                exact_state(a.reader.base.state, b.reader.base.state)
                self.assertEqual(b.meter["body_positions_per_layer"], 64)
                self.assertEqual(b.meter["vocab_positions"], n)
                self.assertEqual(b.meter["block_kv_bytes"], 0)
                self.assertEqual(b.meter["commits"], 2)

    @torch.inference_mode()
    def test_full_index_separate_from_neural_tail(self):
        # Keep 130,816 literal IDs but use only 128 for the tiny neural model.
        x = ids(PREFIX)
        y = x.copy()
        y[48] = (x[48] + 1) % 96
        net = student()
        a, b = (tiny(Session, net, v, "A", 128) for v in (x, y))
        for s, v in ((a, x), (b, y)):
            self.assertEqual(s.index.lookup(), ((48, v[48], 16),))
            self.assertEqual(s.meter["lexical_prefix"], PREFIX)
            self.assertEqual(s.meter["neural_prefix"], 128)
        step, alt = (next(s.teacher_forced([x[48]])) for s in (a, b))
        self.assertEqual(step.nll.base, alt.nll.base)
        self.assertLess(step.nll.posterior, alt.nll.posterior)
        self.assertEqual(step.position, PREFIX)
        exact_state(a.reader.base.state, b.reader.base.state)

    @torch.inference_mode()
    def test_causal_acceptance(self):
        def one():
            yield 0
            raise AssertionError("consumed future target")

        net = student()
        a, b = (tiny(Session, net, ids(256), "B", 128) for _ in range(2))
        before = a.reader.base.state
        raw, other = a.reader.emit(), b.reader.emit()
        self.assertEqual(a.meter["accepted"], 0)
        c = net.cfg
        self.assertEqual(
            a.meter["block_kv_bytes"], 2 * len(net.body) * c.kv_heads * (48 + 31) * c.dh * 4
        )
        # A repeated peek is idempotent. Only the accepted ID enters the next slot.
        first = next(a.teacher_forced(one()))
        raw_b, other_steps = forced(b, [95])
        for e in (other, raw_b[0]):
            for field in vars(e):
                np.testing.assert_array_equal(getattr(e, field), getattr(raw, field))
        self.assertEqual(first.greedy, other_steps[0].greedy)
        self.assertNotEqual(first.nll.base, other_steps[0].nll.base)
        self.assertIs(a.reader.base.state, before)
        self.assertEqual(a.meter["body_positions_per_layer"], 1)
        self.assertEqual(a.meter["vocab_positions"], 2)
        for s, first_id in ((a, 0), (b, 95)):
            self.assertEqual(
                s.reader.base.y.flatten().tolist(), [first_id] + [net.cfg.mask_id] * 31
            )
        self.assertFalse(np.array_equal(a.reader.emit().logits, b.reader.emit().logits))

    @torch.inference_mode()
    def test_interleaved_queries_and_cap(self):
        net = student()
        token = feedback_enabled.set(False)
        try:
            for key in ("A", "B"):
                with observe(net) as pre:
                    s = tiny(Session, net, ids(128), key)
                self.assertIsInstance(s.reader.base.net, QueryView)
                # Block-local clean commits skip the refiner throughout prefill.
                self.assertEqual((pre["reads"], pre["queries"]), (0, 0))
                with observe(net) as post:
                    list(s.teacher_forced(ids(256)))
                self.assertEqual(post["queries"], 8 * CONFIG[key][1])
                self.assertFalse(feedback_enabled.get())
                self.assertEqual(s.count, 256)
                with self.assertRaisesRegex(ValueError, "exhausted"):
                    next(s.generate(1))
                self.assertEqual(s.index.position, 128 + 256)
        finally:
            feedback_enabled.reset(token)

    @torch.inference_mode()
    def test_guardrails(self):
        net = student()
        with self.assertRaisesRegex(ValueError, "prefix"):
            Session(net, ids(128), "A")
        with self.assertRaisesRegex(ValueError, "treatment"):
            Session(net, [], "Z")
        s = tiny(Session, net, ids(64), "D")
        with self.assertRaisesRegex(ValueError, "text ID"):
            next(s.teacher_forced([-1]))
        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            self.assertRaisesRegex(ValueError, "precision"),
        ):
            next(s.generate(1))
        s.reader.base.net.n = 1
        with self.assertRaisesRegex(ValueError, "query count"):
            next(s.generate(1))
        self.assertEqual(s.count, 0)
        self.assertEqual(s.meter["blocks"], 0)


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            {
                name: {k: precision_trial(k, use) for k in CONFIG}
                for name, use in (("fp32", False), ("bf16", True))
            },
            indent=2,
        )
    )
