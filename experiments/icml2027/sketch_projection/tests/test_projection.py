"""Generated arrays only. Compare floating-point bit patterns, including signed zeros."""

import math
import unittest
from unittest.mock import patch

import numpy as np

import sketch_projection as fast
from sketch_trial import projection as ref


def states(kind, rows=523):
    x = np.random.default_rng(5703).standard_normal((rows, ref.WIDTH), dtype=np.float32)
    return (x.view(np.uint32) >> 16).astype(np.uint16) if kind == "bf16" else x


def edge(kind):
    """Zero, subnormal, certified boundary, one bit past it, large and mixed terms."""
    width, span = (7, 35) if kind == "bf16" else (23, 19)
    words = np.zeros((16, ref.WIDTH), np.uint16 if kind == "bf16" else np.uint32)
    sign = 1 << (width + 8)
    words[1] = sign
    words[2, ::2] = sign
    words[3, 0] = 1
    words[4:6, 0] = sign + 1
    words[4, 1] = (1 + span) << width
    words[5, 1] = (2 + span) << width
    words[6, :] = (255 << width) - 1
    words[7, :2] = [(255 << width) - 1, 1]
    words[8:10, 0] = (90 << width) + 1
    words[8, 1:] = ((91 + span) << width) - 1
    words[9, 1:] = ((92 + span) << width) - 1
    words[10, :2] = 127 << width
    words[11:, 0] = sign + (120 << width)
    return words if kind == "bf16" else words.view(np.float32)


class Projection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        params = (np.linspace(-3., 3., 64), np.linspace(.25, 32., 64), np.zeros(ref.VOCAB))
        cls.base, cls.fast = ref.Transform(*params), fast.Transform(*params)

    def bits(self, a, b):
        self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))

    def test_certificate_boundaries_and_exact_integer_oracle(self):
        for kind in ("bf16", "fp32"):
            x = edge(kind)
            safe = fast.eligible(x)
            np.testing.assert_array_equal(np.flatnonzero(~safe), [0, 1, 2, 5, 7, 9])
            out = fast.raw(x)
            self.bits(out, ref.raw(x))
            # Independently sum exact integer ratios for each certified row and projection.
            for row in np.flatnonzero(safe):
                a = x[row]
                if kind == "bf16":
                    a = (a.astype(np.uint32) << 16).view(np.float32)
                parts = [(j, float(v).as_integer_ratio()) for j, v in enumerate(a) if v]
                unit = max(den for _, (_, den) in parts)
                integers = [(j, num * (unit // den)) for j, (num, den) in parts]
                for k in range(64):
                    total = sum(q * int(ref.SIGNS[j, k]) for j, q in integers)
                    self.assertEqual(out[row, k], total / unit)

    def test_mixed_rows_fallback_and_no_mutation(self):
        dot = fast._dot
        seen = []

        def checked(x):
            self.assertTrue(fast.eligible(x).all())
            seen.append(len(x))
            return dot(x)

        for kind in ("bf16", "fp32"):
            x = states(kind, 1025)
            x[249:265] = edge(kind)
            x = x[:, ::-1]
            before = x.copy()
            with patch.object(fast, "_dot", checked):
                self.bits(fast.raw(x), ref.raw(x))
            self.assertTrue(np.array_equal(before, x))
            self.assertGreater(sum(seen), 0)
            self.assertLessEqual(max(seen), 256)
            seen.clear()

    def test_registered_transform_and_arbitrary_partitions(self):
        self.assertIsInstance(self.fast, ref.Transform)
        for name in ("center", "spread", "frequency"):
            self.assertIs(getattr(self.fast, name), getattr(self.base, name))
        for kind in ("bf16", "fp32"):
            x = states(kind)
            x[253:269] = edge(kind)
            original = ref.raw(x)
            codes, values = self.base.apply(x, suffix=len(x))
            for n in (1, 7, 8, 31, 255, 256, 257, len(x)):
                parts = [x[start:start + n] for start in range(0, len(x), n)]
                self.bits(np.concatenate([fast.raw(z) for z in parts]), original)
                outputs = [self.fast.apply(z, suffix=len(z)) for z in parts]
                self.bits(np.concatenate([c for c, _ in outputs]), codes)
                self.bits(np.concatenate([r for _, r in outputs]), values)
            for suffix in (1, 256, 257, 512):
                actual_codes, actual_real = self.fast.apply(x, suffix)
                self.bits(actual_codes, codes)
                self.bits(actual_real, values[-suffix:])

    def test_future_edits_switch_dispatch_without_changing_prefix(self):
        for kind in ("bf16", "fp32"):
            x = states(kind, 256)
            changed = x.copy()
            changed[7:] = edge(kind)[7]  # Only seven possible fast rows remain.
            self.assertTrue(fast.eligible(x[:7]).all())
            self.assertFalse(fast.eligible(changed[7:]).any())
            with patch.object(fast, "_dot", wraps=fast._dot) as dot:
                a = fast.raw(x)
                self.assertTrue(dot.called)
            with patch.object(fast, "_dot", side_effect=AssertionError("unsafe dispatch")):
                b = fast.raw(changed)
            self.bits(a[:7], b[:7])
            ca, va = self.fast.apply(x)
            cb, vb = self.fast.apply(changed)
            self.bits(ca[:7], cb[:7])
            self.bits(va[:7], vb[:7])

    def test_signed_zeros_and_cancellation_use_reference(self):
        x = np.tile(edge("bf16")[10], (12, 1))
        with patch.object(ref, "raw", wraps=ref.raw) as fallback:
            r = fast.raw(x)
            self.assertTrue(fallback.called)
        self.bits(r, ref.raw(x))
        self.assertTrue((r == 0).any())
        self.bits(fast.raw(edge("bf16")[:3]), ref.raw(edge("bf16")[:3]))

    def test_invalid_and_empty_inputs(self):
        for kind, inf, nan in (("bf16", 0x7f80, 0xffc0), ("fp32", math.inf, math.nan)):
            x = states(kind, 10)
            self.bits(fast.raw(x[:0]), ref.raw(x[:0]))
            for bad in (inf, nan):
                x[-1, -1] = bad
                for f in (fast.raw, fast.eligible):
                    with self.assertRaises(ValueError):
                        f(x)
                with self.assertRaises(ValueError):
                    self.fast.apply(x, 1)
        for x in (np.zeros((8, 640)), np.zeros((8, 639), np.uint16)):
            with self.assertRaises(ValueError):
                fast.raw(x)
        for n in (0, 257, True):
            with self.assertRaises(ValueError):
                self.fast.apply(states("bf16", 256), suffix=n)
