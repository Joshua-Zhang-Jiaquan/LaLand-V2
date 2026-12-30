"""Synthetic CPU mutations for independent replay comparisons."""

import json
import math
import unittest

import torch

from row_replay import compare


class CompareTest(unittest.TestCase):
    def test_global_vector(self):
        x = {
            "left_private": torch.tensor([[3.0, 0.0]], requires_grad=True),
            "right_private": torch.tensor(4.0, dtype=torch.bfloat16),
            "unused_private": None,
        }
        y = {
            "unused_private": None,
            "right_private": torch.tensor(-3.0, dtype=torch.bfloat16),
            "left_private": torch.tensor([[0.0, 4.0]]),
        }
        result = compare.metrics(x, y)
        self.assertNotIn("private", json.dumps(result, allow_nan=False))
        self.assertEqual(
            result,
            dict(
                tensors=2,
                unused=1,
                elements=3,
                different_tensors=2,
                different_elements=3,
                max_absolute=7.0,
                relative_l2=math.sqrt(74 / 25),
                cosine=-12 / 25,
                exact=False,
            ),
        )
        self.assertIsNone(x["left_private"].grad)
        self.assertTrue(x["left_private"].requires_grad)
        self.assertEqual(x["left_private"].tolist(), [[3.0, 0.0]])

    def test_transpose_and_chunk_boundaries(self):
        n = 257 * 512
        x = torch.arange(n, dtype=torch.float32).view(512, 257).T
        y = x.contiguous()
        self.assertFalse(x.is_contiguous())
        self.assertTrue(compare.metrics({"x": x}, {"x": y})["exact"])
        y[0, 0] += 1
        y[128, 1] += 2
        y[-1, -1] += 3
        result = compare.metrics({"x": x}, {"x": y})
        self.assertEqual(result["different_tensors"], 1)
        self.assertEqual(result["different_elements"], 3)
        self.assertEqual(result["max_absolute"], 3.0)
        squares = (n - 1) * n * (2 * n - 1) // 6
        self.assertAlmostEqual(result["relative_l2"], math.sqrt(14 / squares))
        chunks = [a.numel() for a, b in compare._chunks(x, y)]
        self.assertEqual(sum(chunks), n)
        self.assertLessEqual(max(chunks), compare._CHUNK)

    def test_signed_zero(self):
        for dtype in (torch.float32, torch.bfloat16):
            a = torch.tensor([0.0, -0.0], dtype=dtype)
            r = compare.metrics({"x": a}, {"x": torch.zeros_like(a)})
            self.assertFalse(r["exact"])
            self.assertEqual(r["different_elements"], 1)
            self.assertEqual(r["max_absolute"], 0.0)
            self.assertEqual(r["relative_l2"], 0.0)
            self.assertIsNone(r["cosine"])

    def test_zero_denominators_and_cosine(self):
        zero, nonzero = {"a": torch.tensor(0)}, {"a": torch.tensor(7)}
        self.assertEqual(compare.metrics(zero, zero)["relative_l2"], 0.0)
        self.assertIsNone(compare.metrics(zero, nonzero)["relative_l2"])
        self.assertIsNone(compare.metrics(zero, nonzero)["cosine"])
        self.assertIsNone(compare.metrics(nonzero, zero)["cosine"])
        self.assertEqual(compare.metrics(nonzero, zero)["relative_l2"], 1.0)
        self.assertEqual(compare.metrics(nonzero, {"a": torch.tensor(-7)})["cosine"], -1.0)

    def test_integer_precision_and_sign_boundary(self):
        # The two unsigned values straddle 2**63. Casting them first would lose the difference.
        a = torch.tensor([2**63 - 1], dtype=torch.int64)
        b = torch.tensor([-(2**63)], dtype=torch.int64)
        self.assertEqual(compare.metrics({"i": a}, {"i": b})["max_absolute"], float(2**64 - 1))
        for x, y in ((a, a - 1), (a.view(torch.uint64), b.view(torch.uint64))):
            r = compare.metrics({"i": x}, {"i": y})
            self.assertEqual(r["different_elements"], 1)
            self.assertEqual(r["max_absolute"], 1.0)
            self.assertGreater(r["relative_l2"], 0.0)

    def test_boolean_and_expanded_views(self):
        x = {"mask": torch.tensor(True).expand(5), "count": torch.tensor(9, dtype=torch.int16)}
        y = {key: value.clone() for key, value in x.items()}
        r = compare.metrics(x, y)
        self.assertTrue(r["exact"])
        self.assertEqual(r["cosine"], 1.0)
        self.assertEqual(r["elements"], 6)
        y["mask"][1] = False
        self.assertEqual(compare.metrics(x, y)["different_elements"], 1)

    def test_reject_shape_type_and_membership_drift(self):
        ok = torch.ones(2)
        for x, y in [
            ({}, {}),
            ({"a": None}, {"a": None}),
            ({"a": ok}, {"b": ok}),
            ({"a": ok}, {"a": ok, "b": None}),
            ({"a": ok, "b": None}, {"a": ok, "b": ok}),
            ({"a": ok}, {"a": None}),
            ({1: ok}, {1: ok}),
            ({"a": ok}, {"a": ok[None, :]}),
            ({"a": ok}, {"a": ok.bfloat16()}),
            ([ok], [ok]),
        ]:
            with self.assertRaises(ValueError):
                compare.metrics(x, y)
        for bad in (
            False,
            ok[:0],
            ok.double(),
            ok.half(),
            ok.to_sparse(),
            torch.empty(2, device="meta"),
        ):
            with self.assertRaises(ValueError):
                compare.metrics({"a": bad}, {"a": bad})

    def test_nonfinite_even_identical(self):
        for dtype in (torch.float32, torch.bfloat16):
            good = {"x": torch.tensor(1.0, dtype=dtype)}
            for value in (math.nan, math.inf, -math.inf):
                bad = {"x": torch.tensor(value, dtype=dtype)}
                for a, b in ((bad, bad), (good, bad), (bad, good)):
                    with self.assertRaises(ValueError):
                        compare.metrics(a, b)
