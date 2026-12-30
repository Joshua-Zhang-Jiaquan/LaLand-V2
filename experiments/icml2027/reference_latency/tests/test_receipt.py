"""Verify the public smoke-test inventory without importing model code."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import unittest


class Receipt(unittest.TestCase):
    def test_generated_comparisons(self):
        data = (Path(__file__).resolve().parents[1] / "tiny.json").read_bytes()
        self.assertEqual(
            sha256(data).hexdigest(),
            "cb38ff6172573a5efc7c4cca53726783f80c90b2fb1de489bd53027d41025524",
        )
        r = json.loads(data)
        self.assertTrue(r["fixture"] and r["observed_and_both_controls_equal"])
        self.assertFalse(r["hardware_qualified"])
        self.assertEqual((r["parameters"], r["physical_rows"], r["text_ids"]), (38672, 80, 64))
        self.assertEqual(r["device"], "cpu")
        self.assertEqual(r["requests"], sum(row["batch"] for row in r["checks"]))
        cases = list(product(("torch.float32", "torch.bfloat16"), (1, 8), ((5, 1), (17, 6))))
        self.assertEqual(len(cases), r["comparisons"])
        for row, (dtype, batch, (width, limit)) in zip(r["checks"], cases, strict=True):
            self.assertEqual(
                row, dict(dtype=dtype, batch=batch, width=width, limit=limit, steps=limit)
            )
