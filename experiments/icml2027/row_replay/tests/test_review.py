"""Mutations of the synthetic paired evidence."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from row_replay import review


class Receipts(unittest.TestCase):
    def setUp(self):
        self.record = review.load()

    def test_rebuild(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory) / x for x in ("a", "b"))
            for root in (a, b):
                root.mkdir()
                for i, result in enumerate(self.record["results"]):
                    (root / f"{i}.json").write_bytes(
                        review.canonical(
                            dict(source=self.record["source"], setting=i, result=result)
                        )
                    )
            self.assertEqual(review.paired(a, b), self.record)
            with self.assertRaisesRegex(ValueError, "separate"):
                review.paired(a, a)
            (b / "0.json").write_bytes((a / "0.json").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "bytes"):
                review.paired(a, b)
            (b / "0.json").unlink()
            with self.assertRaisesRegex(ValueError, "inventory"):
                review.paired(a, b)

    def test_registration(self):
        for key, value in (
            ("precision", "fp16"),
            ("decoder", "other"),
            ("group", 2),
            ("reference_pages", "f" * 64),
            ("inputs_sha256", "a" * 64),
        ):
            broken = deepcopy(self.record)
            broken["results"][0][key] = value
            with self.assertRaises(ValueError):
                review.verify(broken)
        self.record["source"]["hardware_eligible"] = True
        with self.assertRaisesRegex(ValueError, "identity"):
            review.verify(self.record)

    def test_reject_missing_or_forged_outputs(self):
        for keypath, value in (
            (("identical",), True),
            (("changed_pairs",), 129),
            (("comparisons", "moments", "tensors"), 99),
            (("comparisons", "gradients", "unused"), 1),
            (("comparisons", "statistics", "cosine"), -1.1),
            (("comparisons", "weights", "relative_l2"), float("nan")),
            (("work", "forward", "ce_positions"), 91),
            (("work", "backward", "calls"), 16),
            (("step", "objective"), 2.3),
        ):
            trial = deepcopy(self.record)
            current = trial["results"][0]["cells"]["paired_nested"]
            for name in keypath[:-1]:
                current = current[name]
            current[keypath[-1]] = value
            with self.subTest(keypath=keypath), self.assertRaises(ValueError):
                review.verify(trial)

    def test_full_grid_observations(self):
        self.assertEqual(len(self.record["results"]), 8)
        for row in self.record["results"]:
            a, b, c, d = [row["cells"][name] for name in review.ARMS]
            self.assertEqual([v["identical"] for v in (a, b, c, d)], [True, True, False, False])
            for v in (a, b, c, d):
                self.assertEqual(v["changed_pairs"], 0)
                self.assertTrue(v["comparisons"]["scores"]["exact"])
                self.assertTrue(v["comparisons"]["statistics"]["exact"])

            def count(cell, key):
                return sum(z[key] for z in cell["work"].values())

            self.assertEqual(count(a, "matrix_flops"), count(c, "matrix_flops"))
            self.assertEqual(count(b, "matrix_flops"), count(d, "matrix_flops"))
            self.assertEqual(a["work"]["forward"], b["work"]["forward"])
            self.assertLess(count(b, "matrix_flops"), count(a, "matrix_flops"))
            self.assertLess(count(c, "matmuls"), count(a, "matmuls"))
            for v in (c, d):
                for key in ("gradients", "local_gradients", "clipped", "moments", "weights"):
                    self.assertFalse(v["comparisons"][key]["exact"])
