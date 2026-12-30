"""No private input, model, training or accelerator access."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from route_results import report as r


class TestJointReport(unittest.TestCase):
    def test_public(self):
        self.assertTrue(r.review())

    def test_reject_wrong_text_pin(self):
        with self.assertRaises(ValueError):
            r.read(r.SCREENS / "joint-text.json", r.RAW[r.T])

    def test_wrong_execution_status(self):
        data = r.load(r.G)
        data["execution"] = {}
        with self.assertRaises(ValueError):
            r.verify(r.G, data)

    def test_frozen_scope(self):
        data = r.load(r.G)
        data["source"]["selector"] = "0" * 64
        with self.assertRaises(ValueError):
            r.verify(r.G, data)

    def test_wrong_decision(self):
        data = r.load(r.T)
        data["development_component_passed"] = False
        with self.assertRaises(ValueError):
            r.verify(r.T, data)

    def test_missing_negative(self):
        data = r.load(r.G)
        data["results"]["linked"]["tasks"].pop("math")
        with self.assertRaises(ValueError):
            r.verify(r.G, data)

    def test_primary(self):
        data = r.load(r.G)
        data["results"]["reproduction"]["wins"] += 1
        with self.assertRaises(ValueError):
            r.verify(r.G, data)

    def test_wrong_length(self):
        data = r.load(r.T)
        data["results"]["16384"]["accepted_blocks"] = 1
        with self.assertRaises(ValueError):
            r.verify(r.T, data)

    def test_keep_arithmetic(self):
        for k, v in (
            ("changed_block_sums", 1),
            ("max_parent_nll_error", 1e-5),
            ("parent_totals_checked", 10),
            ("max_address_mass_error", float("nan")),
        ):
            data = r.load(r.T)
            data["execution"][k] = v
            with self.assertRaises(ValueError):
                r.verify(r.T, data)

    def test_extra_detail(self):
        data = r.load(r.T)
        data["execution"]["work"]["duplicate_ids"] = 0
        with self.assertRaises(ValueError):
            r.verify(r.T, data)

    def test_work(self):
        for k, v in (
            ("index_queries", 16),
            ("copy_id_pages", 0),
            ("gate_id_pages", 0),
            ("key_pages", 8),
            ("lexical_pairs_reused", False),
        ):
            data = r.load(r.T)
            data["execution"]["work"][k] = v
            with self.assertRaises(ValueError):
                r.verify(r.T, data)

    def test_export_once_and_twice(self):
        with TemporaryDirectory() as folder:
            p = Path(folder).resolve()
            v = r.load(r.G)
            a, b = p / "a", p / "b"
            for q in (a, b):
                q.write_bytes(r.encode(v))
            self.assertEqual(r.export(r.G, a, b), v)
            with self.assertRaises(ValueError):
                r.export(r.G, a, a)
            b.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                r.export(r.G, a, b)
