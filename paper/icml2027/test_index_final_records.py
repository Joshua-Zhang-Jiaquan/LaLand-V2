"""Offline arithmetic and tampering tests on the public F2 summaries only."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import index_final_records as ir


class IndexRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = ir.load()

    def reject(self, source, path, value):
        data = deepcopy(self.original)
        entry = data[source]
        keys = path.split("/")
        for k in keys[:-1]:
            entry = entry[k]
        entry[keys[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            ir.render(data)

    def test_table(self):
        ir.verify()
        text = ir.render(self.original)
        self.assertEqual(text.count(r"\label{tab:index-final}"), 1)
        self.assertEqual(sum(line.startswith("A &") for line in text.splitlines()), 5)
        self.assertEqual(sum(line.startswith("B &") for line in text.splitlines()), 7)
        self.assertIn(r"\([+0.05624, +0.44826]\) & 20/0/0", text)
        self.assertIn(r"Full index (A) & 4.20874 & \(+0.020755\)", text)
        self.assertIn(r"Unkeyed carry & 4.18800 & \(+0.000023\)", text)
        self.assertIn(r"\(-0.00606\)", text)

    def test_pins(self):
        for k in ir.SOURCES:
            with patch.dict(ir.SOURCES, {k: "a"*64}), self.assertRaises(ValueError):
                ir.load()

    def test_scope_and_provenance(self):
        for k in ir.SOURCES:
            self.reject(k, "select", 0)
            self.reject(k, "step", 11650)
            self.reject(k, "pairs", 40)
        for field in ("parent", "archive", "source"):
            self.reject(ir.COPY, field, "f" * 64)
        self.reject(ir.SHORT, "geometry/minimum_distance", 265984)
        self.reject(ir.SHORT, "results/bootstrap/draws", 100)
        self.reject(ir.COPY, "bootstrap/per_language", 20)

    def test_slot_alignment(self):
        self.reject(ir.SHORT, "results/outcomes/later/paths/long.full/mean", 4.0)
        self.reject(ir.COPY, "results/first/levels/full/ci95", [0.0, 20.0])
        self.reject(ir.SHORT, "results/native/long/cpu", 4.460854315757752)

    def test_estimands(self):
        for src, root, key in ((ir.SHORT, "results/outcomes/all/", "native_long"),
                               (ir.COPY, "results/all/", "scalar")):
            self.reject(src, root + "radius", 0.1)
            base = root + "contrasts/" + key
            self.reject(src, base + "/band95", [-0.3, 0.3])
            self.reject(src, base + "/ci95", [float("-inf"), 0.2])
            self.reject(src, base + "/tied", False)
            row = self.original[src]["results"]
            case = row.get("outcomes", row)["all"]["contrasts"][key]
            self.reject(src, base + "/by_domain", dict(english=case["by_domain"]["chinese"],
                                                        chinese=case["by_domain"]["english"]))
            self.reject(src, base + "/mean", -case["mean"])

    def test_signs_and_decisions(self):
        self.reject(ir.COPY, "results/all/contrasts/scalar/better", 3)
        self.reject(ir.SHORT, "results/outcomes/all/contrasts/local/without_largest", 0.006)
        self.reject(ir.SHORT, "results/criteria/positive_lower_band", ["local"])
        self.reject(ir.SHORT, "results/criteria/useful_beyond_262k", True)
        self.reject(ir.COPY, "criteria/position", True)
        self.reject(ir.COPY, "criteria/all_seven", 0)
