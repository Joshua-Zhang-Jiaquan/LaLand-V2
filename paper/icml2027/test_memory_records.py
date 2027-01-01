"""Public aggregate invariants for the single-read and memory appendix."""

from copy import deepcopy
from math import log
from unittest import TestCase
from unittest.mock import patch

import memory_records as mr


class MemoryRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = mr.load()

    def reject(self, source, path, replacement):
        data = deepcopy(self.data)
        obj = data[source]
        *prefix, key = path.split("/")
        for part in prefix:
            obj = obj[int(part) if isinstance(obj, list) else part]
        obj[key] = replacement
        with self.subTest(path=path), self.assertRaises(ValueError):
            mr.render(data)

    def test_insert(self):
        mr.verify()
        tex = mr.render(self.data)
        self.assertEqual(tex.count(r"\label{tab:memory}"), 1)
        self.assertEqual(tex.count(r"\\"), 1 + 7)
        for claim in (r"0.4011\%", r"0.2236\%", r"+0.0019\%", "1.006 (range 0.917--1.030)",
                      "-0.000059", "-0.000197", "4.201022", "18/2/0",
                      r"\log 2", r"\log(27/5)", "0.693141"):
            self.assertIn(claim, tex)

    def test_all_pins(self):
        for path in mr.SOURCES:
            with patch.dict(mr.SOURCES, {path: "f"*64}), self.assertRaises(ValueError):
                mr.load()

    def test_one_read(self):
        self.reject(mr.READ, "other_aggregate", "a"*64)
        self.reject(mr.READ, "other_header/checkpoint", "f"*64)
        self.reject(mr.READ, "estimates/heads/native/long/levels/off/mean", 3.6)
        for k, v in (("degradation_percent/mean", 0.00285),
                     ("retained_percent/lower95", 0.), ("degradation_percent/upper95", .1)):
            self.reject(mr.READ, "estimates/primary/" + k, v)

    def test_timing(self):
        self.reject(mr.TIME, "identity/prefix", 16384)
        self.reject(mr.TIME, "controls/absent/S/queries", 2)
        self.reject(mr.TIME, "pairs/0/runs/1/cpu", [1, 2, 3, 4])
        self.reject(mr.TIME, "summary/all/cpu/total/ratio/median", 1.2)

    def test_opening(self):
        self.reject(mr.ASSOC, "binding/histories", "c"*64)
        self.reject(mr.ASSOC, "binding/ordered", "d"*64)
        self.reject(mr.ASSOC, "binding/select", True)
        self.reject(mr.ASSOC, "results/both_positive", True)
        self.reject(mr.ASSOC, "results/effects/interaction/mean", 0.00019659626856611824)
        self.reject(mr.ASSOC, "results/effects/intact_gain/simultaneous95", [-0.1, 0.1])

    def test_horizons(self):
        self.reject(mr.MIX, "contrasts/full/positive", 17)
        self.reject(mr.MIX, "contrasts/global/bands/joint", [-.01, .01])
        self.reject(mr.MIX, "loss/final", 4.200811)
        self.reject(mr.MIX, "decisions/adaptation", True)
        self.reject(mr.MIX, "regret/intact/neural/largest", log(2) + 1e-6)
        self.reject(mr.MIX, "regret/exchanged/full/largest", log(27/5) + 1e-6)
