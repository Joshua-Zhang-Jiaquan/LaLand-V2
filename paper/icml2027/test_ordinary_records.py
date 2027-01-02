"""Check ordinary follow-up identities, units, gain accounting and paired clocks."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import ordinary_records as o
from verify import inventory


class Ordinary(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = o.load()

    def reject(self, path, value):
        data = deepcopy(self.data)
        leaf = data
        for k in path[:-1]:
            leaf = leaf[k]
        leaf[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            o.render(data)

    def test_render(self):
        text = o.render(self.data)
        self.assertEqual(text, o.TEX.read_text())
        self.assertEqual(inventory(text), (1, 4))
        for part in ("240 familiar", "[+0.02069,+0.15447]", "[-0.01344,+0.12034]",
                     "[-0.01071,+0.12307]", "[+0.31241,+0.44620]", "119/1",
                     "0.07064", "0.01694", "3.68187", "+0.37993", "27,130",
                     "+0.44572", "34,310", "-0.06579", "61,440", "1.303",
                     "[1.182,1.429]", "12 paired blocks"):
            self.assertIn(part, text)

    def test_pins_and_history(self):
        for key in o.SOURCES:
            with patch.dict(o.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                o.load()
        self.reject((o.TEXT, "excluded"), 0)
        self.reject((o.TEXT, "pairs"), 240)
        self.reject((o.TEXT, "earlier"), "a" * 64)
        self.reject((o.REPEAT, "terms"), "a" * 64)
        self.reject((o.DIRECTION, "step"), 11778)
        self.reject((o.DIRECTION, "cases"), self.data[o.DIRECTION]["cases"][::-1])

    def test_keep_simultaneous_intervals(self):
        for name in ("more_history", "opening"):
            pointwise = self.data[o.TEXT]["estimates"][name]["ci95"]
            self.assertGreater(pointwise[0], 0)
            self.reject((o.TEXT, "estimates", name, "band95"), pointwise)
        self.reject((o.TEXT, "decision", "all_pass"), True)
        self.reject((o.TEXT, "units"), "bits per byte")

    def test_keep_baseline_and_denominators(self):
        totals = (o.REPEAT, "pooled", "effects")
        self.reject(totals + ("sparse16", "length", "unsupported", "n"), 0)
        self.reject(totals + ("short_keys", "total", "carried"), 0.)
        self.reject(totals + ("sparse16", "total", "gain"),
                    self.data[o.TEXT]["estimates"]["neural"]["mean"])
        self.reject((o.REPEAT, "pooled", "levels", "native4"),
                    self.data[o.TEXT]["levels"]["native16"]["mean"])

    def test_pairing_and_timing_units(self):
        cpu = self.data[o.CPU]["report"]["cpu"]["timings"]
        ratio_of_medians = cpu["N16"]["total"] / cpu["A16"]["total"]
        path = (o.CPU, "report", "cpu", "ratios", "N16/A16", "total")
        self.reject(path + ("median",), ratio_of_medians)
        self.reject(path + ("ci95",), [1.182, 1.429])
        self.reject((o.CPU, "identity", "clock_unit"), "ms")
        self.reject((o.CPU, "blocks", 0, "runs", 1, "cpu", 0), True)
        self.reject((o.CPU, "blocks", 0, "runs", 1, "path"), "N4")
        self.reject((o.CPU, "blocks", 2, "case"), "short")
        self.reject((o.CPU, "report", "wall", "timings", "A16", "total"), 1)
