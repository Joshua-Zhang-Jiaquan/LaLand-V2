"""Offline replay, arithmetic checks and negative controls for the CPU appendix."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import compact_records as paper
from verify import inventory


class CompactRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paper.load()

    def test_pins_and_render(self):
        for pins in (paper.SOURCES, paper.DESIGNS):
            self.assertEqual(len(pins), 3)
            for key in pins.copy():
                with self.subTest(key=key), patch.dict(pins, {key: "0" * 64}):
                    with self.assertRaises(ValueError):
                        paper.load()
        text = paper.render(self.data)
        self.assertEqual(inventory(text), (1, 2))
        for token in (
            r"58.95\%", "11.49 to 0.39", "6.11 and\n6.08", "6,352,914", r"71.43\%",
            "14 to 4 MiB", "1.090 [1.025, 1.117] & 0/8 & 7", "0.964 [0.933, 1.010] & 7/8 & 524,284",
        ):
            self.assertIn(token, text)
        with patch.object(paper, "TEX") as tex:
            tex.read_text.return_value = text
            paper.verify()
            tex.read_text.return_value = text.replace("7/8", "8/8")
            with self.assertRaises(ValueError):
                paper.verify()
        data = deepcopy(self.data)
        data[paper.DELAYED]["timing"]["cases"][-2]["pairs"][1].reverse()
        with self.assertRaises(ValueError):
            paper.render(data)

    def test_request_estimand_and_audit(self):
        record = self.data[paper.SHORT]
        cpu = paper.request(record)
        savings = cpu["short_savings_pct"]["total"]
        # Independently recover all four totals in the registered path order.
        measured = record["trials"][1:]
        pairs = []
        for pair, index in zip(measured, (0, 1, 1, 0), strict=True):
            s, l = sum(pair[index]["cpu"]), sum(pair[1 - index]["cpu"])
            pairs.append(100 * (1 - s / l))
        self.assertEqual(savings["values"], pairs)
        self.assertEqual(savings["median"], sum(sorted(pairs)[1:3]) / 2)
        self.assertAlmostEqual(cpu["long_over_short"]["decode"]["median"], 1.0029, places=4)
        for path, bad in (
            (("step",), 11394),
            (("threads",), True),
            (("trials", 0, 0, "cpu", 0), 3),
            (("trials", 1, 0, "path"), "L"),
            (("trials", 2, 1, "stamps", 0, 0), 1),
            (("trials", 3, 1, "result", "work", "commits"), 1),
            (("trials", 4, 0, "wall", 3), 0),
            (("audit", "clean", "L", "native", "trace"), "0" * 64),
            (("audit", "repeat", "S", "prepared", "storage", 0, "continuation_ids"), 3840),
            (("report", "cpu", "short_savings_pct", "total", "median"), 60),
        ):
            with self.subTest(path=path):
                data = deepcopy(record)
                self.change(data, path, bad)
                with self.assertRaises(ValueError):
                    paper.request(data)

    @staticmethod
    def change(data, path, bad):
        for k in path[:-1]:
            data = data[k]
        data[path[-1]] = bad

    def test_indexes(self):
        eager, delayed = self.data[paper.EAGER], self.data[paper.DELAYED]
        study = paper.indexes(eager, delayed)
        self.assertEqual((study["native"], study["packed"]), (14 << 20, 4 << 20))
        self.assertEqual(study["reference_miss"], 4)
        self.assertEqual([r["wins"] for r in study["primary"]], [0, 7])
        self.assertFalse(any(r["lower"] for r in study["primary"]))
        for path, bad in (
            (("provenance", "parent"), "a" * 64),
            (("provenance", "plan"), "0" * 64),
            (("provenance", "visits", "eager", 3, 2), 4),
            (("provenance", "visits", "delayed", -1, 2), 524288),
            (("timing", "array_bytes_per_position", 1), 7),
            (("timing", "cases", 0, "fingerprint"), "0"),
            (("timing", "cases", 1, "comparisons"), 0),
            (("timing", "cases", -2, "pairs", 0, 1, 3), 0),
            (("timing", "cases", -2, "pairs", 8, 1, 3), True),
        ):
            with self.subTest(path=path):
                data = deepcopy(delayed)
                self.change(data, path, bad)
                with self.assertRaises(ValueError):
                    paper.indexes(eager, data)

    def test_order_warmup_clock_and_strict_decision(self):
        # Wall and CPU favor different paths. Warmup has an extreme online slowdown.
        ref = [80, 20, 1, 100]
        compact = [1, 30, 80, 90]
        rows = [[ref, [1, 1, 1, 10000]]] + [[compact, ref], [ref, compact]] * 4
        result = paper.paired(rows)
        self.assertEqual(result["fill"]["values"], [1.5] * 8)
        self.assertEqual(result["online"]["values"], [0.9] * 8)
        self.assertTrue(result["lower"])
        rows[-1] = [ref, [1, 30, 80, 100]]
        tied = paper.paired(rows)
        self.assertEqual(tied["wins"], 7)
        self.assertFalse(tied["lower"])
        with self.assertRaises(ValueError):
            paper.paired(rows[:-1])


if __name__ == "__main__":
    unittest.main()
