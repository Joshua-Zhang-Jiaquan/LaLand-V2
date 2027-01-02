"""Cross-check the public record and prose from the released aggregates."""
import unittest
from xml.etree import ElementTree as ET

from sketch_cost.__main__ import BASE, HERE, SECOND, cells, load, reports


class Cost(unittest.TestCase):
    def test_reproduction(self):
        for name, content in reports().items():
            self.assertEqual(content.encode(), (HERE / name).read_bytes())
        root = ET.parse(HERE / "phases.svg").getroot()
        self.assertIsNotNone(root.find("{*}desc"))
        self.assertLessEqual({e.tag.split("}")[-1] for e in root.iter()},
                             {"svg", "title", "desc", "text", "rect"})

    def test_independent_pins(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            load(HERE / "optimized.json", BASE)
        with self.assertRaisesRegex(ValueError, "digest"):
            load(HERE / "registered.json", SECOND)

    def test_totals(self):
        a = load(HERE / "registered.json", BASE)
        b = load(HERE / "optimized.json", SECOND)
        summary = (HERE / "README.md").read_text()
        for p in a["policies"].values():
            self.assertIn(f'{p["mean_ms"]["cpu"]:.3f}', summary)
            self.assertEqual(p["audit"]["targets"], 4096)
        for key, percent in (("S", "49.50"), ("F", "7.02")):
            r = next(x for x in a["comparisons"] if x["left"] == "R" and x["right"] == key)
            self.assertEqual(r["clocks"]["cpu"]["losses"], 16)
            self.assertEqual(f'{100 * (r["clocks"]["cpu"]["ratio"] - 1):.2f}', percent)
            self.assertIn(percent + "%", summary)
        costs = {}
        for mode, version, row in cells(b):
            p = b["policies"][mode]
            elapsed = p["timings"][version]["times"]["cpu"]["ms_per_request"]
            self.assertAlmostEqual(sum(row), elapsed, places=9)
            self.assertIn(f"{elapsed:.3f}", summary)
            self.assertEqual(p["changes"]["original_to_both"]["clocks"]["cpu"]["wins"], 16)
            if mode == "S":
                self.assertEqual(row[2], 0)
            costs[mode, version] = elapsed
        extra = costs["R", "both"] - costs["S", "both"]
        self.assertIn(f"{extra:.2f} ms", summary)
        self.assertIn(f"{extra / 256:.3f} ms", summary)
        self.assertEqual(b["eligible_prompt_rows"], 16 * 16128)
