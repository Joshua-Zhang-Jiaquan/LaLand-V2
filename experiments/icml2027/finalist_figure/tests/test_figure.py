import csv
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from finalist_figure import records as source
from finalist_figure.render import draw, tabulate

HERE = Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"


class PublicRecords(unittest.TestCase):
    def setUp(self):
        self.summary = source.pinned(source.ROOT / "qualification/shortlist-38.json", source.SUMMARY)
        self.name = "s30-flat-ar-loop-s42"
        self.part = self.summary["components"][self.name]
        self.path = source.ROOT / "screens" / f"{self.name}.json"
        self.report = source.pinned(self.path, source.REPORTS[self.name])

    def reject(self, message):
        with self.assertRaisesRegex(ValueError, message):
            source.extract(self.name, self.part, self.report)

    def test_wrong_source_or_nominees(self):
        with self.assertRaisesRegex(ValueError, "source changed"):
            source.pinned(self.path, source.REPORTS["s27-flat-s42"])
        self.summary["development_picks"]["loop"].reverse()
        with self.assertRaisesRegex(ValueError, "nominee"):
            source.inventory(self.summary)

    def test_recipe_and_checkpoint(self):
        self.report["recipe"]["architecture"]["rounds"] = 1
        self.reject("update count")
        self.report["recipe"]["architecture"]["rounds"] = 2
        self.part["checkpoint"] = "0" * 64
        self.reject("checkpoint")

    def test_step_selection(self):
        rows = self.report["intervals"]
        self.assertEqual([r["last"] for r in rows], [128, 230, 256, 384, 512])
        rows.append(rows[2])
        self.reject("duplicate")
        rows.pop()
        rows.pop(2)
        self.reject("missing common")

    def test_wrong_profile(self):
        p = self.report["profiles"][0]["profile"]
        p["training_throughput"] = p["median_throughput"]
        self.reject("measured_positions_per_second")

    def test_bad_probe_accounting(self):
        d = self.report["intervals"][-1]["development"]
        d["domains"]["chinese"]["removed"] += 1
        self.reject("net")

    def test_bad_linked_accounting(self):
        metric = self.report["intervals"][-1]["development"]["linked"]["overall"]
        metric["learned"]["exact"] += 1 / 512
        self.reject("linked total")
        metric["queries"] = 511
        self.reject("queries")

    def test_inconsistent_loss(self):
        self.report["intervals"][0]["development"]["domains"]["english"]["long"]["nll"] += 1
        self.reject("causal")


class Deliverables(unittest.TestCase):
    def test_csv_endpoints(self):
        document = (HERE / "nominees.csv").read_bytes()
        self.assertEqual(document, tabulate(source.records()))
        rows = list(csv.DictReader(document.decode().splitlines()))
        self.assertEqual(
            [(r["screen"], round(float(r["causal_nll_512"]), 6),
              int(r["linked_exact_512"]), int(r["net_total_512"]),
              round(float(r["positions_per_second"]))) for r in rows],
            [("S37", 6.010623, 0, 0, 469385), ("S27", 6.975728, 217, 11, 417887),
             ("S30", 6.627097, 219, 6, 357389), ("S28", 6.967243, 221, 11, 409380)],
        )
        for row in rows:
            self.assertLess(float(row["short_nll_512"]), float(row["causal_nll_512"]))
            self.assertEqual(int(row["net_en_512"]) + int(row["net_zh_512"]),
                             int(row["net_total_512"]))

    def test_portable_svg_and_axes(self):
        rows = source.records()
        document = (HERE / "nominees.svg").read_bytes()
        self.assertEqual(document, draw(rows))
        svg = ET.fromstring(document)
        for node in svg.iter():
            self.assertIn(node.tag.removeprefix(SVG),
                          ("svg", "title", "desc", "g", "line", "text", "polyline", "circle", "rect"))
            self.assertFalse(any("href" in k or k.startswith("on") for k in node.attrib))
        for row in rows:
            code = row["screen"]
            curve = svg.find(f"{SVG}g[@id='curve-{code}']")
            coords = curve.find(SVG+"polyline").attrib["points"].split()
            self.assertEqual(len(coords), 4)
            for i, xy in enumerate(coords):
                x, y = map(float, xy.split(","))
                self.assertEqual(x, (115 if row["state_updates"] == 1 else 852) + i*152)
                self.assertAlmostEqual(6 + (572-y)/230, row[f"causal_nll_{(i+1)*128}"], delta=0.000023)
            self.assertIn(f'{row["causal_nll_512"]:.4f}', curve.find(SVG+"text").text)
            group = svg.find(f"{SVG}g[@id='metrics-{code}']")
            labels = [t.text for t in group.findall(SVG+"text")]
            self.assertEqual(labels[-3:], [str(row["linked_exact_512"]), str(row["net_total_512"]),
                                           f'{row["positions_per_second"]:,.0f}'])
            for x, field, maximum in [(421, "linked_exact_512", 512), (779, "net_total_512", 40),
                                      (1136, "positions_per_second", 500000)]:
                widths = [float(r.attrib["width"]) for r in group.findall(f"{SVG}rect[@x='{x}']")]
                self.assertEqual(len(widths), 1 + bool(row[field]))
                if row[field]:
                    self.assertAlmostEqual(widths[1], widths[0]*row[field]/maximum, delta=0.0051)


if __name__ == "__main__":
    unittest.main()
