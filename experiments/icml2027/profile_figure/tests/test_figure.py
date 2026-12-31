"""Public aggregates only. Check the plotted coordinates as well as the arithmetic."""

import csv
from io import StringIO
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET

from profile_figure.records import ROOT, SOURCES, inputs, pinned, records
from profile_figure.render import draw, tabulate

HERE = Path(__file__).resolve().parents[1]


class Evidence(unittest.TestCase):
    def test_corrupt_bytes(self):
        for name, digest in SOURCES.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                pinned((ROOT / name).read_bytes() + b" ", digest)

    def test_wrong_study_or_counts(self):
        for index, path, value in (
            (0, "step", 8955),
            (0, "seed", 43),
            (0, "results.constructed.cap", 16384),
            (0, "results.constructed.documents", 256),
            (0, "results.constructed.metrics.nll.F1_gain.mean", 0.0321),
            (0, "results.constructed.metrics.nll.F2_gain.ci95", [-0.06, 0.0]),
            (0, "results.constructed.metrics.nll.H1_full.by_domain.english", 4.1),
            (1, "domains.chinese.extends", 1),
            (1, "domains.english.rows", 19),
            (2, "realized_prefix.end_cursor", 0),
            (2, "realized_prefix.by_minimum_prior_tokens.4096.rows_ending_with_continuation", 460),
            (3, "stages.65536.arms.F1.updates_sampled", 100),
            (3, "stages.65536.arms.H1.clock.profile_end_busy_pct", 93.0),
            (3, "stages.65536.arms.H2.equal_update_periodic_pct", 47.0),
        ):
            sources = inputs()
            target = sources[index]
            *keys, field = path.split(".")
            for key in keys:
                target = target[key]
            target[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                records(*sources)

    def test_csv_and_svg_reproduction(self):
        sources = inputs()
        rows = records(*sources)
        self.assertEqual(draw(rows), (HERE / "profile-8954.svg").read_bytes())
        raw = tabulate(rows)
        self.assertEqual(raw, (HERE / "profile-8954.csv").read_bytes())
        data = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual([r["reader"] for r in data], ["F1", "F2", "H1", "H2"])
        nll = sources[0]["results"]["constructed"]["metrics"]["nll"]
        for row in data:
            gain = nll[row["reader"] + "_gain"]
            self.assertEqual(float(row["gain_4k_minus_65k"]), gain["mean"])
            self.assertEqual([float(row["gain_ci95_" + end]) for end in ("low", "high")],
                             gain["ci95"])
            self.assertAlmostEqual(float(row["nll_4k"])-float(row["nll_65k"]), gain["mean"])
            self.assertEqual(row["ending_members_past_4k"], "2")
            self.assertEqual(row["matched_updates"], "99")

    def test_plot_positions_and_text_clearance(self):
        rows = records(*inputs())
        root = ET.fromstring(draw(rows))
        self.assertEqual(root.get("viewBox"), "0 0 1152 554")
        groups = root.findall("{*}g")
        self.assertEqual(len(groups), 4)
        for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
            self.assertEqual(group.get("id"), "reader-" + row["reader"])
            gain, end = group.findall("{*}circle")
            bar = group.find("{*}line")
            x0, x1 = float(bar.get("x1")), float(bar.get("x2"))
            for coordinate, field in ((x0, "gain_ci95_low"), (x1, "gain_ci95_high"),
                                      (float(gain.get("cx")), "gain_4k_minus_65k")):
                self.assertAlmostEqual((coordinate - 604) / 3400, row[field], delta=0.000002)
            self.assertTrue(330 < x0 < float(gain.get("cx")) < x1 < 604)
            self.assertEqual(float(gain.get("cy")), 251 + 49*i)
            self.assertEqual(end.get("cy"), gain.get("cy"))
            p = float(group.find("{*}rect").get("x")) + 6
            q = float(end.get("cx"))
            self.assertAlmostEqual((p - 769) / 2.8, row["periodic_pct"], delta=.002)
            self.assertAlmostEqual((q - 769) / 2.8, row["update_end_pct"], delta=.002)
            # Reserve 74 pixels for each displayed activity percentage and 14 for its marker.
            self.assertGreater(p - 88, 732)
            self.assertLess(q + 88, 1122)
        for node in root.findall(".//{*}text"):
            x, y = float(node.get("x")), float(node.get("y"))
            self.assertTrue(0 < x < 1152 and 20 <= y <= 535)


if __name__ == "__main__":
    unittest.main()
