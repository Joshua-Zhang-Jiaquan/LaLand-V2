"""Verify source integrity, paired contrast provenance and pixel placement."""

import csv
from io import StringIO
from pathlib import Path
import unittest
from xml.etree import ElementTree as ET

from repair_figure.records import PINS, ROOT, inputs, pinned, records
from repair_figure.render import csv_bytes, svg_bytes

HERE = Path(__file__).resolve().parents[1]


class Repair(unittest.TestCase):
    def test_wrong_bytes(self):
        for source, pin in PINS.items():
            with self.subTest(source=source), self.assertRaises(ValueError):
                pinned((ROOT / source).read_bytes() + b" ", pin)

    def test_identity_geometry_and_paired_means(self):
        for i, field, invalid in (
            (0, "binding.step", 8955),
            (0, "binding.precision", "gpu-bf16"),
            (0, "results.blocks", 321),
            (0, "results.effects.all.original_fixed_pair.mean", -0.00127),
            (1, "seed", 43),
            (1, "parent", "a"*64),
            (1, "checkpoint", "0"*64),
            (1, "results.pairs", 40),
            (1, "results.contrasts.live.later.donated_repair.mean", 0.026),
            (1, "results.contrasts.live.all.native_nll.ci95", [4.8, 5.1]),
            (1, "results.contrasts.live.first.cued_identity.ci95", [0.04, 0.08]),
            (2, "domains.chinese.extends", 1),
        ):
            sources = inputs()
            obj = sources[i]
            *path, key = field.split(".")
            for part in path:
                obj = obj[part]
            obj[key] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                records(*sources)

    def test_same_marginals_wrong_difference(self):
        # Preserve both domain means, ordering and slot weighting inside this contrast.
        sources = inputs()
        live = sources[1]["results"]["contrasts"]["live"]
        for group in live.values():
            entry = group["repair"]
            entry["mean"] += .001
            for key in entry["by_domain"]:
                entry["by_domain"][key] += .001
        with self.assertRaises(ValueError):
            records(*sources)

    def test_csv_uses_only_reported_contrasts(self):
        sources = inputs()
        rows = records(*sources)
        raw = csv_bytes(rows)
        self.assertEqual(raw, (HERE / "repair-8954.csv").read_bytes())
        parsed = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual(len(parsed), 20)
        reports = {"effects": sources[0]["results"]["effects"],
                   "contrasts.live": sources[1]["results"]["contrasts"]["live"]}
        for i, r in enumerate(parsed):
            panel = reports[r["source"]][r["slot"]]
            if r["nll_key"]:
                self.assertEqual(float(r["mean_nll"]), panel[r["nll_key"]]["mean"])
            if i == 0:
                self.assertEqual(r["condition"], "4K reference")
                self.assertFalse(r["paired_difference"] or r["ci95_low"] or r["ci95_high"])
                continue
            measured = panel[r["contrast_key"]]
            self.assertEqual(float(r["paired_difference"]), measured["mean"])
            self.assertEqual([float(r["ci95_low"]), float(r["ci95_high"])], measured["ci95"])
        self.assertEqual([r["contrast_key"] for r in parsed[1:4]],
                         ["original_gain", "short_minus_cued", "original_fixed_pair"])
        self.assertEqual([r["contrast_key"] for r in parsed[4:10]],
                         ["repair", "donated_repair"] * 3)
        self.assertEqual([r["contrast_key"] for r in parsed[10:16]],
                         ["native_identity", "cued_identity"] * 3)

    def test_svg_intervals_match_their_rows(self):
        rows = records(*inputs())
        raw = svg_bytes(rows)
        self.assertEqual(raw, (HERE / "repair-8954.svg").read_bytes())
        root = ET.fromstring(raw)
        self.assertEqual(root.get("viewBox"), "0 0 1200 852")
        groups = root.findall("{*}g")
        self.assertEqual(len(groups), 15)
        self.assertEqual(len({g.get("id") for g in groups}), len(groups))
        previous = {}
        for g, row in zip(groups, rows[1:16], strict=True):
            tag = row["panel"]
            self.assertEqual(g.get("id"), f"{tag}-{row['contrast_key']}-{row['slot']}")
            mid, unit, left, right = {
                "A": (845, 4700, 570, 896),
                "B": (377, 1500, 247, 510),
                "C": (910, 1500, 770, 1040),
            }[tag]
            bar = g.find("{*}line")
            y = float(bar.get("y1"))
            self.assertGreaterEqual(y - previous.get(tag, 0), 32)
            previous[tag] = y
            x0, x1 = float(bar.get("x1")), float(bar.get("x2"))
            marker = g.find("{*}circle")
            if marker is None:
                marker = g.find("{*}rect")
                x = float(marker.get("x")) + float(marker.get("width"))/2
            else:
                x = float(marker.get("cx"))
            self.assertTrue(left <= x0 < x < x1 <= right)
            for point, key in ((x0, "ci95_low"), (x, "paired_difference"), (x1, "ci95_high")):
                self.assertAlmostEqual(point, mid + unit*row[key], delta=.0051)
        labels = {e.text for e in root.findall("{*}text")}
        self.assertTrue({"10,240", "320", "9,920", "+0.000002"} <= labels)


if __name__ == "__main__":
    unittest.main()
