"""Check source identity, denominator consistency and every plotted endpoint."""

import csv
from io import StringIO
from unittest import TestCase
from xml.etree import ElementTree

from . import records, render


class FigureTest(TestCase):
    def test_frozen_reports_and_reproduction(self):
        for path, digest in records.PINS.items():
            with self.assertRaises(ValueError):
                records.pinned((records.HERE.parent / path).read_bytes() + b" ", digest)
        rows = records.records(*records.inputs())
        for suffix, content in (("csv", render.tabulate(rows)), ("svg", render.draw(rows))):
            self.assertEqual(content, (records.HERE / f"distance-8954.{suffix}").read_bytes())

    def test_bad_coverage_arithmetic_and_controls(self):
        for index, keys, value in [
            (0, "binding.step", 8834),
            (0, "results.length_static.positive", 5),
            (0, "results.loss16_reset.by_domain.english", 0.0),
            (0, "results.length_native.ci95", [-0.01, 0.01]),
            (1, "binding.checkpoint", "0" * 64),
            (1, "binding.split", "development"),
            (1, "results.paired_clusters", 110),
            (1, "results.contrasts.first.native_gain.mean", 0.0),
            (1, "results.isolation.ordinary.affected", 0),
            (1, "results.isolation.buffered.max_abs", 1e-12),
            (1, "results.contrasts.all.buffered_forced_zero.ci95", [-0.1, 0.1]),
        ]:
            reports = records.inputs()
            item = reports[index]
            *path, field = keys.split(".")
            for key in path:
                item = item[key]
            item[field] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                records.records(*reports)

    def test_csv_matches_direct_estimates_without_pooling(self):
        a, b = records.inputs()
        rows = list(csv.DictReader(StringIO(render.tabulate(records.records(a, b)).decode())))
        keys = [
            "length_native",
            "length_cued",
            "length_static",
            "length_reset",
            "native_gain",
            "buffered_native_identity",
            "buffered_isolated",
        ]
        self.assertEqual([r["source_key"] for r in rows], keys)
        for i, row in enumerate(rows):
            counts = ("A", 40, 20, 10240) if i < 4 else ("B", 110, 55, 28160)
            self.assertEqual(
                (row["panel"], int(row["units"]), int(row["pairs"]), int(row["targets"])), counts
            )
            table = a["results"] if i < 4 else b["results"]["contrasts"]["all"]
            d = table[keys[i]]
            self.assertEqual(float(row["mean_nats_per_target"]), d["mean"])
            self.assertEqual([float(row[k]) for k in ("ci95_low", "ci95_high")], d["ci95"])
            self.assertEqual(
                (row["swapped_tokens"], row["retained_tokens"]),
                ("48896", "16640") if i >= 5 else ("", ""),
            )

    def test_common_plot_scale_and_signed_labels(self):
        rows = records.records(*records.inputs())
        root = ElementTree.fromstring(render.draw(rows))
        groups = root.findall("{*}g")
        self.assertEqual(len(groups), 7)
        self.assertIn("+0.00002", groups[2].findall("{*}text")[-1].text)
        for i, (group, row) in enumerate(zip(groups, rows, strict=True)):
            self.assertEqual(group.get("id"), row["source_key"])
            line = group.find("{*}line")
            if i < 5:
                centre = float(group.find("{*}circle").get("cx"))
            elif i == 5:
                centre = float(group.find("{*}rect").get("x")) + 6
            else:
                centre = float(group.find("{*}path").get("d").split()[0][1:])
            coords = [float(line.get("x1")), centre, float(line.get("x2"))]
            values = [row[k] for k in ("ci95_low", "mean_nats_per_target", "ci95_high")]
            for x, value in zip(coords, values, strict=True):
                self.assertAlmostEqual(x, 550 + 7000 * value, delta=0.0051)
            label, mean, bounds = (t.text.replace("−", "-") for t in group.findall("{*}text"))
            self.assertEqual(label, row["label"])
            self.assertEqual(mean, f"{values[1]:+.5f}")
            self.assertEqual(bounds, f"[{values[0]:+.5f}, {values[2]:+.5f}]")
