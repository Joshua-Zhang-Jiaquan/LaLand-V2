"""Public report checks for the two distinct comparisons and their scales."""

import csv
from io import StringIO
from unittest import TestCase
from xml.etree import ElementTree

from . import records, render


class SecondReadTest(TestCase):
    def test_reproduction(self):
        with self.assertRaises(ValueError):
            records.source("source_65", records.PATHS)
        rows = records.records(*records.inputs())
        for ext, data in (("csv", render.table(rows)), ("svg", render.draw(rows))):
            self.assertEqual(data, (records.HERE / ("second-8954." + ext)).read_bytes())

    def test_bad_identity_and_arithmetic(self):
        for report, path, value in [
            (0, "binding.inputs", "other"),
            (0, "results.domains.zh", 12),
            (1, "binding.checkpoint", "other"),
            (1, "results.parents", 109),
            (0, "results.readers.F2.live.all.mid.mean", 0.0),
            (0, "results.readers.F2_vs_F1.live.all.gain_16.mean", 0.0),
            (1, "results.linear_length_criterion_met", True),
            (1, "results.attribution.live_65536.all.total.ci95", [1e-5, 0.001]),
            (1, "results.attribution.live_extra.all.sparse.by_domain.en", 0.0),
            (1, "results.losses.65536.live", [0.0] * 8),
        ]:
            reports = records.inputs()
            node = reports[report]
            *prefix, field = path.split(".")
            for part in prefix:
                node = node[part]
            node[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                records.records(*reports)

    def test_equal_split_of_interactions(self):
        # All three are required for six units of gain. Bits 0 and 1 add two more.
        self.assertEqual(records.contributions([10, 10, 10, 8, 10, 10, 10, 2]), [3, 3, 2])

    def test_every_row_against_raw_estimates_and_axes(self):
        a, b = records.inputs()
        rows = records.records(a, b)
        cells = list(csv.DictReader(StringIO(render.table(rows).decode())))
        plot = ElementTree.fromstring(render.draw(rows))
        groups = plot.findall("{*}g")
        self.assertEqual(len(groups), 10)
        gap = a["results"]["readers"]["F2_vs_F1"]["live"]["all"]
        attribution = b["results"]["attribution"]
        expected = [gap["long"], gap["gain_16"]] + [
            attribution["live_" + width]["all"][key]
            for key in ("total", "linear", "sparse", "pointer")
            for width in ("65536", "extra")
        ]
        for i, (group, cell, d) in enumerate(zip(groups, cells, expected, strict=True)):
            self.assertEqual(group.get("id"), cell["effect"] + "_" + cell["contrast"])
            values = [d["ci95"][0], d["mean"], d["ci95"][1]]
            self.assertEqual(
                [
                    float(cell[k])
                    for k in ("ci95_low_nats", "mean_nats_per_target", "ci95_high_nats")
                ],
                values,
            )
            axis = (294, 772)[i % 2]
            factor = 9500 if i < 2 else 475000
            lines = group.findall("{*}line")
            point = group.find("{*}circle")
            centre = lines[-1].get("x1") if point is None else point.get("cx")
            coords = [lines[0].get("x1"), centre, lines[0].get("x2")]
            for x, value in zip(coords, values, strict=True):
                self.assertAlmostEqual(float(x), axis + 95 + factor * value, delta=0.00051)
            label = "".join(group.find("{*}text").itertext()).replace("−", "-")
            for value in values:
                self.assertIn(f"{value:+.5f}" if i < 2 else f"{value*1e6:+.2f}", label)
