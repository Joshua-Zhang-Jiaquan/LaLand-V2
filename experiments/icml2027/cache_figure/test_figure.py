"""Check each point and interval against its own study."""

import csv
from io import StringIO
from unittest import TestCase
from xml.etree import ElementTree
from . import records, render


class CacheTest(TestCase):
    def test_rebuild(self):
        with self.assertRaises(ValueError):
            records.source(records.FILES[0], records.PINS[1])
        rows = records.records(*records.inputs())
        self.assertEqual(render.table(rows), (records.HERE / "cache.csv").read_bytes())
        self.assertEqual(render.draw(rows), (records.HERE / "cache.svg").read_bytes())

    def test_mutations(self):
        for index, keys, value in [
            (0, "step", 8954),
            (0, "documents", 237),
            (0, "readers.F1.last_vs_fixed.mean", 0.0),
            (0, "readers.F2.extra.ci95", [-0.01, 0.11]),
            (0, "readers.F1.gain.positive", 0),
            (0, "source.index.py", "mismatch"),
            (1, "pairs", 40),
            (1, "comparisons.neural_16384.primary", True),
            (1, "comparisons.neural_16384.scores.fixed_65.by_domain.english", 0.0),
            (1, "comparisons.neural_16384.scores.posterior_length.ci95", [0.001, 0.004]),
        ]:
            data = records.inputs()
            item = data[index]
            *path, field = keys.replace("index.py", "index_py").split(".")
            for k in path:
                item = item[k]
            item[field.replace("index_py", "index.py")] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                records.records(*data)

    def test_raw_table_and_geometry(self):
        a, b = records.inputs()
        rows = records.records(a, b)
        data = list(csv.DictReader(StringIO(render.table(rows).decode())))
        groups = ElementTree.fromstring(render.draw(rows)).findall("{*}g")
        packed = b["comparisons"]["neural_16384"]["scores"]
        doses = [
            a["readers"][arm][key]
            for key in ("gain", "extra", "last_vs_fixed")
            for arm in ("F2", "F1")
        ]
        doses.extend(
            packed[k] for k in ("posterior_gain", "fixed_gain", "posterior_length", "fixed_length")
        )
        self.assertEqual(len(groups), 10)
        for i, (r, g, d) in enumerate(zip(data, groups, doses, strict=True)):
            self.assertEqual(r["panel"], "A" if i < 6 else "B")
            self.assertEqual(int(r["paired_units"]), 236 if i < 6 else 20)
            self.assertEqual(int(r["neural_tokens"]), 16384)
            points = [d["ci95"][0], d["mean"], d["ci95"][1]]
            self.assertEqual(
                [float(r[k]) for k in ("ci95_low", "mean_nats_per_target", "ci95_high")], points
            )
            bounds = [(0, 0.5), (-0.03, 0.12), (-0.002, 0.004), (0, 0.5), (-0.03, 0.12)]
            lo, hi = bounds[i // 2]
            line = g.find("{*}line")
            positions = [line.get("x1"), g.find("{*}circle").get("cx"), line.get("x2")]
            label = "".join(g.find("{*}text").itertext()).replace("−", "-")
            for v, pos in zip(points, positions, strict=True):
                self.assertAlmostEqual(
                    float(pos), 294 + 480 * (i % 2) + 384 * (v - lo) / (hi - lo), delta=0.00051
                )
                self.assertIn(f"{v:+.5f}", label)
