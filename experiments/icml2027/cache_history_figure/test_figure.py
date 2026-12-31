"""Validate the two fixed neural conditions, every effect and plotted interval."""

from io import StringIO
import csv
from unittest import TestCase
from xml.etree import ElementTree

from . import records, render


class HistoryTest(TestCase):
    def test_pins_and_rebuild(self):
        with self.assertRaises(ValueError):
            records.pinned(records.SOURCE.read_bytes() + b" ")
        rows = records.records(records.load())
        for ext, content in (("csv", render.table(rows)), ("svg", render.draw(rows))):
            self.assertEqual(content, (records.HERE / ("history." + ext)).read_bytes())

    def test_mutations(self):
        for keys, value in [
            ("binding.step", 10882),
            ("binding.eligible_for_selection", True),
            ("binding.split", "development"),
            ("binding.pairs", 110),
            ("binding.endpoint", "F1_native16.posterior_length"),
            ("audit.strict_age_correct", 1397),
            ("audit.correct_older", 1394),
            ("sensitivity.F2_native16.omit_domain.math", 0.0),
            ("scores.F1_cued65.all.posterior_length.by_domain.en", 0.0),
            ("scores.F2_native16.all.fixed_65.mean", 5.0),
            ("scores.F2_native16.all.posterior_swap.ci95", [-0.01, 0.13]),
            ("scores.F2_cued65.first.posterior_length.mean", 0.0),
            ("scores.F1_native16.all.over_fixed.ci95", [0.001, 0.005]),
            ("gates.F1_cued65.iteration", True),
        ]:
            report = records.load()
            node = report
            *path, field = keys.split(".")
            for key in path:
                node = node[key]
            node[field] = value
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                records.records(report)

    def test_contrasts_and_geometry(self):
        data = records.load()
        rows = records.records(data)
        entries = list(csv.DictReader(StringIO(render.table(rows).decode())))
        groups = ElementTree.fromstring(render.draw(rows)).findall("{*}g")
        self.assertEqual(len(groups), 12)
        self.assertEqual([r["primary"] for r in entries], ["True"] + ["False"] * 11)
        for i, (entry, g) in enumerate(zip(entries, groups, strict=True)):
            arm = ("F2", "F1")[i % 2]
            base = ("native16", "cued65")[i // 6]
            effect = ("posterior_length", "posterior_swap", "over_fixed")[(i // 2) % 3]
            self.assertEqual(
                (entry["arm"], entry["neural_base"], entry["effect"]), (arm, base, effect)
            )
            obs = data["scores"][arm + "_" + base]["all"][effect]
            points = [obs["ci95"][0], obs["mean"], obs["ci95"][1]]
            self.assertEqual(
                [float(entry[k]) for k in ("ci95_low", "mean_nats_per_target", "ci95_high")], points
            )
            self.assertEqual(
                {d: float(entry[d + "_mean"]) for d in ("en", "zh", "math", "qa")}, obs["by_domain"]
            )
            axis_min, step = (-0.002, 0.002) if effect == "over_fixed" else (0, 0.03)
            bar = g.find("{*}line")
            coords = [bar.get("x1"), g.find("{*}circle").get("cx"), bar.get("x2")]
            label = "".join(g.find("{*}text").itertext()).replace("−", "-")
            for x, value in zip(coords, points, strict=True):
                self.assertIn(f"{value:+.5f}", label)
                self.assertAlmostEqual(
                    float(x),
                    294 + 480 * (i % 2) + 384 * (value - axis_min) / (5 * step),
                    delta=0.00051,
                )
