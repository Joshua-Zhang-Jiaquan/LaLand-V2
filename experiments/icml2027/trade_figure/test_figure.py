"""Public provenance, signed identity and rendered data checks."""

from copy import deepcopy
import csv
from io import StringIO
import unittest
from xml.etree import ElementTree

from . import proof, render


class TradeFigure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = proof.inputs()

    def test_public_inputs_and_reproduction(self):
        proof.verify(self.data)
        with self.assertRaises(ValueError):
            proof.verified("read_tradeoff/packed-8954.json", proof.PINS["train"])
        data = render.rows(self.data)
        for suffix, content in (("csv", render.table(data)), ("svg", render.draw(data))):
            self.assertEqual(content, (proof.HERE / ("trade-8954." + suffix)).read_bytes())

    def test_metadata_and_source_mismatch(self):
        for path, value in [
            ("train/step", 10240),
            ("packed/pairs", 40),
            ("train/audit/prefix_scans", 28160),
            ("packed/audit/legacy_exact", 1),
            ("train/audit/max_abs_error", 1e-3),
            ("packed/binding/model", "a" * 64),
            ("packed/binding/inputs", "0" * 64),
            ("train/paths", "0" * 64),
            ("train/index/engine.py", "0" * 64),
        ]:
            data = deepcopy(self.data)
            node = data
            *keys, field = path.split("/")
            for key in keys:
                node = node[key]
            node[field] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                proof.verify(data)

    def test_slot_domain_interval_and_signed_differences(self):
        for kind in ("domain", "slot", "difference", "interval", "source"):
            data = deepcopy(self.data)
            rows = data["packed"]["results"]["effect"]
            if kind == "domain":
                rows["later"]["second_65_65"]["by_domain"]["chinese"] += 1e-5
            if kind in ("slot", "difference"):
                # Preserve the domain average, and for the second case also the block average.
                for stage in ("all",) if kind == "slot" else ("all", "first", "later"):
                    d = rows[stage]["regret"]
                    d["mean"] += 1e-5
                    for name in d["by_domain"]:
                        d["by_domain"][name] += 1e-5
            if kind == "interval":
                rows["all"]["second_16_65"]["ci95"].reverse()
            if kind == "source":
                rows["all"]["context_two_none"]["ci95"][0] -= 1e-4
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                proof.verify(data)

    def test_both_orders_and_each_point(self):
        data = render.rows(self.data)
        rows = list(csv.DictReader(StringIO(render.table(data).decode())))
        groups = ElementTree.fromstring(render.draw(data)).findall("{*}g")
        self.assertEqual(len(rows), 10)
        for panel in ("train", "packed"):
            overall, a, b, c, d = [r for r in rows if r["panel"] == panel]
            for first, last, between in ((a, b, "16_two_65"), (c, d, "65_one_65")):
                self.assertEqual(first["from_cell"], "65_two_65")
                self.assertEqual(first["to_cell"], between)
                self.assertEqual(last["from_cell"], between)
                self.assertEqual(last["to_cell"], "16_one_65")
                self.assertAlmostEqual(
                    float(overall["change_nats_per_target"]),
                    float(first["change_nats_per_target"]) + float(last["change_nats_per_target"]),
                    places=12,
                )
        for row, g in zip(rows, groups, strict=True):
            panel, key = row["panel"], row["effect"]
            self.assertEqual(g.get("id"), panel + "_" + key)
            raw = self.data[panel]["results"]["effect"]["all"][key]
            points = [raw["ci95"][0], raw["mean"], raw["ci95"][1]]
            self.assertEqual(
                [float(row[k]) for k in ("ci95_low", "change_nats_per_target", "ci95_high")], points
            )
            self.assertAlmostEqual(
                float(row["to_loss"]) - float(row["from_loss"]), raw["mean"], places=12
            )
            scale = (-0.0008, 0.0004) if "second" in key else (-0.03, 0.005)
            origin = 322 if panel == "train" else 833
            line = g.find("{*}line")
            positions = [line.get("x1"), g.find("{*}circle").get("cx"), line.get("x2")]
            label = "".join(g.find("{*}text").itertext()).replace("−", "-")
            for v, x in zip(points, positions, strict=True):
                self.assertAlmostEqual(
                    float(x), origin + 390 * (v - scale[0]) / (scale[1] - scale[0]), delta=0.00051
                )
                self.assertIn(f"{v:+.6f}", label)
