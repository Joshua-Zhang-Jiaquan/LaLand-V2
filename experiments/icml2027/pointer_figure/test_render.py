"""Verify the paired estimates, printed precision, plot coordinates and evidence links."""

import csv
from io import StringIO
from unittest import TestCase
from xml.etree import ElementTree as ET

from pointer_figure import render


class Figure(TestCase):
    def test_pins(self):
        for path, pin in render.PINS.items():
            with self.subTest(path=path), self.assertRaises(ValueError):
                render.pinned((render.ROOT / path).read_bytes() + b" ", pin)

    def test_reject_invalid_metadata_and_arithmetic(self):
        for i, key, value in (
            (0, "targets", 60415),
            (0, "binding.model.seed", 43),
            (0, "binding.model.arm", "F2"),
            (1, "binding.model.step", 8954),
            (1, "binding.panel", "0"*64),
            (1, "results.all.nll.cued", 4.0),
            (1, "results.first.nll.posterior", 4.0),
            (0, "results.all.contrasts.static_gain.mean", -0.01),
            (1, "results.all.contrasts.static_minus_posterior.improved", 236),
            (2, "inputs.F2.sha256", "0"*64),
            (2, "inputs.F1.receipt", "0"*64),
            (2, "posthoc.all.F1.static_minus_reset.mean", -0.00058),
            (2, "posthoc.all.F2.static_minus_reset.ci95", [0.1, 0.2]),
            (2, "paired.all.F2_minus_F1_effects.static_gain.domains.math", -0.2),
        ):
            inputs = render.inputs()
            target = inputs[i]
            *parts, field = key.split(".")
            for part in parts:
                target = target[part]
            target[field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                render.records(*inputs)

    def test_csv_matches_only_direct_contrasts(self):
        f1, f2, pair = render.inputs()
        raw = render.tabulate(render.records(f1, f2, pair))
        self.assertEqual(raw, (render.HERE / "pointer-8834.csv").read_bytes())
        rows = list(csv.DictReader(StringIO(raw.decode())))
        self.assertEqual(len(rows), 15)
        self.assertEqual([r["reader"] for r in rows], ["F1", "F2", "F2_minus_F1"]*5)
        self.assertEqual([r["status"] for r in rows].count("post hoc"), 3)
        self.assertEqual([(r["reader"], r["contrast"]) for r in rows if r["status"]=="primary"],
                         [("F2", "cued_minus_posterior")])
        for r in rows:
            reader, key = r["reader"], r["contrast"]
            if key == "static_minus_reset":
                self.assertEqual(r["status"], "post hoc")
                ref = pair["posthoc"]["all"][reader][key]
            elif reader == "F2_minus_F1":
                ref = pair["paired"]["all"]["F2_minus_F1_effects"][key]
            else:
                ref = {"F1": f1, "F2": f2}[reader]["results"]["all"]["contrasts"][key]
            if reader == "F2_minus_F1":
                self.assertFalse(r["baseline_nll"] or r["alternative_nll"])
            else:
                self.assertAlmostEqual(float(r["baseline_nll"])-float(r["alternative_nll"]),
                                       float(r["gain"]))
            self.assertEqual(float(r["gain"]), ref["mean"])
            self.assertEqual([float(r["ci95_low"]), float(r["ci95_high"])], ref["ci95"])
            self.assertEqual(sum(int(r[k]) for k in ("positive", "negative", "tied")), 236)

    def test_common_zero_and_paired_whiskers(self):
        rows = render.records(*render.inputs())
        raw = render.draw(rows)
        self.assertEqual(raw, (render.HERE / "pointer-8834.svg").read_bytes())
        root = ET.fromstring(raw)
        self.assertEqual(root.get("aria-labelledby"), "title desc")
        self.assertTrue(any(node.get("x1")==node.get("x2")=="505.00"
                            for node in root.findall("{*}line")))
        groups = root.findall("{*}g")
        self.assertEqual(len(groups), 10)
        self.assertEqual(len(set(g.get("id") for g in groups)),10)
        observed = [row for row in rows if row["reader"] in ("F1", "F2")]
        previous = 0
        for g, row in zip(groups, observed, strict=True):
            self.assertEqual(g.get("id"), row["reader"]+"-"+row["contrast"])
            bar = g.find("{*}line")
            y = float(bar.get("y1"))
            self.assertGreaterEqual(y-previous,32)
            previous = y
            left, right = float(bar.get("x1")), float(bar.get("x2"))
            if row["reader"] == "F1":
                x = float(g.find("{*}circle").get("cx"))
            else:
                marker = g.find("{*}rect")
                x = float(marker.get("x")) + float(marker.get("width"))/2
            self.assertTrue(425 <= left < x < right <= 865)
            for point, k in ((left,"ci95_low"),(x,"gain"),(right,"ci95_high")):
                self.assertAlmostEqual((point-505)/20000, row[k], delta=0.000000251)
            _, mean, bounds = g.findall("{*}text")
            self.assertGreater(float(mean.get("x"))-right,125)
            self.assertEqual(mean.text.replace("−","-"),f"{row['gain']:+.5f}")
            labels = bounds.text.replace("−","-").strip("[]").split(", ")
            self.assertEqual(labels,[f"{row[k]:+.5f}" for k in ("ci95_low","ci95_high")])
