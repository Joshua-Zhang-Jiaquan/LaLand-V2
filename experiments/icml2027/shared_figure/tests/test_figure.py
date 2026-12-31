"""Check both aggregate pins, the paired estimates, plotted geometry and reproducibility."""

import csv
from io import StringIO
from pathlib import Path
from unittest import TestCase
from xml.etree import ElementTree as ET

from shared_figure.records import ROOT, REF, SOURCES, inputs, pinned, records
from shared_figure.render import draw, tabulate

HERE = Path(__file__).resolve().parents[1]


class Shared(TestCase):
    def test_exact_file_digests(self):
        for name, pin in SOURCES.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                pinned((ROOT / name).read_bytes() + b" ", pin)

    def test_reject_changed_panel_and_statistics(self):
        for index, keys, bad in (
            (0, "step", 8835),
            (1, "earlier", "0"*64),
            (1, "reference", "0"*64),
            (1, "panel", "0"*64),
            (1, "results/documents", 15),
            (1, "results/target_bytes", 15311),
            (0, "draws", 10000.0),
            (0, "method", "pooled-ratio"),
            (1, "results/models/Qwen3.5-4B/bpb", .5),
            (1, "results/models/F1/bpb", 1.375),
            (0, "differences/F2_minus_Qwen3.5-4B/higher", 15),
            (1, "results/differences/H2_minus_Qwen3.5-4B/change", .8),
            (1, "paired_change/H1_gap_change/mean", -.05),
            (1, "paired_change/F1_gap_change/positive", 3),
            (1, "paired_change/F1_gap_change/ci95", [.1,.2]),
        ):
            reports = inputs()
            target = reports[index]
            *path, key = keys.split("/")
            for k in path:
                target = target[k]
            target[key] = bad
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                records(*reports)

    def test_domain_shuffle_preserving_total(self):
        reports = inputs()
        parts = reports[1]["paired_change"]["F2_gap_change"]["by_domain"]
        parts["english"], parts["math"] = parts["math"], parts["english"]
        with self.assertRaises(ValueError):
            records(*reports)

    def test_csv_preserves_paired_intervals(self):
        earlier, later = inputs()
        data = tabulate(records(earlier, later))
        self.assertEqual(data, (HERE / "shared-9728.csv").read_bytes())
        rows = list(csv.DictReader(StringIO(data.decode())))
        self.assertEqual([x["model"] for x in rows], [REF, "F1", "F2", "H1", "H2"])
        self.assertEqual(rows[0]["gap_change"], "")
        for row in rows:
            name = row["model"]
            for step, source in ((8834, earlier), (9728, later["results"])):
                self.assertEqual(float(row[f"bpb_{step}"]), source["models"][name]["bpb"])
                if name == REF:
                    self.assertFalse(row[f"gap_{step}"])
                    continue
                pair = source["differences"][name+"_minus_"+REF]
                self.assertEqual(float(row[f"gap_{step}"]), pair["change"])
                bounds = [float(row[f"gap_{step}_ci95_{s}"]) for s in ("low", "high")]
                self.assertEqual(bounds, pair["ci95"])
            if name != REF:
                paired = later["paired_change"][name+"_gap_change"]
                self.assertEqual(float(row["gap_change"]), paired["mean"])
                self.assertEqual(int(row["texts_improved"]), paired["negative"])
                self.assertEqual([float(row["gap_change_ci95_"+s]) for s in ("low","high")],
                                 paired["ci95"])

    def test_chart_independent_scales_and_fit(self):
        rows = records(*inputs())
        raw = draw(rows)
        self.assertEqual(raw, (HERE / "shared-9728.svg").read_bytes())
        root = ET.fromstring(raw)
        self.assertEqual(root.get("viewBox"), "0 0 1240 642")
        points = {g.get("id"): g for g in root.findall("{*}g")}
        self.assertEqual(len(points), 8)
        for i, row in enumerate(rows[1:]):
            for metric, zero, span, start, end in (
                ("gap_9728", 392, 240, 392, 651),
                ("gap_change", 1082, 2600, 834, 1082),
            ):
                group = points[row["model"]+"-"+metric]
                bar = group.find("{*}line")
                self.assertEqual(float(bar.get("y1")), 294+63*i)
                l, h = float(bar.get("x1")), float(bar.get("x2"))
                if metric == "gap_9728":
                    x = float(group.find("{*}circle").get("cx"))
                else:
                    m = group.find("{*}rect")
                    x = float(m.get("x")) + float(m.get("width")) / 2
                self.assertTrue(start < l < x < h < end)
                for point, suffix in ((l,"_ci95_low"), (x,""), (h,"_ci95_high")):
                    self.assertAlmostEqual(point, zero + span*row[metric+suffix], delta=.0051)
                label = group.find("{*}text")
                self.assertGreater(float(label.get("x"))-h, 110)
                self.assertEqual(label.text, f"{row[metric]:+.4f}".replace("-", "−"))
