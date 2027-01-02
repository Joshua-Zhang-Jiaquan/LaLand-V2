"""Generated aggregate CSV fixtures only. No model, document or token inputs."""

import csv
import io
import math
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

from screen_figure import html, svg

ARMS = ("plain", "confidence", "follow", "credit", "aux-one", "aux-two")
FIELDS = ("native", "initial", "final", "assigned", "available", "native_top", "initial_top", "final_top")
CHANGES = ("initial_vs_final", "native_vs_final", "native_since_start")
NS = "{http://www.w3.org/2000/svg}"


def fixture(end=1024, count=4, flat=False):
    """Return a matched_screen-shaped CSV string with synthetic, crossing trajectories."""
    steps = [0, 16, 64, *range(256, end+1, 256)]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["step", "arm", *FIELDS, *(f"{a}_{b}" for a in CHANGES for b in ("loss", "accuracy_pp")),
                *(f"{d}_{k}" for d in ("English", "Chinese", "math", "QA") for k in FIELDS)])
    for i, step in enumerate(steps):
        for j, arm in enumerate(ARMS[:count]):
            t = i / (len(steps)-1)
            native = 4. - .6*t
            g = .12*t + .025*math.sin(t*16 + j) + j*.003
            h = .009*math.cos(t*19 - j) - .001*j
            if flat:
                g, h = 0., 0.
            base_top = (60 + round(15*t)) / 256
            first_top = base_top + round((g-h)*50)/256
            final_top = base_top + round(g*50)/256
            metrics = [native, native-g+h, native-g, .5, .75, base_top, first_top, final_top]
            effects = [h, 100*(final_top-first_top), g, 100*(final_top-base_top),
                       native-4., 100*(base_top-60/256)]
            w.writerow([step, arm, *metrics, *effects, *(metrics * 4)])
    return out.getvalue()


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.controls, self.labels = [], [], []
        self.rows = self.figures = self.tables = 0

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag in ("script", "link", "iframe", "img", "object") or "src" in d or "href" in d:
            raise AssertionError("external or executable element")
        if "id" in d:
            self.ids.append(d["id"])
        if tag == "input" and d["type"] == "radio":
            self.controls.append(d["aria-controls"])
        if tag == "label":
            self.labels.append(d["for"])
        self.rows += tag == "tr"
        self.figures += tag == "svg"
        self.tables += tag == "details"


class ScreenFigure(unittest.TestCase):
    def test_early_and_late_all_samples_and_no_overlay(self):
        for end, arms in ((256, 4), (1024, 4), (35072, 4), (38400, 6)):
            with self.subTest(end=end, arms=arms):
                data = fixture(end, arms)
                markup = svg(data)
                root = ET.fromstring(markup)
                self.assertEqual(root.attrib["width"], "950")
                self.assertEqual(root.attrib["role"], "img")
                self.assertIn(f"{end:,}", markup)
                self.assertEqual(len(root.findall(f".//{NS}line[@class='zero']")), arms*2)
                panels = root.findall(f"{NS}g[@class='panel']")
                self.assertEqual(len(panels), 2)
                for panel in panels:
                    curves = panel.findall(f".//{NS}polyline")
                    self.assertEqual(len(curves), arms)
                    right = 0
                    for curve in curves:
                        xy = [tuple(map(float, p.split(","))) for p in curve.attrib["points"].split()]
                        self.assertEqual(len(xy), end//256 + 3)
                        self.assertGreater(xy[0][0], right)
                        self.assertLessEqual(xy[-1][0], 926)
                        right = xy[-1][0]
                        self.assertTrue(all(a[0] < b[0] for a, b in zip(xy, xy[1:])))
                        self.assertTrue(all(0 < p[1] < 672 for p in xy))

    def test_labels_and_common_scales(self):
        text = svg(fixture(flat=True))
        root = ET.fromstring(text)
        for panel in root.findall(f"{NS}g[@class='panel']"):
            for arm in panel.findall(f"{NS}g[@class='arm']"):
                zero = float(arm.find(f"{NS}line[@class='zero']").attrib["y1"])
                line = arm.find(f"{NS}polyline").attrib["points"]
                self.assertTrue(all(float(p.split(",")[1]) == zero for p in line.split()))
        self.assertIn("Confidence, step 1,024, 0", text)
        grown = svg(fixture())
        g = .12 + .025*math.sin(16)
        self.assertIn(f"Plain, step 1,024, +{g:.5f}".rstrip("0"), grown)
        self.assertIn("checkpoint order", grown)
        self.assertIn("No uncertainty bands", grown)

    def test_aggregate_order_deterministic(self):
        rows = fixture().splitlines()
        self.assertEqual(svg(fixture()), svg("\n".join([rows[0], *reversed(rows[1:])])))

    def test_native_html_controls_and_tables(self):
        for end, count in ((1024, 5), (35072, 4)):
            page = html(fixture(end, count))
            doc = Markup()
            doc.feed(page)
            self.assertEqual(len(doc.ids), len(set(doc.ids)))
            self.assertEqual((len(doc.controls), len(doc.labels), doc.figures), (4, 4, 4))
            self.assertTrue(set(doc.controls + doc.labels) <= set(doc.ids))
            self.assertEqual(doc.tables, count)
            self.assertEqual(doc.rows, (end//256 + 4)*count)
            self.assertIn("Top-one accuracy", page)
            self.assertIn("Loss levels", page)

    def test_invalid_or_unmatched_rows(self):
        data = fixture()
        rows = data.splitlines()
        for bad in ("", "\n".join(rows[:-1]), data + rows[1], fixture(count=3),
                    data.replace(",plain,", ",<x>,", 1), data.replace("native_top", "native_t", 1),
                    data.replace("4.0,", "nan,", 1), data.replace("4.0,", "9.0,", 1)):
            with self.assertRaises(ValueError):
                svg(bad)
