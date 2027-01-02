"""Entirely fabricated input. No model, panel or experiment files are read."""

from copy import deepcopy
from html.parser import HTMLParser
import json
import math
import re
from unittest import TestCase
from xml.etree import ElementTree as ET

from crossed_history_plot import html, svg

XML = "{http://www.w3.org/2000/svg}"
NAMES = ("N4 C4 C4_16 L4 S4 R4 A4 N16 C16 L16 S16 R16 A16 LX SX RL AL RA AA RP AP").split()
PAIRS = ("L4-LX S4-SX R4-RL A4-AL RL-RA AL-AA RP-RA AP-AA RL-R16 RA-R16 C4_16-RL SX-RL").split()


def fake(scale=1., constant=False):
    offsets = dict(L4=40, LX=45, S4=60, SX=23, R4=10, RL=0, A4=11, AL=17, RA=-18,
                   AA=18, RP=18, AP=-21, R16=-25, C4_16=37)
    scores = {k: 8. + offsets.get(k, 0) * scale / 1000 for k in NAMES}
    effects = []
    for label in PAIRS:
        a, b = label.split("-")
        mean = (offsets[a] - offsets[b]) * scale / 1000
        half = 0. if constant else abs(scale) * .004
        effects.append(dict(left=a, right=b, mean=mean, sd=half / 2.5,
                            simultaneous=[mean-half, mean+half],
                            pointwise=[mean-half/2, mean+half/2], descriptive=constant))
    record = dict(documents=64, targets=16384, draws=20000, seed=177313, interactions=[],
                  critical=None if constant else 2.5, effects=effects,
                  losses=[dict(path=k, mean=v) for k, v in scores.items()], marker="ignore-me")
    flags(record)
    return record


def flags(record):
    rows = [None, *record["effects"]]

    def positive(i):
        return not rows[i]["descriptive"] and rows[i]["simultaneous"][0] > 0.

    def useful(i):
        return positive(i) and rows[i]["mean"] >= .01

    record["checks"] = dict(local_history=useful(3), archive=useful(5),
                            retains_full=not rows[9]["descriptive"] and rows[9]["simultaneous"][1] < .05,
                            alignment=positive(5) and positive(7), beyond_lexical=useful(12))


class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.external, self.ids = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        for key, value in attrs:
            if key == "id":
                self.ids.append(value)
            if key in ("src", "href") or key.startswith("on"):
                self.external.append(value)


class TestPlot(TestCase):
    def test_all_rows_and_checks(self):
        data = fake()
        chart = ET.fromstring(svg(data))
        self.assertEqual(chart.get("role"), "img")
        text = [n.text for n in chart.iter(XML+"text")]
        self.assertEqual([s for s in text if s in {p.replace("-", " − ") for p in PAIRS}],
                         [p.replace("-", " − ") for p in PAIRS])
        self.assertEqual(text.count("Met"), 5)
        self.assertIn("RL − R16 tolerance", text)
        self.assertIn("Upper < 0.050", text)
        self.assertIn("Upper +0.029000", text)
        self.assertIn("-0.039000", text)
        self.assertIn("-0.043000", text)
        self.assertNotIn("-0.041000", text)  # pointwise limit
        for term in ("Positive values favor the right", "Joint 95%", "4K neural", "16K lexical",
                     "Rotated placebo", "Aligned archive", "cannot establish causal use"):
            self.assertIn(term, " ".join(text))

    def test_unrounded_strict_tolerance_and_constant_gap(self):
        data = fake()
        gap = data["effects"][8]
        for value, passed in ((.05, False), (math.nextafter(.05, 0.), True), (.051, False)):
            gap.update(sd=(value - .025) / 2.5, simultaneous=[.05 - value, value])
            flags(data)
            self.assertEqual(data["checks"]["retains_full"], passed)
            self.assertEqual(svg(data).count(">Met</text>"), 4 + int(passed))
        gap.update(descriptive=True, sd=0., simultaneous=[.025, .025])
        flags(data)
        self.assertEqual(svg(data).count(">Met</text>"), 4)
        self.assertEqual(svg(fake(constant=True)).count(">Unmet</text>"), 5)
        self.assertEqual(svg(fake(scale=0, constant=True)).count(">Unmet</text>"), 5)

    def test_distinct_alignment_and_materiality(self):
        d = fake(scale=.5)
        self.assertTrue(d["checks"]["alignment"])
        self.assertFalse(d["checks"]["archive"])
        self.assertEqual(svg(d).count(">Met</text>"), 3)
        d["effects"][6].update(sd=.0072, simultaneous=[0., .036])
        flags(d)
        self.assertFalse(d["checks"]["alignment"])
        self.assertEqual(svg(d).count(">Met</text>"), 2)

    def test_common_scale_and_column_clearance(self):
        for scale in (1., -1., .000001, 100., -50.):
            d = fake(scale)
            chart = ET.fromstring(svg(d))
            bars = [p for p in chart.iter(XML + "path") if p.get("class") == "band"]
            points = list(chart.iter(XML + "circle"))
            self.assertEqual(len(bars), 12)
            self.assertEqual(len(points), 12)
            ratios = []
            for path, dot, r in zip(bars, points, d["effects"]):
                left, right = map(float, re.match(r"M([\d.]+) \d+H([\d.]+)", path.get("d")).groups())
                x = float(dot.get("cx"))
                self.assertTrue(0 <= left <= x <= right <= 462)
                self.assertAlmostEqual(x, (left + right) / 2, delta=.001)
                ratios.append((right - left) / (r["simultaneous"][1] - r["simultaneous"][0]))
            self.assertLess(max(ratios) / min(ratios), 1.001)
            grid = next(n for n in chart.iter(XML + "g") if n.get("transform"))
            labels = list(grid.iter(XML + "text"))
            self.assertTrue(any(t.text == "0" for t in labels))
            for a, b in zip(labels, labels[1:]):
                gap = float(b.get("x")) - float(a.get("x"))
                self.assertGreater(gap, (len(a.text) + len(b.text)) * 4)
            for node in chart.iter(XML + "text"):
                if node.get("x") in {"969", "1086", "1203"} and node.get("font-family"):
                    self.assertLessEqual(len(node.text), 11)
            self.assertEqual(len({dot.get("cy") for dot in points}), 12)

    def test_reflow_and_determinism(self):
        data = fake()
        text = html(data)
        self.assertEqual(text, html(json.loads(json.dumps(data, sort_keys=True))))
        self.assertIn(svg(data), text)
        self.assertIn("@media screen", text)
        self.assertNotIn("ignore-me", text)
        parser = Parser()
        parser.feed(text)
        parser.close()
        self.assertTrue(set(parser.tags).isdisjoint({"script", "img", "link", "iframe"}))
        self.assertEqual(parser.external, [])
        self.assertEqual(parser.tags.count("article"), 17)
        self.assertEqual(parser.tags.count("tr"), 13)
        self.assertEqual(len(set(parser.ids)), len(parser.ids))

    def test_wrong_family_or_labels_rejected(self):
        data = fake()
        for path, value in [
            (("effects", 0, "left"), "RL"), (("effects", 8, "descriptive"), True),
            (("effects", 8, "simultaneous"), data["effects"][8]["pointwise"]),
            (("effects", 2, "mean"), float("nan")), (("checks", "archive"), False),
            (("losses", 3, "mean"), 2.), (("draws",), 10000), (("targets",), 4096),
        ]:
            modified = deepcopy(data)
            node = modified
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                svg(modified)
