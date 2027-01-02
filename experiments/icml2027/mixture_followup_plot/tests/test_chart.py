"""Read only the first public group. Build the second group's plot projection in memory."""

from copy import deepcopy
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest
from xml.etree import ElementTree as ET

from mixture_followup_plot import html, svg

FIXTURE = Path(__file__).resolve().parents[2] / "mixture_transfer/mix-fixed-primary.json"
PIN = "49691df3d91eb8274f6dc8807047fbbb209621fbde7da1cd12daf63269c076fc"
CONTROLS = ("contextual", "plain.final", "credit.initial")
XML = "{http://www.w3.org/2000/svg}"


def generated(gains=(.015, .0035, .006)):
    fake = dict(n=172, means={"credit.final": 3.}, loss={}, do_not_print="private-marker")
    for i, (key, x) in enumerate(zip(CONTROLS, gains)):
        fake["means"][key] = 3. + x
        fake["loss"]["credit.final vs " + key] = dict(
            mean=x, ci95=[x - .002, x + .0015], wins=120 - i * 10, ties=2, losses=50 + i * 10)
    return fake


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names, self.ids, self.external = [], [], []

    def handle_starttag(self, name, attributes):
        self.names.append(name)
        for key, value in attributes:
            if key == "id":
                self.ids.append(value)
            if key in ("href", "src") or key.startswith("on"):
                self.external.append(value)


class FollowupPlot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = FIXTURE.read_bytes()
        if sha256(raw).hexdigest() != PIN:
            raise ValueError("unexpected first group fixture")
        cls.first = json.loads(raw)

    def test_group_estimates_and_intervals(self):
        other = generated()
        root = ET.fromstring(svg(self.first, other))
        self.assertEqual(root.get("role"), "img")
        self.assertIn("width:100%", root.get("style"))
        self.assertIn("height:auto", root.get("style"))
        self.assertEqual(len(list(root.iter(XML + "circle"))), 3)
        labels = [s.text for s in root.iter(XML + "text")]
        self.assertEqual(labels.count("First 64"), 3)
        self.assertEqual(labels.count("Other 172"), 3)
        self.assertEqual(len([s for s in labels if s.startswith("[")]), 6)
        for key in CONTROLS:
            a, b = [d["loss"]["credit.final vs " + key] for d in (self.first, other)]
            for n, row in ((64, a), (172, b)):
                self.assertIn(f"{row['wins']} / {n}", labels)
                self.assertIn(f"{row['mean']:+.6f}", labels)
                self.assertIn("[%.6f, %.6f]" % tuple(row["ci95"]), labels)
            estimate = (64 * a["mean"] + 172 * b["mean"]) / 236
            self.assertIn(f"{estimate:+.6f}", labels)
            self.assertNotIn(f"{(a['mean'] + b['mean']) / 2:+.6f}", labels)
        self.assertIn("[0.012272, 0.025311]", labels)
        text = " ".join(labels)
        for note in ("+0.018240", "+0.002100", "+0.005523", "55 / 64", "40 / 64",
                     "step 11,778", "256 targets", "Familiar development", "pointwise 95%",
                     "Switching from Plain", "lower serving cost"):
            self.assertIn(note, text)

    def test_scale_has_room_for_negative_effects_and_wide_intervals(self):
        other = generated((-.014, .005, .002))
        other["loss"]["credit.final vs credit.initial"]["ci95"] = [-.008, .078]
        out = svg(self.first, other)
        self.assertIn("[-0.008000, 0.078000]", out)
        self.assertNotIn("Switching from Plain", out)
        root = ET.fromstring(out)
        lines = [node.get("d") for node in root.iter(XML + "path")
                 if node.get("stroke-width") == "2.6"]
        self.assertEqual(len(lines), 6)
        widths = []
        for path in lines:
            a, b = re.match(r"M(-?[.\d]+) \d+H(-?[.\d]+)", path).groups()
            self.assertTrue(0 <= float(a) <= float(b) <= 352)
            widths.append(float(b) - float(a))
        self.assertGreater(widths[-1], 20 * widths[1])

    def test_offline_responsive_and_deterministic(self):
        b = generated()
        for fn in (html, svg):
            rendered = fn(self.first, b)
            other = json.loads(json.dumps([self.first, b], sort_keys=True))
            self.assertEqual(rendered, fn(*other))
            self.assertNotIn("private-marker", rendered)
            self.assertNotIn(self.first["protocol"], rendered)
            self.assertNotIn("javascript:", rendered)
        page = html(self.first, b)
        self.assertIn(svg(self.first, b), page)
        parser = Tags()
        parser.feed(page)
        parser.close()
        self.assertEqual(len(parser.ids), len(set(parser.ids)))
        self.assertEqual(parser.external, [])
        self.assertTrue(set(parser.names).isdisjoint({"script", "iframe", "link", "img"}))
        self.assertEqual(parser.names.count("article"), 3)
        self.assertEqual(parser.names.count("tr"), 7)
        self.assertIn("@media screen", page)
        self.assertIn("Inspect the losses", page)
        self.assertIn("2.622000", page)

    def test_guard_counts_identities_and_limits(self):
        key = "credit.final vs contextual"
        for path, value in [
            (("n",), 64), (("means", "credit.final"), 1.),
            (("loss", key, "mean"), .01501), (("loss", key, "wins"), 119),
            (("loss", key, "losses"), True), (("loss", key, "ci95"), [.02, -.02]),
            (("loss", key, "ci95"), [0., float("inf")]),
            (("loss", key, "ci95"), [float("nan"), .2]),
        ]:
            b = generated()
            obj = b
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                svg(self.first, b)
        with self.assertRaises(ValueError):
            html(generated(), self.first)
        wrong = deepcopy(self.first)
        del wrong["loss"]["credit.final vs plain.final"]
        with self.assertRaises(ValueError):
            svg(wrong, generated())
