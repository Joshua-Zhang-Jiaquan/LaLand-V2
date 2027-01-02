"""Verify the public SVG against its sole aggregate input without loading the model package."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parents[1]
ENDPOINT = HERE / "step-25344"
SPEC = importlib.util.spec_from_file_location("endpoint_figure", HERE / "endpoint_figure.py")
figure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(figure)
NS = "{http://www.w3.org/2000/svg}"
ARMS = ("Plain", "Confidence", "Follow", "Credit")


def number(s):
    return float(s.replace("−", "-"))


def luminance(rgb):
    def linear(value):
        return value / 12.92 if value <= .04045 else ((value + .055) / 1.055)**2.4
    return sum(w * linear(int(rgb[i:i+2], 16) / 255)
               for i, w in ((1, .2126), (3, .7152), (5, .0722)))


class EndpointFigure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ENDPOINT / "summary.json").read_bytes()
        cls.panel = json.loads(cls.raw)["pairs"]
        cls.pairs = {p["arm"]: p for p in cls.panel["pairs"] if p["reference"] == "contextual"}
        cls.svg = (ENDPOINT / "changes.svg").read_bytes()
        cls.root = ET.fromstring(cls.svg)
        cls.labels = cls.root.findall(NS + "text")
        cls.lines = cls.root.findall(NS + "line")

    def test_reproducible_from_one_pinned_source(self):
        self.assertEqual(sha256(self.raw).hexdigest(),
                         "5287cf457e3345f535cf11d3e62847bb363b4a8bcafd52cd0e73e7d79d77d527")
        calls = []
        original = Path.read_bytes

        def read(path):
            calls.append(path)
            return original(path)

        with patch.object(Path, "read_bytes", read):
            self.assertEqual(figure.render().encode("utf-8"), self.svg)
        self.assertEqual(calls, [ENDPOINT / "summary.json"])
        figure.main(["--check"])
        with self.assertRaisesRegex(ValueError, "digest"):
            figure._load(self.raw + b" ")
        with patch.object(figure, "render", return_value="stale"):
            with self.assertRaisesRegex(ValueError, "differs"):
                figure.main([])

    def test_rejects_sign_label_family_and_interval_changes(self):
        for change in (
            lambda p: p.update(step=2048),
            lambda p: p["families"]["loss"].update(size=4),
            lambda p: p["families"]["accuracy_pp"].update(critical=1.96),
            lambda p: p["pairs"].pop(),
            lambda p: p["pairs"][0].update(reference="context_alternative"),
            lambda p: p["pairs"][0].update(arm="follow"),
            lambda p: p["pairs"][0]["loss"].update(mean=-p["pairs"][0]["loss"]["mean"]),
            lambda p: p["pairs"][0]["accuracy_pp"].update(mean=.00787),
            lambda p: p["pairs"][0]["loss"].update(simultaneous=p["pairs"][0]["loss"]["pointwise"]),
            lambda p: p["pairs"][0]["loss"].update(simultaneous_includes_zero=True),
        ):
            data = deepcopy(self.panel)
            change(data)
            with self.assertRaises(ValueError):
                figure._select(data)
        data = deepcopy(self.panel)
        data["pairs"].reverse()
        self.assertEqual(figure._select(data), figure._select(self.panel))

    def test_accessible_alternative_and_no_external_resources(self):
        self.assertEqual(self.root.tag, NS + "svg")
        self.assertEqual(self.root.get("role"), "img")
        self.assertEqual(self.root.get("font-family"), "DejaVu Sans, sans-serif")
        self.assertIn("frozen contextual reader", self.root.findtext(NS + "title"))
        desc = self.root.findtext(NS + "desc")
        for required in ("16,384 targets", "25,344", "64 development documents", "20,000",
                         "12 comparisons", "Positive values favor the trained reader",
                         "nats per target", "percentage points", "simultaneous 95%"):
            self.assertIn(required, desc)
        for name in ARMS:
            sentence = desc.split(name + ". ")[1].split(").")[0] + ")"
            values = [number(x) for x in re.findall(r"[+−]\d+\.\d+", sentence)]
            expected = []
            for key in ("loss", "accuracy_pp"):
                effect = self.pairs[name.lower()][key]
                expected.extend([effect["mean"], *effect["simultaneous"]])
            self.assertEqual(len(values), 6)
            for value, original in zip(values, expected):
                self.assertAlmostEqual(value, original, delta=5e-7)
        tags = {"svg", "title", "desc", "text", "circle", "line", "rect"}
        for element in self.root.iter():
            self.assertIn(element.tag, {NS + t for t in tags})
            for key, value in element.attrib.items():
                self.assertFalse(key.startswith("on") or key.endswith("href"))
                self.assertNotIn(key, ("id", "style", "class"))
                self.assertNotIn("url(", value.lower())
        body = self.svg.decode().replace('xmlns="http://www.w3.org/2000/svg"', "")
        self.assertNotRegex(body, r"https?://|data:|[a-f0-9]{32}|@font|<!|/(?:tmp|home|inspire)/")

    def test_two_aligned_scales_and_true_joint_bands(self):
        # Recover each axis transform independently from the visible ticks.
        self.assertEqual(len(self.pairs), 4)
        self.assertEqual(len(self.root.findall(NS + "circle")), 8)
        zero = [line for line in self.lines if line.get("stroke-dasharray")]
        self.assertEqual(len(zero), 2)
        labels = {t.text: t for t in self.labels}
        self.assertIn("Loss reduction", labels)
        self.assertIn("Accuracy change", labels)
        self.assertEqual([t.text for t in self.labels if t.text in ARMS], list(ARMS))
        for k, metric in enumerate(("loss", "accuracy_pp")):
            origin = float(zero[k].get("x1"))
            ticks = [t for t in self.labels if t.get("text-anchor") == "middle"
                     and t.get("y") == "362" and (float(t.get("x")) > 646) == bool(k)]
            self.assertGreaterEqual(len(ticks), 4)
            first, last = ticks[0], ticks[-1]
            slope = ((float(last.get("x")) - float(first.get("x"))) /
                     (number(last.text) - number(first.text)))
            self.assertGreater(slope, 0)
            for t in ticks:
                self.assertAlmostEqual(float(t.get("x")), origin + slope * number(t.text),
                                       delta=.001)
            for name in ARMS:
                effect = self.pairs[name.lower()][metric]
                y = int(labels[name].get("y")) - 7
                dots = [c for c in self.root.findall(NS + "circle")
                        if int(c.get("cy")) == y and (float(c.get("cx")) > 646) == bool(k)]
                bars = [line for line in self.lines if line.get("y1") == line.get("y2") == str(y)
                        and (float(line.get("x1")) > 646) == bool(k)]
                self.assertEqual((len(dots), len(bars)), (1, 1))
                dot, bar = dots[0], bars[0]
                mean, bounds = effect["mean"], effect["simultaneous"]
                self.assertAlmostEqual(float(dot.get("cx")), origin + slope * mean, delta=.001)
                self.assertEqual(dot.get("fill") == "#ffffff", bounds[0] <= 0 <= bounds[1])
                for field, value in zip(("x1", "x2"), bounds):
                    x = float(bar.get(field))
                    self.assertAlmostEqual(x, origin + slope * value, delta=.001)
                    self.assertTrue(any(float(line.get("x1")) == float(line.get("x2")) == x
                                        and int(line.get("y1")) < y < int(line.get("y2"))
                                        for line in self.lines))
                direct = [t for t in self.labels if t.get("text-anchor") == "end"
                          and t.get("y") == str(y + 7) and (float(t.get("x")) > 646) == bool(k)]
                expected = f"{mean:+.3f}" if k else f"{mean:+.4f}"
                self.assertEqual([t.text for t in direct], [expected.replace("-", "−")])
                self.assertEqual(mean > 0, bool(k))
        self.assertEqual(sum(c.get("fill") == "#ffffff" for c in self.root.findall(NS + "circle")), 2)

    def test_grayscale_contrast(self):
        backgrounds = {r.get("fill") for r in self.root.findall(NS + "rect")}
        texts = {t.get("fill") for t in self.labels}
        marks = {c.get("stroke") for c in self.root.findall(NS + "circle")}
        marks.update(line.get("stroke") for line in self.lines
                     if line.get("stroke-width") == "3" or line.get("stroke-dasharray"))
        for bg in backgrounds:
            for fg in texts | marks:
                ratio = (luminance(bg) + .05) / (luminance(fg) + .05)
                self.assertGreaterEqual(ratio, 4.5 if fg in texts else 3.)


if __name__ == "__main__":
    unittest.main()
