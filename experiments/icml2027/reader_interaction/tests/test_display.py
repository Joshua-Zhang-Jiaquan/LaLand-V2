"""Keep all interactive views bound to the same verified estimates."""

from unittest import TestCase
from xml.etree import ElementTree as ET

from reader_interaction.display import PANES, LINE, panel, render, verified


class Display(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = verified()

    def test_controls(self):
        page = render(self.records)
        self.assertEqual(page.count(" checked>"), 1)
        self.assertEqual(page.count("<section "), 8)
        self.assertEqual(page.count('<input type="radio"'), 8)
        for i, (_, _, title, _, _) in enumerate(PANES):
            self.assertEqual(page.count(f'<label for="r{i}">{title}</label>'), 1)
            self.assertEqual(page.count(f"#r{i}:checked~#p{i}" + "{display:block}"), 1)
            self.assertEqual(page.count(f'<section id="p{i}">'), 1)
        for tag in ("<script", " src=", " href=", " onload=", "<iframe", "<form", "<link"):
            self.assertNotIn(tag, page)

    def test_values_and_endpoints(self):
        for i, (name, outcome, *_) in enumerate(PANES):
            root = ET.fromstring(panel(self.records, i))
            nodes = {x.attrib["id"]: x for x in root.findall("{*}g")}
            self.assertEqual(len(nodes), 3*len(self.records))
            labels = [x.text for x in root.findall("{*}text") if x.attrib.get("y") == "60"]
            self.assertEqual(len(labels), 5)
            axis = float(labels[-1])
            self.assertGreater(axis, 0)
            prec, scale = (1, 100) if name == "revision" else (5, 1)
            for n, obs in self.records.items():
                for key, (title, _) in LINE.items():
                    element = nodes[f"m-{i}-{n}-{key}"]
                    a = obs[name]["outcomes"][outcome][key]
                    raw = (a["mean"], *a["simultaneous95"])
                    dot = element.find("{*}circle")
                    bar = element.find("{*}line")
                    marked = [float(dot.attrib["cx"]), float(bar.attrib["x1"]), float(bar.attrib["x2"])]
                    for x, v in zip(marked, raw, strict=True):
                        self.assertAlmostEqual((x-447) * axis / 228, scale*v, delta=axis*3e-7)
                        self.assertTrue(219 <= x <= 675)
                    v, lo, hi = [f"{x*scale:+.{prec}f}".replace("-", "−") for x in raw]
                    self.assertEqual([e.text for e in element.findall("{*}text")],
                                     [title, v, f"[{lo}, {hi}]"])
