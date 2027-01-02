"""Synthetic public reports and geometric checks for the distance forest plot."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import call, patch
from xml.etree import ElementTree as ET

from region_trust import MODES, SCOPES, VIEWS, figure, report, verify

_NS = "{http://www.w3.org/2000/svg}"
_PANELS = ("ordinary", "packed")
_CONTROLS = ("recent", "exchange_region")


def _source(panel):
    width, opening, n, groups = SCOPES[panel]
    return dict(panel=panel, groups=opening // 4096, pairs=n * len(groups), width=width)


def _synthetic(panel):
    source = _source(panel)
    records = []
    for i in range(source["pairs"]):
        if panel == "ordinary":
            recent, exchange = .021 + (i % 9)/500, .008 + (i % 7)/600
        else:
            # Large gains on three pairs can coexist with negative trimmed gains.
            recent = .85 if i in (1, 4, 12) else -.024
            exchange = 1.05 if i in (3, 14, 16) else -.015
        row = dict.fromkeys(report.LEVELS, 3.)
        row["recent"] += recent
        row["exchange_region"] += exchange
        records.extend([row, row.copy()])
    comparison = report.summarize(panel, records)
    work = dict(positions=0, multiple=0, revisits=0, updates=0, votes=0, mean_retain=None)
    maximum = dict.fromkeys(("rate", "native", "sparse", "loss", "posterior", "pooled"), 0.)
    evidence = {v: dict(maximum=maximum.copy(), work={m: work.copy() for m in MODES}) for v in VIEWS}
    return dict(source=source, comparison=comparison, evidence=evidence)


def _display(x):
    return f"{x:+.4f}".replace("-", "−")


class TestFigure(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = tuple(_synthetic(panel) for panel in _PANELS)

    def setUp(self):
        # Exercise the actual public validator. Replace only its two upstream
        # receipt lookups so no archived results are read during these tests.
        def prior(panel):
            levels = self.inputs[_PANELS.index(panel)]["comparison"]["levels"]
            gates = dict(exact=dict(eligible=0, votes=0))
            return dict(levels=levels, views={v: dict(gates=gates) for v in VIEWS})

        for key, provider in (("header", _source), ("previous", prior)):
            stub = patch.object(verify, key, side_effect=provider)
            stub.start()
            self.addCleanup(stub.stop)

    def test_both_reports_verified_and_inputs_unchanged(self):
        values = deepcopy(self.inputs)
        with patch.object(verify, "validate", wraps=verify.validate) as validator:
            svg = figure.render(*values)
            self.assertEqual(validator.call_args_list, [call(x) for x in values])
        self.assertEqual(values, self.inputs)
        self.assertTrue(svg.endswith("</svg>\n"))
        self.assertEqual(svg, figure.render(*json.loads(json.dumps(values, sort_keys=True))))

    def test_wrong_panel_and_altered_reports_rejected(self):
        ordinary, packed = self.inputs
        for a, b in ((packed, ordinary), (ordinary, ordinary), (packed, packed)):
            with self.assertRaises(ValueError):
                figure.render(a, b)
        for i in range(2):
            values = deepcopy(self.inputs)
            values[i]["comparison"]["effects"]["recent"]["band"][0] -= .0001
            with self.assertRaises(ValueError):
                figure.render(*values)
            values = deepcopy(self.inputs)
            values[i]["evidence"]["intact"]["maximum"]["rate"] = .3
            with self.assertRaises(ValueError):
                figure.render(*values)

    def test_accessible_static_content_and_visible_signs(self):
        root = ET.fromstring(figure.render(*self.inputs))
        self.assertEqual(root.tag, _NS + "svg")
        self.assertEqual(root.get("role"), "img")
        title, desc = (root.find(_NS + tag) for tag in ("title", "desc"))
        self.assertEqual(root.get("aria-labelledby"), title.get("id"))
        self.assertEqual(root.get("aria-describedby"), desc.get("id"))
        self.assertIn("prediction loss", title.text)
        labels = " ".join(t.text for t in root.iter(_NS + "text"))
        for text in ("Ordinary 16K", "Packed 524K", "4K neural window", "120 reciprocal pairs",
                     "20 reciprocal pairs", "Recent-only lookup", "Exchanged opening", "nats per token",
                     "97.5%", "simultaneous", "Trimmed", "largest positive gains"):
            self.assertIn(text, labels)
        self.assertIn("97.5% simultaneous band", desc.text)
        self.assertIn("−0.0240", desc.text)
        self.assertIn("−0.0150", labels)
        allowed = {"svg", "title", "desc", "text", "rect", "circle", "line", "polygon", "g"}
        for element in root.iter():
            self.assertIn(element.tag, {_NS + name for name in allowed})
            self.assertFalse(any("href" in k or k.startswith("on") for k in element.attrib))

    def test_four_rows_use_the_same_axis_and_simultaneous_bands(self):
        root = ET.fromstring(figure.render(*self.inputs))
        description = root.find(_NS + "desc").text
        for panel, result in zip(_PANELS, self.inputs, strict=True):
            group = root.find(f".//{_NS}g[@id='{panel}']")
            zero = [l for l in group.findall(_NS + "line") if float(l.get("x1")) == float(l.get("x2")) == 415.]
            self.assertEqual(len(zero), 1)
            self.assertEqual(len(group.findall(_NS + "g")), 2)
            for key in _CONTROLS:
                e = result["comparison"]["effects"][key]
                r = group.find(f"{_NS}g[@id='{panel}-{key}']")
                bar, left, right = r.findall(_NS + "line")
                dot = r.find(_NS + "circle")
                vertices = [tuple(map(float, v.split(","))) for v in
                            r.find(_NS + "polygon").get("points").split()]
                diamond = sum(x for x, _ in vertices) / 4
                self.assertGreater(min(y for _, y in vertices), float(dot.get("cy")) + float(dot.get("r")))
                self.assertEqual(left.get("x1"), bar.get("x1"))
                self.assertEqual(right.get("x1"), bar.get("x2"))
                positions = [float(bar.get("x1")), float(bar.get("x2")), float(dot.get("cx")), diamond]
                data = [*e["band"], e["mean"], e["trimmed"]]
                for x, value in zip(positions, data, strict=True):
                    self.assertAlmostEqual(x, 240 + (value + .25) * 490 / .70, delta=.00051)
                    self.assertIn(_display(value), description)
                lo, hi, mean, trimmed = map(_display, data)
                texts = [t.text for t in r.findall(_NS + "text")]
                self.assertEqual(texts[1:], [mean, f"[{lo}, {hi}]", trimmed])

    def test_axis_extremes_and_near_zero_values(self):
        self.assertEqual([figure._x(v) for v in (-.25, 0., .45)], [240., 415., 730.])
        for v in (-.251, .46, float("nan")):
            with self.assertRaises(ValueError):
                figure._x(v)
        self.assertEqual(figure._signed(-0.), "0.0000")
        self.assertEqual(figure._signed(-.00002), "−2.0e−5")
        self.assertEqual(figure._signed(.00002), "+2.0e−5")
        self.assertEqual(figure._signed(-1.e-120), "−1e−120")

    def test_text_contrast_and_distinct_monochrome_markers(self):
        def luminance(color):
            rgb = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
            linear = [c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in rgb]
            return sum(a*b for a, b in zip(linear, (.2126, .7152, .0722), strict=True))

        root = ET.fromstring(figure.render(*self.inputs))
        background = min(luminance(box.get("fill")) for box in root.iter(_NS+"rect")
                         if box.get("fill") != "white")
        for text in root.iter(_NS+"text"):
            self.assertGreaterEqual((background+.05)/(luminance(text.get("fill"))+.05), 4.5)
        for circle, diamond in zip(root.iter(_NS+"circle"), root.iter(_NS+"polygon"), strict=True):
            self.assertNotEqual(circle.get("fill"), "white")
            self.assertEqual(diamond.get("fill"), "white")
            self.assertNotEqual(diamond.get("stroke"), "white")

    def test_cli_reads_only_the_two_sibling_files(self):
        directory = Path(figure.__file__).resolve().parent
        files = {directory / f"{k}.json": json.dumps(v) for k, v in zip(_PANELS, self.inputs, strict=True)}

        def read(path, encoding):
            self.assertEqual(encoding, "utf-8")
            return files[path]

        output = StringIO()
        with patch.object(Path, "read_text", autospec=True, side_effect=read) as reader, redirect_stdout(output):
            figure.main()
        self.assertEqual(reader.call_args_list, [call(p, encoding="utf-8") for p in files])
        self.assertEqual(output.getvalue(), figure.render(*self.inputs))
