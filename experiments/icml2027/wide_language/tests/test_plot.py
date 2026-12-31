"""Six generated points only. No model, document or observed margin inputs."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch
import unittest
from xml.etree import ElementTree

from wide_language import plot


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def example():
    """A wholly synthetic panel with both public cohort labels and exact ties."""
    files = {name: (plot.HERE / name).read_bytes() for name in ("MARGIN.md", "margin.py")}
    metrics = {
        k: dict(critical=c, observations=[])
        for k, c in zip(("absolute", "relative", "context"), (2.3, 2.4, 2.5), strict=True)
    }
    doc = dict(
        **plot.COMMON,
        version="flat-margin-v1",
        code=plot.digest(files["margin.py"]),
        design=plot.DESIGN,
        steps=list(plot.STEPS),
        target=0.005,
        training_width=131072,
        primary_score_width=16384,
        inputs={},
        metrics=metrics,
    )
    pins = {}
    for i, n in enumerate(plot.STEPS):
        ratio = (0.0, 0.005, 0.007, 0.009, 0.002, -0.001)[i]
        gain = (0.001, -0.001, 0.0, 0.002, 0.0004, -0.0004)[i]
        a, b = 4.0, 4 * (1 - ratio)
        effects = {}
        for label, x in (
            ("F1_16K", a),
            ("F2_16K", b),
            ("F1_4K", a + 0.03),
            ("F2_4K", b + 0.03 + gain),
        ):
            effects[label] = dict(mean=x, by_domain=dict(english=x, chinese=x, math=x, qa=x))
        for k, mean, se in (
            ("absolute", a - b, 0.004),
            ("relative", ratio, 0.001),
            ("context", gain, 0.0007),
        ):
            h = metrics[k]["critical"] * se
            lo, hi = mean - 2 * se, mean + 1.8 * se
            cell = dict(step=n, estimate=mean, ci95=[lo, hi], band95=[mean - h, mean + h], se=se)
            if k == "relative":
                cell.update(
                    positive_lower=lo > 0,
                    estimate_at_target=mean >= 0.005,
                    lower_above_target=lo > 0.005,
                )
            else:
                label = "F2_vs_F1" if k == "absolute" else "F2_vs_F1_context"
                effects[label] = dict(mean=mean, ci95=[lo, hi])
            metrics[k]["observations"].append(cell)
        cohort = "all" if i == 5 else "flat"
        arms = ["F1", "F2"] + (["H1", "H2"] if i == 5 else [])
        pos = 7030432768 + (n - 11002) * 2097152
        rows = [
            dict(arm=arm, step=n, positions=pos, nll=x)
            for arm, x in zip(arms, [a, b, 5.0, 6.0][: len(arms)], strict=True)
        ]
        report = dict(
            version="wide-ordinary-v1",
            training_width=131072,
            current=dict(step=n, positions=pos, observations=rows),
            results=dict(
                **plot.COMMON,
                arms=arms,
                suffix=256,
                scoring_width=16384,
                targets=dict(all=65536, first=2048, later=63488),
                effects=dict(all=effects),
            ),
        )
        name = f"{cohort}-{n}.json"
        files["evidence/" + name] = encode(report)
        pins[name] = plot.digest(files["evidence/" + name])
        doc["inputs"][str(n)] = dict(cohort=cohort, report=pins[name])
    files["pins.json"] = encode(pins)
    return doc, files


def verified(doc, files):
    raw = encode(doc)
    return plot.verify(raw, plot.digest(raw), files.__getitem__)


def layout(test, svg):
    """Conservative text boxes in em units for the chart's sans-serif labels."""
    root = ElementTree.fromstring(svg)
    test.assertEqual(root.attrib["viewBox"], "0 0 850 495")
    boxes = []
    for t in root.findall(".//{*}text"):
        size = int(t.attrib["font-size"])

        def advance(char):
            if char in " iIl.,()":
                return 0.38
            if char.isdigit():
                return 0.72
            if char in "MmWw%":
                return 1.02
            return 0.75 if char.isupper() else 0.64

        width = sum(map(advance, t.text)) * size
        x, y = float(t.attrib["x"]), float(t.attrib["y"])
        x -= width * dict(start=0, middle=0.5, end=1)[t.attrib["text-anchor"]]
        test.assertGreaterEqual(x, 0, t.text)
        test.assertLessEqual(x + width, 850, t.text)
        test.assertTrue(size <= y <= 495 - 0.3 * size, t.text)
        for left, right, base, label in boxes:
            if abs(base - y) < size:
                test.assertTrue(x >= right or x + width <= left, (t.text, label))
        boxes.append((x, x + width, y, t.text))
    for element in root.findall(".//{*}line"):
        for k in ("1", "2"):
            test.assertTrue(0 < float(element.attrib["x" + k]) < 850)
            test.assertTrue(0 < float(element.attrib["y" + k]) < 495)
    test.assertEqual(len(root.findall(".//{*}circle")), 13)
    test.assertEqual(len(root.findall(".//{*}line[@stroke-dasharray]")), 2)


class TestPlot(unittest.TestCase):
    def test_figure(self):
        panel = verified(*example())
        svg = plot.svg(*panel)
        self.assertEqual(svg, plot.svg(*panel))
        layout(self, svg)
        self.assertIn("+0.5000", svg)
        self.assertIn("−0.001000", svg)
        self.assertIn("one training seed", svg)
        self.assertIn("4K and 16K windows", svg)
        text = plot.markdown(*panel)
        self.assertIn("estimate reaches 0.5% at 3 of 6", text)
        self.assertIn("exceeds 0.5% at 1 of 6", text)
        self.assertEqual(text.count("<br>"), 24)
        for n in plot.STEPS:
            self.assertEqual(text.count(f"{n:,}"), 1)

    def test_bounds_and_labels(self):
        for key, bad in (
            ("se", 0),
            ("estimate", float("inf")),
            ("band95", None),
            ("band95", [-0.01, 0.01]),
            ("ci95", [0.003, -0.003]),
            ("positive_lower", True),
            ("estimate_at_target", True),
            ("lower_above_target", 1),
            ("step", 11008),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                doc, files = example()
                doc["metrics"]["relative"]["observations"][0][key] = bad
                verified(doc, files)
        doc, files = example()
        doc["metrics"]["context"]["observations"].pop()
        with self.assertRaises(ValueError):
            verified(doc, files)

    def test_digest_chain(self):
        doc, files = example()
        with self.assertRaises(ValueError):
            plot.verify(encode(doc), "0" * 64, files.__getitem__)
        for name in ("margin.py", "MARGIN.md", "evidence/flat-11002.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                verified(doc, {**files, name: files[name] + b" "})
        pins = json.loads(files["pins.json"])
        pins["flat-11002.json"] = "0" * 64
        with self.assertRaises(ValueError):
            verified(doc, {**files, "pins.json": encode(pins)})

    def test_paired_reconstruction(self):
        for field, value in (
            ("primary_score_width", 131072),
            ("split", "confirmation"),
            ("steps", list(reversed(plot.STEPS))),
            ("target", 0.5),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                doc, files = example()
                doc[field] = value
                verified(doc, files)
        for change in ("width", "reader", "mean", "interval", "direction"):
            doc, files = example()
            name = "flat-11002.json"
            r = json.loads(files["evidence/" + name])
            effects = r["results"]["effects"]["all"]
            if change == "width":
                r["results"]["scoring_width"] = 131072
            elif change == "reader":
                r["current"]["observations"].reverse()
            elif change == "mean":
                effects["F1_16K"]["mean"] += 0.01
            elif change == "interval":
                effects["F2_vs_F1"]["ci95"][0] -= 0.01
            else:
                effects["F2_vs_F1_context"]["mean"] *= -1
            new = encode(r)
            files["evidence/" + name] = new
            files["pins.json"] = encode({**json.loads(files["pins.json"]), name: plot.digest(new)})
            doc["inputs"]["11002"]["report"] = plot.digest(new)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verified(doc, files)

    def test_independent_limits(self):
        doc, files = example()
        # A percentile endpoint can lie outside its symmetric family band.
        doc["metrics"]["relative"]["observations"][0]["ci95"][0] = -0.003
        panel = verified(doc, files)
        layout(self, plot.svg(*panel))
        for pct in (True, False):
            points = panel[0 if pct else 1]
            x, ticks = plot._axis(points, pct, 0, 235)
            self.assertIn(0, ticks)
            self.assertTrue(all(0 < x(v) < 235 for p in points for v in (*p.ci, *p.band)))

    def test_cli(self):
        doc, files = example()
        raw = encode(doc)
        files["generated.json"] = raw
        report = plot.HERE / "generated.json"
        args = ["--report", str(report)]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            plot.main(args)

        def source(path):
            return files[path.relative_to(plot.HERE).as_posix()]

        for mode, render in (("svg", plot.svg), ("markdown", plot.markdown)):
            expected = render(*verified(doc, files))
            with patch.object(Path, "read_bytes", source), redirect_stdout(StringIO()) as output:
                plot.main([*args, "--sha256", plot.digest(raw), "--format", mode])
            self.assertEqual(output.getvalue(), expected + "\n")

    def test_axis_has_references_at_typical_scale(self):
        p = plot.Point(0.004, (0.002, 0.006), (0.001, 0.007))
        x, ticks = plot._axis((p,) * 6, True, 100, 335)
        self.assertEqual(ticks, [0.0, 0.0025, 0.005, 0.0075])
        self.assertTrue(x(0) < x(plot.TARGET) < x(0.0075))
        self.assertNotEqual(plot._format(0.0049999999, True), plot._format(plot.TARGET, True))
        q = plot.Point(-0.0002, (-0.001, 0.0001), (-0.002, 0.0016))
        layout(self, plot.svg((p,) * 6, (q,) * 6))
