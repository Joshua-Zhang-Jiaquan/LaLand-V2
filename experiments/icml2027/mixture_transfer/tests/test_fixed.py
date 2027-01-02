"""Tests for the prespecified follow-up family and attribution boundaries."""

from copy import deepcopy
import unittest

from mixture_transfer import fixed


class MatchedStudy(unittest.TestCase):
    def setUp(self):
        self.source, self.means, self.previous = fixed.entries()

    def altered(self, edit):
        r = deepcopy(self.source)
        edit(r)
        with self.assertRaises(ValueError):
            fixed.verify(r, self.means, self.previous)

    def test_all_forecasts(self):
        scores, tests = fixed.verify(self.source, self.means, self.previous)
        self.assertEqual((len(scores), len(tests)), (16, 18))
        self.assertEqual((fixed.HERE / "FIXED.md").read_text(), fixed.render())
        self.assertTrue(tests["credit.final vs contextual"]["meets"])
        for key, (_, other) in fixed.TESTS.items():
            if other in fixed.combine.READS:
                self.assertFalse(tests[key]["meets"])
        for name, (early, later, share) in fixed.decompose(scores).items():
            self.assertAlmostEqual(early + later, scores["contextual"] - scores[fixed.ARM])
            self.assertAlmostEqual((1. - share) * (early + later), scores[name] - scores[fixed.ARM])

    def test_chart_and_controls(self):
        from xml.etree import ElementTree
        from mixture_transfer.fixed_figure import svg, html, ROWS
        figure = svg()
        doc = html()
        self.assertEqual(figure, (fixed.HERE / "fixed.svg").read_text())
        tag = "{http://www.w3.org/2000/svg}"
        root = ElementTree.fromstring(figure)
        self.assertEqual(len(root.findall(f".//{tag}circle")), 5)
        self.assertIn(figure, doc)
        self.assertNotIn("<script", doc.lower())
        self.assertEqual(doc.count('type="radio"'), len(ROWS))
        self.assertEqual(doc.count(" checked>"), 1)
        self.assertEqual(doc.count("<output "), len(ROWS))
        for k, _ in ROWS:
            self.assertIn(f"{self.source['loss']['credit.final vs ' + k]['mean']:.6f}", doc)
        self.assertIn("88.5%", figure)

    def test_membership(self):
        self.altered(lambda r: r.update(n=63))
        self.altered(lambda r: r.update(protocol=fixed.PRIMARY))
        self.altered(lambda r: r["means"].pop("credit.initial"))
        self.altered(lambda r: r["loss"].pop("plain.final vs plain.initial"))

    def test_dependent_effects(self):
        key = "plain.final vs plain.initial"
        def shift(r):
            x = r["loss"][key]["domains"]
            x["1"] += 1.e-4
            x["0"] -= 1.e-4
        self.altered(shift)
        self.altered(lambda r: r["loss"][key].update(without_best=1.))
        self.altered(lambda r: r["loss"][key].update(meets=True))
        self.altered(lambda r: r["loss"][key].update(wins=22))

    def test_families(self):
        self.altered(lambda r: r["loss"]["credit.final vs native"].update(
            adjusted=self.previous["credit.final.constant2 vs native"]["adjusted"]))
        self.altered(lambda r: r["loss"]["credit.final vs contextual"].update(ci95=[.001, .033]))
        self.altered(lambda r: r["loss"]["credit.final vs follow.final"].update(p=.1))

    def test_zero_denominator(self):
        a, *_ = fixed.verify(self.source, self.means, self.previous)
        x = dict(a, contextual=a[fixed.ARM])
        self.assertTrue(all(v[2] is None for v in fixed.decompose(x).values()))
