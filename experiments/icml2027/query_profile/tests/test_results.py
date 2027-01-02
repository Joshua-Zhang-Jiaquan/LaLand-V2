"""Verify that the on-disk evidence and the two public views agree."""

from copy import deepcopy
import unittest
from xml.etree import ElementTree

from query_profile import HERE, N
from query_profile.audit import PRIMARY, digest, entries, reconcile, standard_table
from query_profile.figure import html, page, get, svg, PANEL
from query_profile.report import check, render


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = entries()

    def test_regenerate(self):
        check()
        a, b = self.original
        self.assertEqual(b["primary_digest"], digest(a["intervention"]))
        self.assertEqual(standard_table(a["intervention"]), (PRIMARY / "TABLES.md").read_text())
        self.assertEqual(render(a, b), (HERE / "TABLES.md").read_text())
        self.assertEqual(svg(), (HERE / "queries.svg").read_text())
        self.assertTrue((HERE / "README.md").exists())

    def test_output_choices(self):
        data = get()
        body = html()
        self.assertEqual(body.count('name="reader" checked'), 1)
        self.assertNotIn("<script", body.lower())
        for w in (16, 4):
            for r in PANEL:
                fig = page(*data, w, r)
                self.assertEqual(ElementTree.fromstring(fig).tag, "{http://www.w3.org/2000/svg}svg")
                self.assertEqual(body.count(fig), 1)

    def test_read_count_and_admission(self):
        for ref, key in [("identity", "query_calls"), ("single", "blocks"), ("alternate", "calls")]:
            a, b = deepcopy(self.original)
            b["guards"]["widths"][1][ref][key] -= 1
            with self.assertRaises(ValueError):
                reconcile(a, b)
        a, b = deepcopy(self.original)
        b["input_receipts"]["F2single-16"] = b["input_receipts"]["F2-16"]
        with self.assertRaises(ValueError):
            reconcile(a, b)

    def test_unlinked_scores(self):
        a, b = deepcopy(self.original)
        a["intervention"]["checks"]["synergy"] = not a["intervention"]["checks"]["synergy"]
        with self.assertRaises(ValueError):
            reconcile(a, b)
        b["primary_digest"] = digest(a["intervention"])
        with self.assertRaises(ValueError):
            reconcile(a, b)

    def test_effects_and_coverage(self):
        for action in range(6):
            a, b = deepcopy(self.original)
            s = b["comparison"]
            if action == 0:
                s["effects"][8]["domains"]["math"] += .1
            elif action == 1:
                s["effects"][7]["simultaneous"][1] -= .001
            elif action == 2:
                s["diagnostics"][1]["query"]["broken"] += 1
            elif action == 3:
                s["diagnostics"][3]["groups"]["far"]["targets"] -= 1
            elif action == 4:
                b["independent"]["primary"]["critical"] += 1.e-6
            else:
                b["panel_digest"] = "0"*64
            with self.assertRaises(ValueError):
                reconcile(a, b)

    def test_hit_telescope(self):
        levels, detail = reconcile(*self.original)
        self.assertEqual(len(levels), 27)
        self.assertEqual(len(detail), 9)
        for item in detail.values():
            def net(key):
                row = item[key]
                return row["fixed"]-row["broken"]
            self.assertEqual(net("equal")+net("query"), net("total"))
            self.assertEqual(sum(v["targets"] for v in item["groups"].values()), N)
