"""Check domain controls and ensure interval labels do not migrate into slices."""
import csv
from html.parser import HTMLParser
from io import StringIO
from math import exp
import unittest

from backoff_report import ordinary as chart


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []

    def handle_starttag(self, tag, attrs):
        self.items.append((tag,dict(attrs)))


class Ordinary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = chart.inputs()

    def test_controls(self):
        page = chart.html(*self.data)
        parser = Markup()
        parser.feed(page)
        tabs = [d for tag,d in parser.items if tag=="input"]
        self.assertEqual(sum("checked" in d for d in tabs),1)
        self.assertEqual([d["id"] for d in tabs],["pick-"+k for k in chart.REGIONS])
        self.assertEqual([d["aria-controls"] for d in tabs],
                         [d["id"] for tag,d in parser.items if tag=="section"])
        self.assertEqual([d["id"] for d in tabs],[d["for"] for t,d in parser.items if t=="label"])
        for k in chart.REGIONS:
            self.assertIn("#pick-"+k+":checked ~ #pane-"+k+"{display:block}",page)
        self.assertFalse(any(t in ("script","iframe","img","link","form") or "src" in a
                             for t,a in parser.items))
        for directory in ("tmp","inspire","home","Users","mnt","opt","etc","root"):
            self.assertNotIn(f"/{directory}/",page)
        self.assertIn("1.303×",page)
        self.assertIn("27,130",page)
        self.assertIn("34,310",page)

    def test_export(self):
        old,votes,_ = self.data
        rows = list(csv.DictReader(StringIO(chart.csv(*self.data))))
        self.assertEqual(len(rows),67)
        self.assertEqual(len([r for r in rows if r["low95"]]),5)
        self.assertEqual((rows[-1]["low95"],rows[-1]["high95"]),("",""))
        self.assertTrue(all(x["domain"]=="All four" for x in rows[:-2] if x["high95"]))
        self.assertEqual([x["domain"] for x in rows[-2:]],["cpu","wall"])
        self.assertLess(float(rows[7]["low95"]),0)
        self.assertGreater(float(rows[9]["low95"]),0)
        for name in chart.REGIONS:
            x,_,parts = chart.region(old,votes,name)
            self.assertEqual(sum(n for _,n,_ in parts[:2]),parts[2][1])
            self.assertAlmostEqual(parts[2][2],x["native4"]-x["intact"])
            self.assertIn(f"{exp(x['intact']):.2f} PPL",chart.html(*self.data))
        with self.assertRaises(ValueError):
            chart.region(old,votes,"held-out")
