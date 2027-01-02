import csv
from html.parser import HTMLParser
from io import StringIO
import unittest

from backoff_report.__main__ import REGIONS, inputs, export_csv, render, forest


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.nodes = []

    def handle_starttag(self, name, attributes):
        self.nodes.append((name, dict(attributes)))

    def each(self, tag):
        return [attrs for name, attrs in self.nodes if name == tag]


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()

    def test_estimates(self):
        entries = list(csv.DictReader(StringIO(export_csv(*self.data))))
        self.assertEqual(len(entries), 9)
        self.assertEqual([v["panel"] for v in entries], ["4K"]*5+["524K"]*4)
        for v in entries:
            self.assertAlmostEqual(float(v["reference"])-float(v["adaptive"]),
                                   float(v["gain"]), places=12)
            self.assertEqual(v["unit"], "bits/byte" if v["panel"]=="4K" else "nats/target")
            self.assertLessEqual(float(v["joint95_low"]),float(v["gain"]))
            self.assertGreaterEqual(float(v["joint95_high"]),float(v["gain"]))
        self.assertEqual([i for i,v in enumerate(entries) if float(v["joint95_low"])>0],
                         [0,1,2,3,5])

    def test_controls(self):
        html = render(*self.data)
        tags = Tags()
        tags.feed(html)
        self.assertFalse(tags.each("script"))
        self.assertFalse(any("src" in attrs for _,attrs in tags.nodes))
        self.assertEqual(len(tags.each("table")),5)
        self.assertEqual(len(tags.each("tbody")),5)
        self.assertEqual(len(tags.each("td")),25*6)
        self.assertEqual(len(tags.each("i")),9)
        self.assertEqual([v["id"] for v in tags.each("input") if "checked" in v], ["pick-mean"])
        self.assertEqual([v["for"] for v in tags.each("label")],["pick-"+k for k in REGIONS])
        for k in REGIONS:
            self.assertIn(f"#pick-{k}:checked~#rows-{k}",html)
            self.assertIn(f'id="rows-{k}"',html)
        self.assertEqual(tags.each("html"), [{"lang":"en"}])

    def test_never_clip_intervals(self):
        t = dict(mean=.5,band95=[.4,.6])
        with self.assertRaises(ValueError):
            forest([("4K","demo","bits/byte",1.,.5,t)],"4K",-.1,.51)


if __name__ == "__main__":
    unittest.main()
