from html.parser import HTMLParser
import re
import unittest

from opening_influence import display


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.ids = []
        self.tabs = []
        self.rows = 0

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "label":
            self.tabs.append(a["for"])
        if tag == "summary":
            self.rows += 1


class ViewTests(unittest.TestCase):
    def test_offline_and_linked(self):
        s = display.render()
        p = Inspect()
        p.feed(s)
        p.close()
        self.assertTrue(set(p.tags).isdisjoint({"a", "script", "img", "iframe", "link"}))
        self.assertEqual(p.tabs, [f"t{i}" for i in range(4)])
        self.assertEqual(len(p.ids), len(set(p.ids)))
        self.assertEqual(p.rows, 5+4+5+5)
        for i in range(4):
            self.assertIn(f"p{i}", p.ids)
            self.assertIn(f"#t{i}:checked~#p{i}", s)
        self.assertEqual(s.count("Single-deletion range"), 7)
        self.assertIn("+0.012647", s)
        self.assertIn("−0.005322", s)
        self.assertIn("+0.247919", s)
        self.assertIn("+0.000611", s)

    def test_no_clipping_or_changed_order(self):
        s = display.render()
        for a, b in re.findall(r'left:([.0-9]+)%;width:([.0-9]+)%', s):
            self.assertTrue(0 < float(a) < 100)
            self.assertTrue(0 < float(b) < 100 - float(a))
        terms = (("q", "label", "note"),)
        for lo, p, hi in ((0, 1, .5), (-1, 0, 3), (-2, 0, 1)):
            with self.assertRaises(ValueError):
                display._panel(0, "", "", (-1, 1), terms,
                               {"q": {"mean": p, "ci95": [lo, hi],
                                      "by_domain": {"en": p, "zh": p}}}, {})
