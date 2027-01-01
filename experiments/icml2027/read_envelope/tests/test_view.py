"""Check the accessible static controls and all forty plotted values."""

from fractions import Fraction as F
from html.parser import HTMLParser
from unittest import TestCase

from read_envelope import count
from read_envelope.view import render, WIDTHS, LEVELS


class Layout(HTMLParser):
    def __init__(self):
        super().__init__()
        self.boxes = {}
        self.labels = []
        self.panels = []
        self.styles = []
        self.defaults = []
        self.stack = []

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        assert tag not in ("script", "img", "iframe", "link", "form")
        if tag not in ("meta", "input"):
            self.stack.append(tag)
        if tag == "input":
            self.boxes[props["id"]] = props["name"]
            if "checked" in props:
                self.defaults.append(props["id"])
        if tag == "label":
            self.labels.append(props["for"])
        if tag == "article":
            self.panels.append(props["id"])
        if props.get("class") == "bar":
            self.styles.append(props["style"])

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag


class Design(TestCase):
    def test_all_views(self):
        page = render()
        view = Layout()
        view.feed(page)
        view.close()
        self.assertEqual(view.stack, [])
        self.assertEqual(view.defaults, ["t10", "k0"])
        self.assertEqual(view.labels, list(view.boxes))
        self.assertEqual(len(view.boxes), 6)
        expected = []
        panels = []
        for t in LEVELS:
            for k in (0, 2):
                name = f"p{t}k{k}"
                panels.append(name)
                self.assertIn(
                    f"#t{t}:checked ~ #k{k}:checked ~ #{name}" + "{display:block}", page
                )
                for width in WIDTHS:
                    n = (width - 32) // 16 - 3 + k
                    bound = count(n, 64, 2, k, F(t, 100), strict=True)
                    expected.append(f"width:{bound/n:.6%}")
        self.assertEqual(view.panels, panels)
        self.assertEqual(view.styles, expected)
        self.assertNotIn("http:", page)
        self.assertNotIn("https:", page)
