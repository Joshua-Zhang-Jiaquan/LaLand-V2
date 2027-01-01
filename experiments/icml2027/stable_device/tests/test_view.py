"""Generated fixtures for the standalone clock view."""
from copy import deepcopy
from html.parser import HTMLParser
from unittest import TestCase

from generated_device.verify_result import validate
from sustained_protocol import validate as profile
from sustained_protocol.tests.test_report import fake
from stable_device.view import page


class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        keys = dict(attrs)
        if "id" in keys:
            if keys["id"] in self.ids:
                raise ValueError("duplicate element")
            self.ids.add(keys["id"])
        if "src" in keys or "href" in keys:
            raise ValueError("external dependency")


class View(TestCase):
    @classmethod
    def setUpClass(cls):
        raw, ref = fake()
        cls.a = validate(ref)
        cls.b = dict(profile(raw, ref), launcher_seconds=2002.)

    def test_summary_only(self):
        text = page(self.a, self.b, ["a"*64, "c"*64])
        self.assertIn("209,715", text)
        self.assertIn("95% interval", text)
        self.assertIn("0.0%", text)
        self.assertIn("111–120", text)
        self.assertNotRegex(text, r"@[A-Z]+@")
        parser = Scan()
        parser.feed(text)
        self.assertTrue({"cut", "fill", "mark", "gap", "rate", "reset", "match"} <= parser.ids)

    def test_recompute(self):
        for name in ("wall", "synchronized"):
            modified = deepcopy(self.b)
            modified["rates"][name]["block_seconds"][0] *= 1.5
            with self.assertRaises(ValueError):
                page(self.a, modified, [])

    def test_refuse_missing_proof(self):
        with self.assertRaises(ValueError):
            page(self.a, dict(self.b, usable_for_feasibility=False), [])
