"""Exercise the aggregate contract using only released summary data."""

from copy import deepcopy
from math import nan
from unittest import TestCase
from xml.etree.ElementTree import fromstring

from history_profile.figure import html, page, svg
from history_profile.report import HERE, check, get
from history_profile.verify import reconcile


class TestPublic(TestCase):
    def test_render_and_roundtrip(self):
        check()
        self.assertEqual(svg().encode(), (HERE / "history.svg").read_bytes())
        data = get()
        body = html()
        self.assertEqual(body.count('name="reader" checked'), 1)
        self.assertNotIn("<script", body.lower())
        self.assertNotIn("https://", body.lower())
        for m in ("F1", "F2"):
            for i in range(4):
                text = page(*data, m, i)
                self.assertIn(text, body)
                self.assertEqual(fromstring(text).get("aria-labelledby"), f"t{m}{i} d{m}{i}")

    def test_gates_and_repeated_groups(self):
        main, extra = get()
        checks = main["histories"]["checks"]
        self.assertTrue(all(checks.values()))
        self.assertFalse(any(main["offers"]["checks"].values()))
        actual = reconcile(main, extra)
        self.assertEqual(actual, dict(inside=14174, boundary=24, far=946, unseen=1240))
        self.assertEqual(extra["independent"]["targets"], 131072)
        expected = extra["profile"]["effects"][7]
        self.assertGreater(expected["groups"]["far"]["gain"], 1.)
        self.assertLess(expected["groups"]["unseen"]["gain"], 0.)

    def test_reject_malformed_public_summaries(self):
        data = get()
        for i, path, value in [
                (0, ("archive",), "bad"),
                (0, ("positions",), 1),
                (0, ("receipt_hashes", "F1-4"), "0"*64),
                (0, ("histories", "effects", 7, "simultaneous", 1), .3),
                (0, ("offers", "losses", 0, "hit_rate"), .00000002),
                (0, ("histories", "interactions", 1, "domains", "math"), 99.),
                (1, ("profile", "effects", 3, "better"), 1),
                (1, ("profile", "effects", 9, "groups", "inside", "gain"), nan),
                (1, ("profile", "levels", 3, "correct"), 0),
                (1, ("offline", 3, "arrays", "prefix_positions"), -1),
                (1, ("independent", "maximum"), .01)]:
            main, extra = deepcopy(data)
            dst = (main, extra)[i]
            for part in path[:-1]:
                dst = dst[part]
            dst[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                reconcile(main, extra)
