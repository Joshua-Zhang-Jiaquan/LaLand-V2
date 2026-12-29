"""Aggregate-level review, with no need to open any scored examples."""

from copy import deepcopy
import json
import unittest
from position_control import review as r


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((r.HERE / "evidence.json").read_bytes())
        cls.prior = json.loads(r.PRIOR.read_bytes())

    def test_published(self):
        self.assertEqual(r.verify(), self.data["results"]["primary"])
        with self.assertRaisesRegex(ValueError, "public aggregate"):
            r.verify(pin="0" * 64)

    def test_source_scope(self):
        for k, value in (
            ("split", "dev"),
            ("eligible_for_nomination", True),
            ("views", [0, 1]),
            ("fit", "a" * 64),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                r.check(dict(self.data, source=dict(self.data["source"], **{k: value})), self.prior)

    def test_negative_controls(self):
        for path in (
            ("questions",),
            ("labels",),
            ("primary", "eligible"),
            ("primary", "net"),
            ("primary", "change"),
            ("groups", "two", "total", "success_counts", "lookup_hit", "multiple"),
            ("groups", "four", "total", "views", 3, "lookup_wrong"),
            ("groups", "two", "first", "rows"),
            ("groups", "four", "total", "contrast", "target_hit", "win"),
            ("groups", "two", "math", "questions"),
            ("groups", "all", "total", "scored_top_changed"),
            ("groups", "all", "update", "views", 0, "complete"),
        ):
            altered = deepcopy(self.data)
            p = altered["results"]
            for k in path[:-1]:
                p = p[k]
            p[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.check(altered, self.prior)

    def test_prior_by_task(self):
        old = deepcopy(self.prior)
        old["linked"]["by_task"]["related"]["accepted_correct"]["lookup"] += 1
        with self.assertRaisesRegex(ValueError, "original accepted counts"):
            r.check(self.data, old)

    def test_subset_complements(self):
        r.nested({"questions": 10, "good": 6}, {"questions": 6, "good": 2})
        with self.assertRaises(ValueError):
            r.nested({"questions": 10, "good": 6}, {"questions": 6, "good": 1})
