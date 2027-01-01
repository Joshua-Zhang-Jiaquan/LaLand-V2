"""Check early termination on a generated mismatch without allocating any devices."""

from copy import deepcopy
from unittest import TestCase

from sustained_protocol import prefix_check, prefix_issues, validate
from sustained_protocol.tests.test_report import fake


class TestBeforeTiming(TestCase):
    def setUp(self):
        self.run_data, self.basis = fake()
        self.events = [self.run_data] + self.run_data["updates"][:2]

    def test_reference(self):
        original = deepcopy(self.events)
        for i, event in enumerate(self.events):
            self.assertEqual(prefix_issues(self.basis, event, i), ())
            prefix_check(self.basis, event, i, lambda vote: [vote] * 8)
        self.assertEqual(original, self.events)
        self.assertTrue(validate(self.run_data, self.basis)["usable_for_feasibility"])

    def test_changed_input(self):
        for i, keys in enumerate((("torch", "settings", "initial", "allocation"),
                                  ("state", "metrics", "data", "step", "count"),
                                  ("state", "metrics", "data", "step", "count"))):
            for key in keys:
                with self.subTest(update=i, field=key):
                    changed = dict(self.events[i], **{key: None})
                    self.assertEqual(prefix_issues(self.basis, changed, i), (key,))
                    with self.assertRaisesRegex(RuntimeError, key):
                        prefix_check(self.basis, changed, i, lambda bad: [()] * 7 + [bad])

    def test_matches_offline_verdict(self):
        for i in (1, 2):
            raw, ref = fake()
            u = raw["updates"][i - 1]
            u["state"]["clipped"]["sha256"] = "1"*64
            self.assertEqual(prefix_issues(ref, u, i), ("state",))
            self.assertFalse(validate(raw, ref)["usable_for_feasibility"])

    def test_any_failed_or_absent_peer(self):
        for votes in ([()] * 3 + [("metrics",)] + [()] * 4, [()] * 7, [()] * 9):
            with self.subTest(votes=votes), self.assertRaisesRegex(RuntimeError, "warmup 2"):
                prefix_check(self.basis, self.events[2], 2, lambda vote: votes)
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            prefix_check(self.basis, {}, 2, lambda vote: [vote] * 8)
        for count in (True, 3, -1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                prefix_issues(self.basis, None, count)
