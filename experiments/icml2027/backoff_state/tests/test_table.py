"""Numerical reducer to standard-library table, with synthetic inputs only."""

from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from backoff_state import analysis, run, table as t
from backoff_state.tests.test_analysis import fixture


def sample(active):
    items, old = fixture(active)
    data = dict(version="backoff-state-v1", design=t.DESIGN, implementation=t.CODE,
                parent=t.PARENT, step=11778, arm="F2", positions=10**10, seed=42,
                split="development", population="constructed", select=False,
                width=524288, opening=258048, pairs=20, targets=10240, numpy=old["numpy"],
                **analysis.summarize(items, old))
    return data, old


def render(data, old, pin=None):
    raw = json.dumps(data).encode()
    with patch.object(t, "parent", return_value=old), \
            patch("short_report_262.evidence.payload", return_value=raw):
        return t.render("synthetic.json", pin or sha256(raw).hexdigest())


class Table(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.old = sample(True)

    def reject(self, changes):
        for path, value in changes.items():
            altered = deepcopy(self.data)
            row = altered
            *parts, key = path.split("/")
            for k in parts:
                row = row[int(k) if k.isdecimal() else k]
            row[key] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                render(altered, self.old)

    def test_success_and_no_support(self):
        self.assertEqual(run.implementation(), t.CODE)
        yes, no = render(self.data, self.old), render(*sample(False))
        self.assertIn("**met**", yes)
        self.assertIn("**unmet**", no)
        for text in yes, no:
            self.assertNotIn("synthetic.json", text)
            self.assertIn("Joint 95%", text)
            self.assertIn("Drop losses", text)
            self.assertIn("Remote correct", text)
            for view in t.VIEWS:
                for label in ("english", "chinese", "length 3"):
                    self.assertIn(f"| {view} | {label} |", text)

    def test_pins_and_decision(self):
        with self.assertRaises(ValueError):
            render(self.data, self.old, "a"*64)
        self.reject({"parent": "f"*64, "design": "b"*64, "implementation": "c"*64,
                     "step": 11650, "positions": 10**10-1, "select": 0, "targets": 10239,
                     "criteria/joint": 1, "criteria/positive_lower": [], "bootstrap/seed": 0,
                     "max_error": 2e-10, "unrelated": True})

    def test_coverage(self):
        self.reject({"results/all/contrasts/base": {},
                     "activity/all/eligible": 10240,
                     "activity/all/views/intact/keys/1/active": None,
                     "activity/all/views/intact/keys/1/votes": True,
                     "activity/chinese/views/buffer/remote": 1,
                     "activity/english/views/exchange/keys/2/covered": 8192,
                     "activity/all/views/intact/active_pairs": 21,
                     "activity/all/effects/backup": {},
                     "activity/english/effects/buffer/changed_gain": 1e7,
                     "activity/all/effects/base/positive": 0.,
                     "activity/all/effects/base/wins": 0})

    def test_losses_and_bounds(self):
        self.reject({"regret/backoff/worst_prefix": 0.7,
                     "regret/fixed/worst_token": 0.03,
                     "results/all/levels/base/mean": 4.1,
                     "results/later/contrasts/base/losses_removed": 3,
                     "results/all/contrasts/exchange/without_worst": -99.,
                     "results/first/contrasts/base/median": -1.,
                     "results/later/contrasts/uniform": {},
                     "results/all/contrasts/buffer/band95": [0., 0.],
                     "results/all/contrasts/fixed/mean": float("inf")})
