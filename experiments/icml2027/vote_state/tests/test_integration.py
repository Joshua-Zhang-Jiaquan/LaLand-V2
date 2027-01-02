"""Generated episodes, independent draws, integrity failures and public checks."""

from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

from backoff_state import EMPTY
from calibrated_cache import State as Inner
from vote_state import DIFFS, SCOPES, header, wire
from vote_state.observe import summary, trajectory
from vote_state.report import reconcile, render
from vote_state.stats import contrasts, summarize


def example():
    opening = np.arange(64, dtype=np.uint32)
    y = tuple((2, 10, 2, 0, 14, 3, 10, 9)[i % 8] for i in range(256))
    native = np.full(256, np.log(64.))
    rows, groups = [], []
    for i in range(256):
        choices = (
            (((107, 4, 5), (88, 8, 6), (10, 10, 6)), EMPTY),
            ((), (((83, 10), (10, 10)), ((82, 11),), ((95, 2), (8, 8)))),
            ((), EMPTY),
            ((), (((120, 2),), (), ())),
            (((14, 14, 6),), EMPTY),
        )
        row, group = choices[i % len(choices)]
        rows.append(row)
        groups.append(group)
    known = []
    s = Inner()
    for i in range(256):
        value, s = s.predict(rows[i], groups[i], 128+i).observe(y[i], float(native[i]))
        known.append(value)
    return opening, 128, y, native, rows, groups, known


class Trust(unittest.TestCase):
    def test_joint_law_and_reference(self):
        args = example()
        sample = trajectory(*args)
        self.assertEqual(sample["losses"]["keep"], args[-1])
        self.assertLess(sample["checks"]["rate_error"], 2e-10)
        self.assertEqual(sum(x["active"] for x in sample["work"].values()), 205)
        self.assertEqual(sum(x["eligible"] for x in sample["work"].values()), 154)
        self.assertTrue(any(a != b for a, b in zip(sample["losses"]["keep"],
                                                   sample["losses"]["safe"], strict=True)))
        wrong = args[-1].copy()
        wrong[0] += 1.e-9
        with self.assertRaisesRegex(ValueError, "original law"):
            trajectory(*args[:-1], wrong)

    def test_wrong_window_rejected(self):
        with self.assertRaisesRegex(ValueError, "wrong trace"):
            trajectory(np.arange(4, dtype=np.uint32), 3, [], [], [], [], [])

    def test_panel_reduction(self):
        args = example()
        a = trajectory(*args)
        item = summary(a, a, args[3], args[-1])
        data = dict(header("ordinary"), **summarize("ordinary", [item] * 240))
        # Generated data are never accepted as the production panel.
        with self.assertRaisesRegex(ValueError, "reference trajectory"):
            reconcile(data)
        with patch("vote_state.report._original", return_value={}):
            digest = sha256(wire(data)).hexdigest()
            report = render(data, digest)
            self.assertIn("61,440", report)
            self.assertIn("did not pass", report)
            self.assertEqual(data["critical"], 0.)
            for key in ("scale", "better", "mean", "trimmed"):
                bad = deepcopy(data)
                bad["effects"]["keep"][key] += 1
                with self.assertRaises(ValueError):
                    reconcile(bad)
            with self.assertRaisesRegex(ValueError, "unverified"):
                render(data, "0"*64)

    def test_reductions_and_domain_balance(self):
        for panel, (_, _, n, names) in SCOPES.items():
            rng = np.random.default_rng(18)
            x = rng.normal(size=(n * len(names) * 2, len(DIFFS)))
            x[:, 0] = np.arange(len(names)).repeat(n * 2)
            s = contrasts(panel, x)
            self.assertLess(s["resample_error"], 1e-12)
            self.assertGreater(s["critical"], 1.)
            self.assertEqual(s["effects"]["keep"]["scale"], 0.)
            self.assertFalse(s["decisions"]["trust"])
            for j, (k, _) in enumerate(DIFFS):
                self.assertAlmostEqual(s["effects"][k]["mean"], x[:, j].mean(), places=12)
            with self.assertRaises(ValueError):
                contrasts(panel, x[:-1])
