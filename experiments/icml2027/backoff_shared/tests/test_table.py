"""Public consistency checks against an invented panel and invented parent."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from backoff_shared import raw, run, table
from backoff_shared.tests.test_analysis import sample


class Publication(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.old = sample()

    def test_render(self):
        content = run.encode(self.data).encode()
        pin = sha256(content).hexdigest()
        with patch.object(table, "parent", return_value=self.old), \
                patch("backoff_shared.raw", lambda p: content if p.name == "hidden.json" else raw(p)):
            text = table.render("hidden.json",pin)
            self.assertIn("**unmet**",text)
            self.assertNotIn("hidden.json",text)
            self.assertIn("F2 minus Qwen",text)
            self.assertIn("3,840", text)
            self.assertIn("Joint 95%",text)
            self.assertIn(pin,text)
            with self.assertRaises(ValueError):
                table.verify("hidden.json","b"*64)

    def test_tampering(self):
        for field, value in {
            "readers/F1/gain/by_domain/math": .22, "readers/F2/gain/band95": [0.,1.],
            "readers/Qwen/levels/base/mean": 0., "readers/H2/audit/prefixes": 4095,
            "readers/F2/audit/worst_prefix": .695, "readers/F1/audit/max_error": 2e-10,
            "readers/H1/levels/fixed/ci95": [0.,-1.], "readers/H2/gain/positive": True,
            "readers/H1/tracking/leave_one_out/min": float("nan"), "primary": "gap",
            "panel": "wrong", "step": 11650, "draws": 10, "decision/positive": [],
            "decision/all_positive": 0, "implementation": "x"*64, "extra": [],
            "work/short_votes": 9, "work/active_1": 4096, "work/four_kept": 16,
            "work/short_queries": 0, "work/covered": 1, "work/short_entries": 4,
            "gaps/base/mean": 7., "gaps/adaptive/negative": 123, "narrowing/mean": -.25,
        }.items():
            d = deepcopy(self.data)
            row = d
            *parts, name = field.split("/")
            for p in parts:
                row = row[p]
            row[name] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                table.check(d,self.old)
