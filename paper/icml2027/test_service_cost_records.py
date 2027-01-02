"""Public-only checks of the serial cost appendix and reader decisions."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
import re

import service_cost_records as c
from verify import inventory


class ServiceCost(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = c.load()

    def reject(self, path, value, check=c.render):
        changed = deepcopy(self.d)
        record = changed
        for k in path[:-1]:
            record = record[k]
        self.assertNotEqual(record[path[-1]], value)
        record[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            check(changed)

    def test_typeset_scope_and_counts(self):
        text = c.render(self.d)
        self.assertEqual(inventory(text), (1, 4))
        self.assertEqual(text.count(r"\subsection{"), 1)
        self.assertEqual(text.count(r"\label{app:service-cost}"), 1)
        self.assertEqual(text.count(r"\label{tab:service-cost}"), 1)
        self.assertEqual(text.count(r"\ref{tab:service-cost}"), 1)
        body = re.sub(r"\\(?:label|ref)\{[^}]+\}", "", text)
        self.assertNotRegex(body, r"[:;]|@[A-Z0-9_]+@|github|LaLand|/tmp|[0-9a-f]{40}|newcommand")
        flat = " ".join(text.split())
        for phrase in ("one CPU thread", "33 supplied tokens", "16 matched development",
                       "cleanup after token 33", "3,840 prompt tokens", "16,128 prompt tokens",
                       "8.189 seconds for GR and 0.134 for R0", "6.3--9.4\\%", "98.75\\%",
                       "11 and 13 of 16 pairs", "97.5\\%", "64 reused histories", "7,522 correct",
                       "Joint 95\\% intervals", "13 loss contrasts", "20,000 bootstrap draws"):
            self.assertIn(phrase, flat)
        c.verify()
        with patch.object(c, "TEX") as artifact:
            artifact.read_bytes.return_value = text.replace("CPU", "GPU").encode()
            with self.assertRaises(ValueError):
                c.verify()

    def test_ratios_and_signs(self):
        text = c.render(self.d)
        for expr in (r"GR/N4 & \(9.914\,[9.632,10.126]\) & \(3.527\,[3.400,3.626]\)",
                     r"GR/C16 & \(9.666\,[9.491,9.964]\) & \(3.469\,[3.347,3.544]\)",
                     r"R0/N4 & \(1.063\,[1.041,1.080]\) & \(1.066\,[1.055,1.077]\)",
                     r"R0/C16 & \(1.087\,[1.077,1.097]\) & \(1.094\,[1.084,1.102]\)",
                     r"1.0093\,[0.9997,1.0192]", r"1.0094\,[1.0052,1.0206]",
                     r"0.0020\,[-0.0085,0.0125]", r"0.0329\,[-0.0074,0.0732]",
                     r"0.0325\,[0.0174,0.0477]"):
            self.assertIn(expr, text)
        # Changing to a total-time ratio would preserve the decision here.
        pair = self.d[c.PAIR]["summary"]["clocks"]["cpu"]["8"]
        self.reject((c.PAIR, "summary", "clocks", "cpu", "8", "median_pair_ratio"), pair["ratio"])

    def test_source_pins_and_header_links(self):
        self.assertEqual((len(c.SOURCES), c.SHARED), (4, set()))
        for name in c.SOURCES:
            with patch.dict(c.SOURCES, {name: "0" * 64}), self.assertRaises(ValueError):
                c.load()
        for name, field in ((c.PAIR, "parent"), (c.R0, "offline"), (c.R0, "pair"),
                            (c.GR, "fit"), (c.R0, "design"), (c.GR, "joint")):
            d = deepcopy(self.d)
            d[name]["header"][field] = "0" * 64
            d[name]["basis"] = c.digest(d[name]["header"])
            with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                c.provenance(d)
        self.reject((c.PAIR, "basis"), "0" * 64, c.provenance)
        self.reject((c.SCORE, "registration", "step"), 8834, c.provenance)
        self.reject((c.SCORE, "panel_digest"), "1" * 64, c.provenance)
        self.reject((c.SCORE, "linked_targets"), "1" * 64, c.provenance)
        self.reject((c.R0, "summary", "draws"), 20000, c.provenance)

    def test_time_and_control_consistency(self):
        def check(d):
            c.trial(d[c.R0]["summary"], "R0")

        self.reject((c.R0, "summary", "targets_per_path"), 16384, check)
        self.reject((c.R0, "summary", "unit"), "ms", check)
        self.reject((c.R0, "summary", "paths", "R0", "index_bytes"), 7333976, check)
        self.reject((c.R0, "summary", "paths", "GL", "cpu", "closed", "median"), 2., check)
        self.reject((c.R0, "summary", "quality", "C16", "nll", "mean"), .03291, check)
        path = (c.R0, "summary", "ratios", "cpu", "R0/N4", "eight")
        self.reject((*path, "ci9875"), [1., 1.30000001], check)
        self.reject((*path, "within"), 11, check)
        self.reject((c.R0, "summary", "decision", "all"), False, check)

    def test_fresh_gr_trial(self):
        def check(d):
            c.implementation(d[c.PAIR]["summary"], d[c.GR]["summary"]["paths"]["GR"])

        self.reject((c.PAIR, "summary", "errors", "between"), 1e-15, check)
        self.reject((c.PAIR, "summary", "paths", "optimized", "hits"), 201, check)
        self.reject((c.PAIR, "summary", "local_cpu_improvement"), True, check)
        cut = (c.PAIR, "summary", "clocks", "cpu", "8")
        self.reject((*cut, "ci975"), [1.00001, 1.02], check)
        self.reject((*cut, "optimized_faster"), 12, check)
        self.reject((*cut, "by_first", "original", "ratio"), 1., check)
        self.reject((*cut, "by_first", "original", "pairs"), 9, check)

    def test_joint_quality_reconstruction(self):
        def check(d):
            c.quality(d[c.SCORE])

        s = (c.SCORE, "comparison")
        self.reject((*s, "documents"), 16, check)
        self.reject((*s, "checks", "primary"), True, check)
        self.reject((*s, "checks", "retention"), True, check)
        self.reject((*s, "effects", 0, "broken"), 213, check)
        self.reject((*s, "effects", 1, "mean"), .03253, check)
        self.reject((*s, "effects", 1, "right"), "GL", check)
        # The calibrated gain excludes zero only in its pointwise interval.
        narrow = self.d[c.SCORE]["comparison"]["effects"][2]["pointwise"]
        self.assertGreater(narrow[0], 0.)
        self.reject((*s, "effects", 2, "simultaneous"), narrow, check)
        self.reject((*s, "effects", 12, "sd"), .03, check)
        self.reject((c.SCORE, "independent", "critical"), 2., check)
