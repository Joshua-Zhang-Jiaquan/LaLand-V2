"""Mutation checks on aggregate copies. No generated manuscript files are written."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import history_records as h
from verify import inventory


class History(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = h.load()

    def reject(self, path, value):
        data = deepcopy(self.data)
        row = data
        for k in path[:-1]:
            row = row[k]
        row[path[-1]] = value
        with self.subTest(path=path), self.assertRaises(ValueError):
            h.render(data)

    def test_build(self):
        text = h.render(self.data)
        self.assertEqual(inventory(text), (1, 6))
        for part in (r"\label{app:history}", r"\label{tab:history}",
                     "[+0.014264,+0.163939]", "[+0.012927,+0.158756]",
                     "[+0.011397,+0.154456]", "[+0.009534,+0.149501]",
                     "[-0.013846,-0.000734]", "[-0.012276,+0.000325]",
                     "[+0.067774,+0.233733]", "[+0.071117,+0.234675]",
                     "3.034984", "3.040960", "0.394745", "2.793136", "2.640240",
                     "946", "+0.067063", "1,240", "-0.017445", "+0.101288", "+0.001990",
                     "[-0.000254,+0.000779]", "[-0.000921,+0.000345]"):
            self.assertIn(part, text)
        self.assertNotIn("@@", text)
        # The publisher owns the generated file. Exercise byte equality in memory.
        with patch.object(h, "TEX") as output:
            output.read_bytes.return_value = text.encode()
            h.verify()
            output.read_bytes.return_value = text.replace("0.394745", "0.093").encode()
            with self.assertRaises(ValueError):
                h.verify()

    def test_pins_and_matched_panel(self):
        for name in h.SOURCES:
            with patch.dict(h.SOURCES, {name: "0" * 64}), self.assertRaises(ValueError):
                h.load()
        self.reject((h.PRIMARY, "archive"), "0" * 64)
        self.reject((h.PRIMARY, "model_step"), 8834)
        self.reject((h.PRIMARY, "positions"), 10**9)
        self.reject((h.PROFILE, "linked_targets"), "a" * 64)
        self.reject((h.PROFILE, "receipt_hashes", "F1-4"), "1" * 64)
        self.reject((h.PRIMARY, "histories", "draws"), 10000)
        self.reject((h.PRIMARY, "histories", "targets"), 240 * 256)

    def test_domains_and_joint_intervals(self):
        data = deepcopy(self.data)
        e = data[h.PRIMARY]["histories"]["effects"][8]
        self.assertLess(e["pointwise"][1], 0)
        self.assertGreater(e["simultaneous"][1], 0)
        self.reject((h.PRIMARY, "histories", "effects", 8, "simultaneous"), e["pointwise"])
        self.reject((h.PRIMARY, "histories", "effects", 3, "left"), "N4")
        self.reject((h.PRIMARY, "histories", "effects", 5, "descriptive"), True)
        self.reject((h.PRIMARY, "histories", "interactions", 1, "mean"), 0.)
        self.reject((h.PRIMARY, "histories", "critical"), 1.96)
        self.reject((h.PRIMARY, "histories", "checks", "F2_useful_cost"), False)
        # Domain effects must agree even when opposing changes leave the mean intact.
        e["domains"]["QA"] += .0001
        e["domains"]["English"] -= .0001
        with self.assertRaises(ValueError):
            h.render(data)

    def test_separate_opportunity_family(self):
        base = (h.PRIMARY, "offers")
        self.reject((*base, "effects", 6, "left"), "counts")
        self.reject((*base, "critical"), self.data[h.PRIMARY]["histories"]["critical"])
        self.reject((*base, "effects", 7, "hit_pp"), .01)
        self.reject((*base, "effects", 6, "corrections"), 35)
        self.reject((*base, "checks", "F2_16K_offer_support"), True)
        self.reject((*base, "checks", "F2_16K_practical"), True)
        self.reject((*base, "losses", 9, "reader"), "expected")

    def test_targets_contributions_and_missing_greedy(self):
        base = (h.PROFILE, "profile", "effects")
        self.reject((*base, 7, "groups", "unseen", "gain"), -.017445)
        self.reject((*base, 7, "groups", "far", "contribution"), .067063)
        self.reject((*base, 7, "groups", "boundary", "targets"), 0)
        self.reject((*base, 7, "domains", "math", "better"), 0)
        self.reject((*base, 7, "groups", "interior"), {})
        self.reject((*base, 9, "better"), 0)
        self.reject((*base, 11, "domains", "Chinese", "groups", "unseen", "worse"), 0)
        self.reject((h.PROFILE, "profile", "levels", 16, "reader"), "calibrated")
        self.reject((h.PROFILE, "profile", "levels", 16, "correct"), 0)
