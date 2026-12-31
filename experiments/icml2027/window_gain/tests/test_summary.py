import json
from unittest import TestCase
from unittest.mock import patch
from window_gain import panel_table as s


class PublicSummary(TestCase):
    def setUp(self):
        self.evidence = json.loads(
            (s.HERE / "evidence/windows-11002.json").read_bytes()
        )["results"]

    def test_rebuild(self):
        self.assertEqual(s.report(), (s.HERE / "SUMMARY.md").read_text())

    def test_condition_follows_score_cap(self):
        with self.assertRaises(ValueError):
            s.language(self.evidence["ordinary"], False, 131072)
        with self.assertRaises(ValueError):
            s.language(self.evidence["constructed"], False, 65536)

    def test_gain_sign_and_linked_arms(self):
        panel = self.evidence["constructed"]
        m = panel["metrics"]["nll"]
        for key in ("F2_gain", "H1_vs_F2_full", "F2_vs_F1_gain"):
            row = m[key]
            row["by_domain"]["english"] += 0.125
            row["by_domain"]["chinese"] -= 0.125
            with self.assertRaises(ValueError):
                s.language(panel, False, 131072)
            row["by_domain"]["english"] -= 0.125
            row["by_domain"]["chinese"] += 0.125

    def test_revision_totals(self):
        row = self.evidence["injected"]["arms"]["F1"]
        row["all"]["latest"] += 1
        with self.assertRaises(ValueError):
            s.retrieval(row, 131072)

    def test_missing_middle_observation(self):
        with (
            patch.dict(s.PINS, {11002: s.PINS[11002]}, clear=True),
            self.assertRaises(ValueError),
        ):
            s.report()
