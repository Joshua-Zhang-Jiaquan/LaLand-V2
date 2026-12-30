"""Synthetic falsification checks with no corpus, model or retrieval inputs."""

import json
import unittest

import numpy as np
from bridge_probe.conditional import ConditionalIndex

from direct_match import synthetic


class SyntheticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic._family(synthetic.SEED, 8)
        cls.report = synthetic.report()

    def test_outside_interventions_keep_the_pair_query_and_proposal_fixed(self):
        base = self.rows["unrelated"]
        for name in (
            "newer_replacement",
            "older_replacement",
            "agreeing_duplicate",
            "near_rival",
            "hash_collision",
        ):
            row = self.rows[name]
            np.testing.assert_array_equal(row.prefix[[1, 2, 4]], base.prefix[[1, 2, 4]])
            np.testing.assert_array_equal(row.proposals, base.proposals)
        newer, older = self.rows["newer_replacement"], self.rows["older_replacement"]
        np.testing.assert_array_equal(newer.prefix[[3, 1, 2, 0, 4]], older.prefix)
        self.assertFalse(np.array_equal(newer.answer, older.answer))
        np.testing.assert_array_equal(newer.prefix[3, 8:12], newer.answer)
        np.testing.assert_array_equal(older.prefix[1, 8:12], older.answer)
        np.testing.assert_array_equal(
            ConditionalIndex().extend(newer.prefix.ravel()).frequency,
            ConditionalIndex().extend(older.prefix.ravel()).frequency,
        )

    def test_collision_has_no_token_overlap(self):
        row = self.rows["hash_collision"]
        self.assertFalse(np.isin(row.prefix[3], row.prefix[[1, 2, 4]]).any())
        self.assertEqual(
            self.report["conditions"]["hash_collision"]["vetoed_correct"], len(synthetic.WIDTHS)
        )

    def test_relabeling_and_shifts_are_content_preserving(self):
        a = self.rows["unrelated"].prefix
        b = self.rows["relabeled"].prefix
        self.assertFalse(np.isin(a, b).any())
        np.testing.assert_array_equal(
            np.equal.outer(a.ravel(), a.ravel()), np.equal.outer(b.ravel(), b.ravel())
        )
        for name, slot in (("query_shift", 4), ("source_shift", 1)):
            moved = self.rows[name].prefix
            self.assertFalse(np.array_equal(a[slot], moved[slot]))
            np.testing.assert_array_equal(np.sort(a), np.sort(moved))

    def test_outcomes_and_count_probes(self):
        n = len(synthetic.WIDTHS)
        selected = {
            "singleton_correct": (
                "unrelated",
                "relabeled",
                "query_shift",
                "source_shift",
                "second_slot",
                "repeated_four_pairs",
            ),
            "singleton_wrong": ("absent_near_key",),
            "vetoed_wrong": ("newer_replacement",),
            "vetoed_correct": (
                "older_replacement",
                "agreeing_duplicate",
                "near_rival",
                "hash_collision",
            ),
        }
        declined = {
            "tie_without_room",
            "stronger_without_room",
            "repeated_three_pairs",
            "partial_record",
            "wrong_proposal",
            "missing_proposal",
        }
        cells = self.report["conditions"]
        self.assertEqual(set(cells), declined.union(*selected.values()))
        for name, counts in cells.items():
            self.assertEqual(counts["queries"], n)
            for rule in ("local", "singleton"):
                self.assertEqual(
                    counts[rule + "_accepted"], counts[rule + "_correct"] + counts[rule + "_wrong"]
                )
            for outcome, names in selected.items():
                self.assertEqual(counts[outcome], n if name in names else 0, name)
            self.assertEqual(
                counts["local_correct"], counts["singleton_correct"] + counts["vetoed_correct"]
            )
            self.assertEqual(
                counts["local_wrong"], counts["singleton_wrong"] + counts["vetoed_wrong"]
            )
            expected = sum(width - 1 for width in synthetic.WIDTHS)
            if name in declined:
                expected = 0
            elif name == "repeated_four_pairs":
                expected = 4 * n
            elif name == "absent_near_key":
                expected = 6 * n
            self.assertEqual(counts["frequency_probes"], expected, name)

    def test_aggregate_only(self):
        data = json.loads(json.dumps(self.report, allow_nan=False))
        for metric, total in data["total"].items():
            self.assertEqual(total, sum(row[metric] for row in data["conditions"].values()))
        self.assertTrue(
            all(
                type(v) is int and v >= 0
                for row in data["conditions"].values()
                for v in row.values()
            )
        )
        work = data["work"]
        self.assertEqual(work["guard_calls"], data["total"]["queries"])
        self.assertEqual(work["frequency_probes"], data["total"]["frequency_probes"])
        self.assertEqual(work["max_probes_per_query"], max(synthetic.WIDTHS) - 1)
        self.assertEqual(work["pointer_evaluations"], 0)
        self.assertEqual(work["retrieval_calls"], 0)
