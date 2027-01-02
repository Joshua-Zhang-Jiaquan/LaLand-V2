"""Regression checks for the two joint families and equal-count intervention."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import query_intervention_records as q
from verify import inventory


class QueryIntervention(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = q.load()

    def reject(self, path, replacement):
        data = deepcopy(self.data)
        node = data
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = replacement
        # Exercise the independent arithmetic even when the primary digest agrees.
        if path[0] == q.PRIMARY:
            data[q.PROFILE]["primary_digest"] = q.digest(data[q.PRIMARY]["intervention"])
        with self.subTest(path=path), self.assertRaises(ValueError):
            q.render(data)

    def test_table_and_verifier(self):
        text = q.render(self.data)
        self.assertEqual(inventory(text), (1, 4))
        for term in (r"\label{tab:query-intervention}", r"\(10^{-3}\)",
                     r"+0.338\,[-0.365,+1.042]", r"-0.030\,[-0.638,+0.579]",
                     r"+6.511\,[-6.493,+19.516]", r"\(-0.0000582\)",
                     "[-0.0006535,+0.0005372]", "corrected 21", "introduced 27",
                     "ahead by 6", "external reader's query", "trained separately"):
            self.assertIn(term, text)
        self.assertNotRegex(text, r"@[A-Z]+@|LaLand|github\.com|;")
        with patch.object(q, "TEX") as output:
            output.read_bytes.return_value = text.encode()
            q.verify()
            output.read_bytes.return_value = text.replace("ahead by 6", "behind by 6").encode()
            with self.assertRaises(ValueError):
                q.verify()

    def test_pins_and_receipts(self):
        for key in q.SOURCES:
            with patch.dict(q.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                q.load()
        for source, field in ((q.PRIMARY, "linked_targets"), (q.PROFILE, "primary_digest"),
                              (q.PROFILE, "panel_digest")):
            self.reject((source, field), "0" * 64)
        self.reject((q.PROFILE, "input_receipts", "F1-16"), "0" * 64)
        self.reject((q.PRIMARY, "receipt_hashes", "F2single-4"), "0" * 64)
        self.reject((q.PRIMARY, "model_step"), 8834)
        self.reject((q.PRIMARY, "split"), "test")

    def test_full_intervention_guards(self):
        path = (q.PROFILE, "guards")
        self.reject((*path, "mutated"), 127)
        for position, path_name, key in ((0, "identity", "query_calls"), (1, "alternate", "blocks"),
                                         (1, "single", "calls")):
            self.reject((*path, "widths", position, path_name, key), 2)

    def test_distinct_joint_families(self):
        primary = self.data[q.PRIMARY]["intervention"]
        self.reject((q.PROFILE, "comparison", "critical"), primary["critical"])
        for source, family in ((q.PRIMARY, "intervention"), (q.PROFILE, "comparison")):
            cell = (source, family, "effects", 8)
            row = self.data[source][family]["effects"][8]
            self.reject((*cell, "simultaneous"), row["pointwise"])
            self.reject((*cell, "descriptive"), True)
            self.reject((*cell, "sd"), row["sd"] / 2)
            self.reject((source, family, "draws"), 10000)

    def test_interaction_decisions_and_domain_signs(self):
        path = (q.PRIMARY, "intervention")
        for gate in ("synergy", "useful_second_query"):
            self.reject((*path, "checks", gate), True)
        domains = self.data[q.PRIMARY]["intervention"]["effects"][11]["domains"]
        self.reject((*path, "effects", 11, "domains"),
                    {**domains, "English": domains["Chinese"], "Chinese": domains["English"]})
        self.reject((q.PROFILE, "comparison", "effects", 10, "kind"), "equal")
        self.reject((q.PROFILE, "comparison", "losses", 11, "arm"), "single")

    def test_paired_targets_and_decomposition(self):
        path = (q.PROFILE, "comparison", "diagnostics", 6)
        self.reject((*path, "query", "fixed"), 27)
        self.reject((*path, "query", "broken"), 21)
        self.reject((*path, "total", "mean"), .0065)
        self.reject((*path, "equal", "ties"), 1)
        self.reject((*path, "groups", "unseen", "contribution"), 0.)
        self.reject((*path, "groups", "inside", "fixed"), 19)
        self.reject((*path, "groups", "far", "targets"), 947)
