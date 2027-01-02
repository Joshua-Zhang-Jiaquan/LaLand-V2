"""Exercise public bindings and numeric checks with synthetic corruptions only."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import reader_endpoint_records as r
from verify import inventory


class ReaderEndpointRecords(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = r.load()

    def reject(self, path, value):
        changed = deepcopy(self.data)
        place = changed
        for key in path[:-1]:
            place = place[key]
        self.assertNotEqual(place[path[-1]], value)
        place[path[-1]] = value
        with self.assertRaises(ValueError):
            r.render(changed)

    def test_printed_claims_and_determinism(self):
        text = r.render(self.data)
        self.assertEqual(r.TEX.read_bytes(), text.encode())
        self.assertEqual(r.render(r.load()), text)
        self.assertEqual(inventory(text), (1, 4))
        for phrase in (
            "-0.000029", "[-0.000610,0.000551]", "0.001-nat margin",
            "8,338", "8,340", "[-0.096,0.120]", "0.01824", "0.09993",
            "0.00545", "0.00202", r"-7.65\times10^{-8}", r"-7.82\times10^{-9}",
            "9,965,666,304", "25,344", "2.64024 nats, 8,252", "+0.000174",
            "Plain & 2.68001 & 8,381", "Confidence & 2.66304 & 8,437",
            "Follow & 2.65747 & 8,442", "Credit & 2.65818 & 8,480",
            "[-0.03644,0.00055]", "[0.845,1.939]",
        ):
            self.assertIn(phrase, text)
        self.assertNotIn("github", text.lower())
        self.assertNotIn(";", text)
        r.verify()
        with patch.object(r, "TEX") as artifact, self.assertRaises(ValueError):
            artifact.read_bytes.return_value = text.replace("8,442", "8,443").encode()
            r.verify()

    def test_all_file_pins(self):
        self.assertEqual(len(r.SOURCES), 6)
        self.assertEqual(len(r.SHARED), 4)
        self.assertTrue(set(r.SOURCES).isdisjoint(r.SHARED))
        for collection in (r.SOURCES, r.SHARED_PINS):
            for key in collection:
                with patch.dict(collection, {key:"0"*64}), self.assertRaises(ValueError):
                    r.load()

    def test_same_targets_and_checkpoint(self):
        for path in ((r.QUERY, "linked_targets"), (r.QUERY, "panel_digest"),
                     (r.PROFILE, "input_receipts", "F2single-16"), (r.CONTEXT, "target_hash"),
                     (r.PAIR, "reference"), (r.SCREEN, "work", "panel"),
                     (r.PAIR, "work", "checkpoint"), (r.HEADS, "heads", "plain"),
                     (r.QUERY, "bindings", "reported")):
            self.reject(path, "f"*64)
        self.reject((r.CONTEXT, "step"), 8834)
        self.reject((r.CONTEXT, "split"), "test")
        self.reject((r.PAIR, "pairs", "step"), 4096)
        self.reject((r.SCREEN, "screen", "step"), 2048)
        self.reject((r.QUERY, "guards", "witness", 0, "equal"), False)
        changed = deepcopy(self.data)
        for source in (r.SCREEN, r.PAIR):
            changed[source]["work"]["positions_per_reader"] += 1
        with self.assertRaises(ValueError):
            r.validate(changed)

    def test_separate_query_families_and_decisions(self):
        key = (r.QUERY, "comparison")
        self.reject((*key, "checks", "single_within_001"), False)
        self.reject((*key, "checks", "useful_external_second_read"), True)
        self.reject((*key, "checks", "meaningful_blend"), False)
        self.reject((*key, "loss", "effects", 1, "simultaneous", 1), .00051)
        self.reject((*key, "hit", "effects", 1, "broken"), 0)
        self.reject((*key, "loss", "effects", 5, "mean"), 0.)
        self.reject((*key, "loss", "effects", 9, "contrast"), "D(contextual)")
        self.reject((*key, "hit", "effects", 10, "domains", "QA"), float("nan"))
        self.reject((*key, "levels", 6, "correct"), 8340)
        self.reject((r.QUERY, "independent", "hit", "critical"),
                    self.data[r.QUERY]["independent"]["loss"]["critical"])

    def test_auxiliary_initial_scores_only(self):
        p = (r.QUERY, "precision")
        self.reject((*p, "audit", "negative_count"), 1)
        self.reject((*p, "audit", "min_raw_loss"), -.00001)
        self.reject((*p, "audit", "views", 1, "mean_lift"), 0.)
        self.reject((*p, "audit", "views", 6, "negative_count"), 1)
        self.reject((*p, "audit", "max_abs_point_change"), 1e-12)
        self.reject((*p, "audit", "replicate_bound"), 1e-15)
        self.reject((*p, "clipped_loss", "effects", 0, "sd"), 0.)
        self.reject((*p, "clipped_checks", "credit_specific"), True)
        self.reject((r.QUERY, "guards", "mass"), .00001)

    def test_joint_endpoint_levels_and_orientation(self):
        key = (r.PAIR, "pairs")
        self.reject((*key, "readers", "contextual", "hits"), 8340)
        self.reject((*key, "readers", "credit", "domains", "English", "nll"), 2.6)
        self.reject((*key, "families", "loss", "size"), 4)
        self.reject((*key, "families", "accuracy_pp", "critical"), 2.408815018795611)
        self.reject((*key, "pairs", 0, "loss", "mean"), .039773640715499145)
        self.reject((*key, "pairs", 6, "loss", "simultaneous", 1), -.001)
        self.reject((*key, "pairs", 9, "accuracy_pp", "mean"), -1.3916015625)
        self.reject((*key, "pairs", 10, "accuracy_pp", "domain_signs", "math", "positive"), 17)
        self.reject((*key, "pairs", 11, "loss", "signs", "zero"), 65)
        self.reject((r.SCREEN, "screen", "arms", "plain", "final"), 2.64024)
        self.reject((r.SCREEN, "screen", "domains", "Chinese", "plain", "final_top"), .5)
        self.reject((r.PAIR, "gpu_minus_cpu_parent", "follow", "loss", "mean"), 0.)
        self.reject((r.SCREEN, "screen", "corrections", 2, "loss", "mean"), 0.)
