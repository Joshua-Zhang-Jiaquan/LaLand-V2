"""Tamper with a fresh decoded report in each test. No private input is read."""

from copy import deepcopy
import unittest
from signature_review import review


class PublicChecks(unittest.TestCase):
    def setUp(self):
        self.data = review.read_report()
        self.linked = self.data["linked"]
        self.plain = self.data["ordinary"]

    def reject(self, fragment):
        with self.assertRaisesRegex(ValueError, fragment):
            review.verify(self.data)

    def test_report(self):
        review.verify(self.data)

    def test_source(self):
        self.data["source"]["protocol"] = "other"
        self.reject("changed study")

    def test_role(self):
        self.data["eligible_for_nomination"] = True
        self.reject("changed study")

    def test_inventory(self):
        self.data["inventory"]["shared"]["fit_vs_out"]["prefix"] += 1
        self.reject("shared inventory")

    def test_labels(self):
        self.data["labels"] -= 1
        self.reject("labels")

    def test_payload(self):
        self.data["table"]["packed_lookup_bytes"] += 1
        self.reject("payload")

    def test_rank(self):
        self.data["calibration"]["affine"]["above"] = 3
        self.reject("calibration rank")

    def test_boolean(self):
        self.linked["all"]["accepted_correct"]["both"] = False
        self.reject("integer")

    def test_strata(self):
        tasks = self.linked["by_task"]
        tasks["update"] = deepcopy(tasks["math"])
        self.reject("task or key sizes")

    def test_paired_lookup(self):
        self.linked["eligible_by_key"]["seen"]["accepted_correct"]["lookup_only"] += 1
        self.reject("invalid paired")

    def test_support(self):
        self.linked["accepted_by_support"]["lookup"]["at_least_eight"]["correct"] -= 1
        self.reject("support partition")

    def test_wrong_denominator(self):
        self.linked["contrast_per_query"] *= 16384 / self.linked["all"]["eligible"]
        self.reject("primary contrast")

    def test_ordinary_denominator(self):
        self.plain["by_length"]["4096"]["nll_ceiling_per_suffix_token"]["lookup"] *= 8
        self.reject("mixture loss")

    def test_union(self):
        self.plain["meets_two_document_target"]["affine"] = True
        self.reject("document target")

    def test_unknown_ordinary(self):
        group = self.plain["by_length"]["4096"]["eligible_by_key"]
        group["seen"], group["unseen"] = group["unseen"], group["seen"]
        self.reject("unseen ordinary")

    def test_unseen_linked(self):
        group = self.linked["eligible_by_key"]
        group["seen"], group["unseen"] = group["unseen"], group["seen"]
        self.reject("unseen lookup")

    def test_missing_blocks(self):
        self.plain["by_length"]["16384"]["blocks"] = 3072
        self.reject("block strata")
