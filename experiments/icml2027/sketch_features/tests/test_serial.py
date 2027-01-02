"""Independent generated request through each policy and both comparison paths."""

from unittest import TestCase

import sketch_clock as clock
from sketch_clock import rows
from sketch_clock.tests.generated import fixture
from sketch_features.bench import bound, check


class Serial(TestCase):
    def test_full_16k_reader(self):
        original = rows._propose
        packed = bound()
        self.assertIs(rows._propose, original)
        args = fixture()[:-1]
        for policy in "LSFR":
            with self.subTest(policy=policy):
                actual = packed(*args, policy)
                check(clock.measure(*args, policy), actual)
                audit = clock.verify(actual, *args)
                self.assertEqual(audit["targets"], 256)
                self.assertEqual(audit["passes"], 1 + (policy in "FR"))
                self.assertLessEqual(audit["max_abs_nll"], 1.e-12)
                self.assertLessEqual(audit["max_abs_law"], 1.e-12)
                del actual
        self.assertIs(rows._propose, original)
