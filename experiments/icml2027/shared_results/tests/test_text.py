"""Only published paired aggregates are required for these checks."""

from copy import deepcopy
import unittest
from shared_results import text_release as r


class PairedTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.versions = r.load()

    def test_inventory(self):
        result = r.check_gate(*self.versions)
        self.assertEqual(set(result), {"4096", "16384"})
        for n in result:
            self.assertEqual(
                set(result[n]), {"minus_protected", "minus_always", "minus_lexical", "full_nll"}
            )

    def altered(self, fn):
        v = deepcopy(self.versions)
        fn(*v)
        with self.assertRaises(ValueError):
            r.check_gate(*v)

    def test_historical(self):
        self.altered(lambda p, c, t: p["historical"]["lengths"]["4096"]["delta"].update(mean=0.9))

    def test_inactive(self):
        self.altered(
            lambda p, c, t: p["results"]["16384"]["inactive"]["cells"]["protected_copy"].update(
                estimate=0
            )
        )

    def test_work(self):
        self.altered(lambda p, c, t: p["work"]["protected"]["4096"].update(prepared_blocks=4096))

    def test_training_pin(self):
        self.altered(lambda p, c, t: c.update(training_sha256="0" * 64))

    def test_difference_sign(self):
        self.altered(lambda p, c, t: p["historical"].update(sign="lexical minus protected"))

    def test_domain(self):
        self.altered(lambda p, c, t: p["results"]["4096"]["domains"].pop("math"))

    def test_denominator(self):
        self.altered(lambda p, c, t: p["results"]["4096"].update(documents=128))

    def test_independent_replay(self):
        self.altered(
            lambda p, c, t: p["work"]["native"]["16384"].update(independent_inactive_tokens=256)
        )

    def test_identification(self):
        self.altered(
            lambda p, c, t: c["results"]["lengths"]["4096"]["effects"]["full_nll"]["overall"][
                "lower"
            ].update(mean=0.0)
        )

    def test_activation(self):
        self.altered(lambda p, c, t: c["results"]["lengths"]["4096"].update(active_blocks=3000))

    def test_uncertainty(self):
        self.altered(
            lambda p, c, t: c["results"]["short_minus_full"]["full_nll"]["lower"].update(
                interval95=[1, 0]
            )
        )
