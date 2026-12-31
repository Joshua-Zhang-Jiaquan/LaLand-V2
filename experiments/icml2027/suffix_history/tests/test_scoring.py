import unittest
import numpy as np
from suffix_history.run import measures, sensitivity, summarize, READS, ARMS


LAYOUT = [("en", 16), ("zh", 7), ("math", 16), ("qa", 16)]


class Shapes(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((110, 256))
        self.terms = np.ones((110, 4, 3, 256))
        self.hits = np.zeros((110, 256), bool)
        self.hits[:, ::2] = True

    def test_sign(self):
        self.terms[:, 2, 2] = 0.75
        m = measures(self.x, self.terms, self.hits)
        self.assertEqual(m["posterior_swap"].mean(), 0.25)
        self.assertEqual(m["extra"].mean(), 0.25)
        self.assertEqual(m["remaining"].mean(), 0.125)
        self.assertEqual(m["older_correct"].mean(), 0.125)
        metrics = summarize({a + "_" + k: m for a in ARMS for k in READS}, LAYOUT)
        self.assertTrue(all(all(v.values()) for v in metrics["gates"].values()))
        self.assertEqual(
            metrics["scores"]["paired_native16"]["all"]["length_F2_minus_F1"]["mean"],
            0.0,
        )

    def test_marginal(self):
        self.terms[:, 2] = 0.8
        self.terms[:, 3] = 0.8
        m = measures(self.x, self.terms, self.hits)
        self.assertAlmostEqual(m["posterior_length"].mean(), 0.2)
        self.assertEqual(m["extra"].mean(), 0.0)
        self.assertEqual(m["posterior_swap"].mean(), 0.0)
        report = summarize({a + "_" + k: m for k in READS for a in ARMS}, LAYOUT)
        a = report["gates"]["F2_native16"]
        self.assertEqual(a, dict(length=True, older=False, iteration=False))

    def test_sensitivity(self):
        self.x[:2] = 10
        q = sensitivity(self.x, LAYOUT)
        self.assertEqual(q["omit_pair"][0], 1.0)
        self.assertAlmostEqual(q["omit_pair"][1], 63 / 54)
        self.assertEqual(q["omit_domain"]["en"], 1.0)

    def test_shapes(self):
        for wrong in (self.x, self.hits[:-1]):
            with self.assertRaises(ValueError):
                measures(self.x, self.terms, wrong)
