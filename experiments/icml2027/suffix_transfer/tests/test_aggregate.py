import numpy as np
import unittest
from suffix_transfer import run as m


class Transfer(unittest.TestCase):
    def test_equal_domains(self):
        v = np.repeat(np.arange(4.0), 59)
        data = m.summarize(dict(x=v, neg=-v))
        self.assertEqual(data["x"]["mean"], 1.5)
        self.assertTrue(np.allclose(data["x"]["ci95"], [1.5, 1.5]))
        self.assertEqual(data["x"]["omit_one_document"], [1.5, 1.5])
        self.assertEqual(data["x"]["ties"], 59)
        self.assertEqual(
            list(data["x"]["omit_one_domain"].values()), [2.0, 5 / 3, 4 / 3, 1.0]
        )

    def test_ratios(self):
        rng = np.random.default_rng(9)
        x = rng.random(236)
        y = m.summarize(dict(x=x, negative=-x))
        np.testing.assert_allclose(
            y["negative"]["ci95"], -np.array(y["x"]["ci95"])[::-1]
        )
        drawn = []
        for i in range(236):
            drawn.append(
                np.mean(
                    [
                        np.mean([v for j, v in enumerate(x) if i != j and j // 59 == d])
                        for d in range(4)
                    ]
                )
            )
        np.testing.assert_allclose(
            y["x"]["omit_one_document"], [min(drawn), max(drawn)]
        )

    def test_aggregation(self):
        b = np.full((236, 256), 4.0)
        v = np.full((236, 2, 3, 256), 4.0)
        v[:, 1, 2] = 3.0
        h = np.zeros_like(b, dtype=bool)
        h[:, ::32] = True
        x = m.contrasts(b, 0.95 * b, dict(short=b.mean(1), native=b.mean(1)), v, h)
        for tag in ("gain", "iteration", "extra", "last_vs_fixed"):
            self.assertTrue(np.array_equal(x[tag], np.ones(236)))
        np.testing.assert_allclose(x["gain_equal"], 0.8)
        np.testing.assert_allclose(x["gain_correct"], 1 / 32)
        np.testing.assert_allclose(x["gain_elsewhere"], 31 / 32)

    def test_incomplete(self):
        for x in [np.ones(235), np.full(236, np.nan)]:
            with self.assertRaises(ValueError):
                m.summarize(dict(sample=x))
