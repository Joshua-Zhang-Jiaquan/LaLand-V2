import unittest

import numpy as np
from wide_language.margin import STEPS, summary, series


class MarginTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(314)
        self.loss = rng.uniform(2, 6, (6, 2, 2, 256))

    def test_ratio_is_not_mean_row_ratio(self):
        x = self.loss[:1]
        x[0, 1, :, 0] = 0.6
        r = summary([11002], x)
        relative = r["relative"]["observations"][0]
        self.assertAlmostEqual(
            relative["estimate"], 1 - x[0, 1, 1].mean() / x[0, 0, 1].mean()
        )
        self.assertGreater(
            abs(relative["estimate"] - (1 - (x[0, 1, 1] / x[0, 0, 1]).mean())), 1e-3
        )
        self.assertIsNone(relative["band95"])

    def test_one_shared_draw(self):
        # Six perfectly correlated checkpoints must give exactly the same deviations.
        x = np.repeat(self.loss[:1], 6, axis=0)
        result = summary(STEPS, x)
        point = summary(STEPS[:1], self.loss[:1])
        for k, v in result.items():
            cells = v["observations"]
            self.assertGreater(v["critical"], 0)
            for cell in cells:
                self.assertAlmostEqual(cell["estimate"], cells[0]["estimate"], 13)
                np.testing.assert_allclose(
                    cell["ci95"], point[k]["observations"][0]["ci95"], atol=1e-12
                )
                np.testing.assert_allclose(
                    cell["band95"], cells[0]["band95"], atol=1e-12
                )

    def test_full_band_reproduced(self):
        rng = np.random.default_rng(30)
        values = rng.normal(size=(10001, 6)) * np.arange(1, 7)[None, :]
        v = series(values, complete=True)
        sd = values[1:].std(axis=0, ddof=1)
        q = np.percentile(np.max(abs(values[1:] - values[0]) / sd, axis=1), 95)
        for i, cell in enumerate(v["observations"]):
            np.testing.assert_allclose(
                cell["band95"], values[0, i] + sd[i] * q * np.array([-1, 1])
            )

    def test_reject_bad_grid(self):
        with self.assertRaises(ValueError):
            summary(STEPS[1:], self.loss[1:])
        with self.assertRaises(ValueError):
            summary(STEPS, np.ones_like(self.loss))
        x = self.loss.copy()
        x[0, 1, 0, 9] = np.nan
        with self.assertRaises(ValueError):
            summary(STEPS, x)
