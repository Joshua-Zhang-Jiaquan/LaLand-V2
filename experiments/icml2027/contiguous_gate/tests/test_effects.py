from copy import deepcopy
import unittest
import numpy as np

from contiguous_gate import effects


def fixture():
    assignment = [0] * 3 + [1] * 2 + [2] * 3
    x = np.ones((8, 3, 2))
    x[:, 0] = 1.13
    x[3:5, 2, 0] = 2.75
    x[5:, 2, 0] = 0.84
    x[5:, 2, 1] = 0.92
    return dict(
        group=assignment,
        changed=[v != 0 for v in assignment],
        mean=x.tolist(),
        first=(2 * x).tolist(),
    )


class Check(unittest.TestCase):
    def test_splice_and_denominators(self):
        raw = fixture()
        candidate = effects.from_counterfactual(raw)
        self.assertEqual(raw, fixture())
        self.assertTrue(np.equal(np.asarray(candidate["mean"])[:5, 2], 1.0).all())
        out = effects.summarize([candidate] * 236)
        self.assertEqual(
            (out["local"], out["kept_remote"], out["redirected"]), (708, 472, 708)
        )
        self.assertEqual(out["targets"], 60416)
        for metric, expected in dict(
            gain_over_native=0.06, gain_over_short=0.19, copy_interaction=0.03
        ).items():
            result = out["effects"]["all"][metric]
            self.assertAlmostEqual(result["mean"], expected)
            np.testing.assert_allclose(result["interval"], expected)
            self.assertAlmostEqual(
                out["effects"]["first"][metric]["mean"], 2 * expected
            )

    def test_malformed(self):
        base = effects.from_counterfactual(fixture())
        for key, value in [("group", 0), ("redirected", False)]:
            changed = deepcopy(base)
            changed[key][-1] = value
            with self.assertRaises(ValueError):
                effects.validate(changed)
        for x in (3.0, float("nan"), -1.0):
            changed = deepcopy(base)
            changed["mean"][0][2][1] = x
            with self.assertRaises(ValueError):
                effects.validate(changed)
        with self.assertRaises(ValueError):
            effects.summarize([base] * 235)
