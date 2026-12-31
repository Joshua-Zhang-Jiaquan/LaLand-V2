"""Generated token arrays only. Draw whole pair indices as an independent check."""

import unittest
import numpy as np

from suffix_trajectory import change, EFFECTS, READERS


def blank():
    zero = np.zeros((110, 256))
    return {name: dict.fromkeys(EFFECTS, zero) for name in READERS}


class PairedChanges(unittest.TestCase):
    def test_directions_slots_and_reciprocal_cancellation(self):
        early, late = blank(), blank()
        x = np.full((110, 256), 0.5)
        x[:, ::32] = 2
        x[::2] += 8
        x[1::2] -= 8
        late["F2_native16"]["posterior_length"] = x
        early["F1_native16"]["posterior_length"] = np.full_like(x, 0.5)
        late["F2_native16"]["posterior_swap"] = np.full_like(x, -0.25)
        early["F2_native16"]["over_fixed"] = np.ones_like(x)
        late["F1_native16"]["posterior_gain"] = np.full_like(x, 2)
        early["F1_native16"]["extra"] = np.full_like(x, 3)
        out = change(early, late)
        self.assertEqual(sum(len(x) for r in out.values() for x in r.values()), 78)
        for slot, expected in (("first", 2), ("later", 0.5), ("all", 17.5 / 32)):
            interaction = out["paired_native16"][slot]
            self.assertEqual(interaction["length_F2_minus_F1"]["mean"], expected + 0.5)
            np.testing.assert_allclose(
                interaction["length_F2_minus_F1"]["ci95"], expected + 0.5, atol=1e-12
            )
            self.assertEqual(interaction["gain_F2_minus_F1"]["mean"], -2)
            self.assertEqual(interaction["extra_F2_minus_F1"]["mean"], 3)
            self.assertEqual(out["F2_native16"][slot]["posterior_swap"]["mean"], -0.25)
            self.assertEqual(out["F2_native16"][slot]["over_fixed"]["mean"], -1)
            self.assertEqual(out["F2_cued65"][slot]["posterior_length"]["mean"], 0)

    def test_same_draws_across_checkpoints_and_models(self):
        early, late = blank(), blank()
        x = np.arange(55, dtype=np.float64)
        token = np.repeat(x, 2)[:, None] + np.zeros((110, 256))
        early["F2_cued65"]["posterior_length"] = token * 3
        late["F2_cued65"]["posterior_length"] = token * 5
        late["F1_cued65"]["posterior_length"] = token
        got = change(early, late)["paired_cued65"]["all"]["length_F2_minus_F1"]
        rng = np.random.default_rng(42)
        idx = []
        for k, i, n in (("en", 0, 16), ("zh", 16, 7), ("math", 23, 16), ("qa", 39, 16)):
            self.assertEqual(got["by_domain"][k], x[i : i + n].mean())
            idx.append(i + rng.integers(n, size=(10000, n)))
        direct = x[np.hstack(idx)].mean(axis=1)
        self.assertEqual(got["mean"], x.mean())
        np.testing.assert_allclose(got["ci95"], np.percentile(direct, [2.5, 97.5]), atol=1e-12)

    def test_bad_shapes_or_values(self):
        for bad in (
            np.zeros((109, 256)),
            np.zeros((110, 256), dtype=np.float32),
            np.full((110, 256), np.nan),
        ):
            d = blank()
            d["F1_native16"]["extra"] = bad
            with self.assertRaises(ValueError):
                change(blank(), d)
        d = blank()
        del d["F1_native16"]
        with self.assertRaises(ValueError):
            change(blank(), d)
