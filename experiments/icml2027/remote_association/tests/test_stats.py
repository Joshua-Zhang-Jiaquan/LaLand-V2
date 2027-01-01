"""Generated panels only. Cross-check the joint radius with direct pair indexing."""

from hashlib import sha256
import json
import unittest

import numpy as np

from remote_association.stats import PRIMARY, slot_report, summarize


def panel():
    values = np.array([5, 6, 4, 7, 8], dtype=np.float64)
    return np.broadcast_to(values, (20, 2, 5)).copy()


def rank(x, numerator):
    ordered = sorted(x.tolist())
    # Linear interpolation on 9,999 gaps, independently of np.quantile.
    i, remainder = divmod(9999 * numerator, 1000)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * remainder / 1000


class AssociationStats(unittest.TestCase):
    def test_reciprocal_effects_and_aggregate_only(self):
        levels = panel()
        # Opposite directional and language effects cancel only with fixed strata.
        levels[:, 0, 0] += 2
        levels[:, 1, 0] -= 2
        levels[:10, :, 0] += 1
        levels[10:, :, 0] -= 1
        result = summarize(levels)
        json.dumps(result, allow_nan=False)
        expected = sha256(levels.astype("<f8").tobytes()).hexdigest()
        self.assertEqual(result["levels_sha256"], expected)
        self.assertEqual(result["levels"]["short"]["mean"], 8)
        self.assertEqual(result["targets"], 10240)
        self.assertEqual(result["cluster_counts"], dict(en=10, zh=10))
        self.assertTrue(result["both_positive"])
        self.assertEqual(result["radius95"], 0)
        effects = result["effects"]
        self.assertEqual(effects["intact_gain"]["by_domain"], dict(en=2.0, zh=0.0))
        for key, value in dict(
            intact_gain=1,
            interaction=2,
            short_minus_factorized=4,
            factorized_exchange=3,
            native_exchange=1,
        ).items():
            self.assertEqual(effects[key]["ci95"], [value, value])
            self.assertEqual(effects[key]["mean"], value)
            self.assertEqual("simultaneous95" in effects[key], key in PRIMARY)
        self.assertEqual(result, summarize(np.asfortranarray(levels)))

    def test_direct_draws_and_common_centered_radius(self):
        levels = panel()
        i = np.arange(20)
        levels[:, 0, 1] += i % 7
        levels[:, 1, 0] += i
        levels[:, :, 2] += (i % 3)[:, None]
        levels[:, 0, 3] += (i * 5) % 11
        result = summarize(levels)
        # Sum over directions before computing contrasts. No multiplicity matrix.
        ni, nd, pi, pd, _ = (levels.sum(axis=1) / 2).T
        gain = ni - pi
        interaction = gain - (nd - pd)
        rng = np.random.default_rng(42)
        en, zh = rng.integers(0, 10, (2, 10000, 10))
        index = np.concatenate((en, zh + 10), axis=1)
        errors = []
        for name, raw in zip(PRIMARY, (gain, interaction), strict=True):
            draws = raw[index].mean(axis=1)
            errors.append(np.abs(draws - raw.mean()))
            cell = result["effects"][name]
            self.assertEqual(cell["mean"], raw.mean())
            self.assertEqual(
                cell["by_domain"], dict(en=raw[:10].mean(), zh=raw[10:].mean())
            )
            np.testing.assert_allclose(
                cell["ci95"], [rank(draws, 25), rank(draws, 975)]
            )
        radius = rank(np.maximum(*errors), 950)
        self.assertAlmostEqual(result["radius95"], radius, places=13)
        for name in PRIMARY:
            cell = result["effects"][name]
            np.testing.assert_allclose(
                cell["simultaneous95"], [cell["mean"] - radius, cell["mean"] + radius]
            )
        levels[:, :, 4] += i[:, None] * 1000
        self.assertEqual(summarize(levels)["radius95"], result["radius95"])

    def test_joint_rule_and_ties(self):
        for column, value in ((0, 4), (3, 5)):
            levels = panel()
            levels[..., column] = value
            self.assertFalse(summarize(levels)["both_positive"])
        levels = panel()
        levels[::2, :, 3] += 50
        result = summarize(levels)
        self.assertTrue(all(result["effects"][k]["ci95"][0] > 0 for k in PRIMARY))
        self.assertLess(result["effects"]["intact_gain"]["simultaneous95"][0], 0)
        self.assertFalse(result["both_positive"])

    def test_block_slots_and_private_fingerprint(self):
        scores = np.broadcast_to(panel()[..., None], (20, 2, 5, 256)).astype(np.float32)
        scores[..., 0, ::32] += 4
        report = slot_report(scores)
        json.dumps(report, allow_nan=False)
        expected = sha256(scores.astype("<f4").tobytes()).hexdigest()
        self.assertEqual(report.pop("scores_sha256"), expected)
        slots = report.pop("slots")
        self.assertEqual(report, summarize(scores.mean(axis=-1, dtype=np.float64)))
        self.assertEqual(report["effects"]["intact_gain"]["mean"], 1 + 4 / 32)
        for key, count, value in (("first", 320, 5), ("later", 9920, 1)):
            self.assertEqual(slots[key]["targets"], count)
            self.assertEqual(slots[key]["effects"]["intact_gain"]["mean"], value)
            self.assertNotIn("both_positive", slots[key])
            self.assertNotIn("simultaneous95", slots[key]["effects"]["interaction"])

    def test_invalid_inputs(self):
        x = panel()
        for bad in (
            x.tolist(),
            x.astype(np.float32),
            x[1:],
            x.transpose(1, 0, 2),
            x[:, :, :4],
            np.ma.array(x),
            np.full_like(x, np.finfo(np.float64).max),
        ):
            with self.assertRaises(ValueError):
                summarize(bad)
        scores = np.zeros((20, 2, 5, 256), dtype=np.float32)
        for bad in (
            scores[..., :-1],
            scores.astype(np.float64),
            x,
            np.ma.array(scores),
        ):
            with self.assertRaises(ValueError):
                slot_report(bad)
        for value in (np.nan, np.inf, -0.1):
            x[-1, -1, -1] = value
            scores[-1, -1, -1, -1] = value
            with self.assertRaises(ValueError):
                summarize(x)
            with self.assertRaises(ValueError):
                slot_report(scores)


if __name__ == "__main__":
    unittest.main()
