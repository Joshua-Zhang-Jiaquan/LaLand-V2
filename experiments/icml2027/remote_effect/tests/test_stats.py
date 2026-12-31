"""One-thread tests with fabricated scores only."""

import json
import unittest
import numpy as np

from remote_effect import summarize
from remote_effect.check import verify


def fixture():
    data = np.array([6, 8, 7, 9, 5, 7, 7, 8, 5, 7, 4, 8, 9, 9, 12, 8, 9, 4], dtype=np.float32)
    loss = np.broadcast_to(data[None, :, None], (40, 18, 256)).copy()
    return loss, np.zeros((40, 7, 8), dtype=bool)


class Matched(unittest.TestCase):
    def test_contrasts_and_pairs(self):
        x, m = fixture()
        x[::2, 0] += 3
        x[1::2, 0] -= 3
        result = summarize(x, m)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["native_both_positive"] and result["linear_positive"])
        self.assertEqual(result["cluster_counts"], dict(en=10, zh=10))
        self.assertEqual(result["targets"], 10240)
        checks = dict(
            live_length=1,
            live_identity=3,
            live_feedback_full=2,
            live_feedback_short=1,
            live_feedback_donated=1,
            live_feedback_length=1,
            live_feedback_identity=1,
            off_feedback_identity=-2,
            off_forced_identity=2,
            zero=0,
            pointer_identity=1,
            pointer_length=0,
            linear=2,
        )
        for stage in ("first", "later", "all"):
            scores = result["effects"][stage]
            self.assertEqual(len(scores), 30)
            for name, value in checks.items():
                self.assertEqual(scores[name]["ci95"], [value, value])
        self.assertIsNone(result["routes"]["donated"]["exchanged"]["means"])

    def test_shared_strata_and_slot_weights(self):
        x, m = fixture()
        x[:, 0] = 5
        x[:20, 0, ::32] += 3
        x[20:, 0, ::32] += 1
        x[:, 11] = x[:, 15] = 5
        variation = np.arange(20).repeat(2)
        x[:, 11, 1::32] += variation[:, None]
        x[:, 15] = x[:, 11]
        result = summarize(x, m)
        stages = result["effects"]
        self.assertEqual(stages["first"]["live_length"]["by_domain"], dict(en=3.0, zh=1.0))
        self.assertEqual(stages["later"]["live_length"]["mean"], 0.0)
        self.assertEqual(stages["all"]["live_length"]["ci95"], [2 / 32] * 2)
        rng = np.random.default_rng(42)
        means = (
            rng.integers(10, size=(10000, 10)).sum(1)
            + rng.integers(10, 20, size=(10000, 10)).sum(1)
        ) / 20
        np.testing.assert_allclose(
            stages["later"]["live_identity"]["ci95"], np.percentile(means / 31, [2.5, 97.5])
        )
        self.assertEqual(stages["first"]["live_identity"]["mean"], 0.0)
        self.assertEqual(stages["all"]["live_identity"]["mean"], 9.5 / 32)

    def test_strict_limits_and_separate_controls(self):
        for failed in ("length", "identity", "linear"):
            x, m = fixture()
            if failed == "length":
                x[:, 0] = x[:, 4]
            elif failed == "identity":
                x[:, 11] = x[:, 15] = x[:, 4]
            else:
                x[:, 12] = x[:, 16] = x[:, 9]
            out = summarize(x, m)
            self.assertEqual(out["native_both_positive"], failed == "linear")
            self.assertTrue(out["linear_interpretable"])
            self.assertEqual(out["linear_positive"], failed != "linear")
        for changed_input in (True, False):
            x, m = fixture()
            if changed_input:
                m[0, 6, 0] = True
            else:
                x[-1, 17, -1] += 1
            out = summarize(x, m)
            self.assertTrue(out["native_both_positive"])
            self.assertGreater(out["effects"]["all"]["linear"]["ci95"][0], 0)
            self.assertFalse(out["linear_interpretable"] or out["linear_positive"])
            self.assertEqual(out["zero_control"]["targets_different"], int(not changed_input))
            self.assertEqual(out["zero_control"]["blocks_with_changed_input"], int(changed_input))

    def test_routes_and_tampering(self):
        x, m = fixture()
        m[0, :3, 0] = True
        x[0, 8, :32] += 1
        result = summarize(x, m)
        for k in ("exchanged", "buffer", "different"):
            v = result["routes"]["original"][k]
            self.assertEqual(v["blocks"], 1)
            self.assertEqual(v["means"]["live_address_original"], 1.0)
        result["effects"]["first"]["linear"]["ci95"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "interval"):
            verify(x, m, result)

    def test_invalid_inputs(self):
        x, m = fixture()
        for a, b in ((x.astype(np.float64), m), (x, m.astype(int)), (x[:-1], m), (x, m[:, :, :7])):
            with self.assertRaises(ValueError):
                summarize(a, b)
        for j in (0, 1, 3, 4):
            x, m = fixture()
            m[0, j, 0] = True
            with self.assertRaises(ValueError):
                summarize(x, m)
        x, m = fixture()
        for val in (np.nan, np.inf, -1.0):
            x[39, 17, 255] = val
            with self.assertRaises(ValueError):
                summarize(x, m)
