"""Synthetic paired losses and independent cumulative mixture calculations."""

import json
import math
import unittest

import numpy as np

from remote_length_stats import summarize


def inputs():
    base = np.full((40, 2, 256), 8.0)
    buffered = np.full_like(base, 5.0)
    full = np.full((40, 2, 2, 256), 5.0)
    full[::2, 0, 0] = 3
    full[1::2, 0, 0] = 7
    full[:, 0, 1] = 8
    return base, buffered, full


def mix(base, buffered, full):
    # Difference of cumulative sequence losses, independent of posterior weights.
    b = buffered[:, :, None, :]
    sequence = math.log(2) - np.logaddexp(-b.cumsum(-1), -full.cumsum(-1))
    live = np.diff(sequence, axis=-1, prepend=0.0)
    static = -np.log((np.exp(-b) + np.exp(-full)) / 2)
    return base, buffered, full, live, static


def direct(delta):
    pair = delta.reshape(20, 2, -1).mean((1, 2))
    rng = np.random.Generator(np.random.PCG64(42))
    en, zh = rng.integers(10, size=(2, 10000, 10))
    scores = pair[np.concatenate((en, zh + 10), axis=1)].mean(1)
    return np.quantile(scores, (0.025, 0.975))


class History(unittest.TestCase):
    def test_intact_and_exchanged_prior_and_risk(self):
        arrays = mix(*inputs())
        for x in arrays:
            x.flags.writeable = False
        out = summarize(*arrays)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["criteria"], dict(useful=True, adaptive=True))
        self.assertEqual(out["cluster_counts"], dict(en=10, zh=10))
        self.assertEqual(out["scope_targets"], dict(all=10240, first=320, later=9920))
        self.assertLess(out["audit"]["max_prefix_error"], 1e-10)
        self.assertLessEqual(out["audit"]["max_prefix_regret"], math.log(2) + 1e-10)
        bit = math.log(2) / 256
        gains = dict(
            over_buffer=1 - bit,
            over_full=1 - bit,
            over_static=arrays[4][:, 0, 0].mean() - 4 - bit,
            over_base=4 - bit,
            swap=1,
            full_length=0,
            full_swap=3,
        )
        block = out["scores"]["neural262"]
        self.assertEqual(set(block), {"all", "first", "later"})
        self.assertEqual(block["all"].keys(), gains.keys())
        for key, value in gains.items():
            self.assertAlmostEqual(block["all"][key]["mean"], value)
            np.testing.assert_allclose(block["all"][key]["ci95"], [value] * 2, atol=1e-12, rtol=0)
        # Only the first target starts with blind odds. Later blocks keep evidence.
        self.assertGreater(block["first"]["over_static"]["mean"], 0.4)
        dynamic = out["recipient_risk"]["neural262"]["all"]
        full = out["full_recipient_risk"]["neural262"]["all"]
        self.assertEqual(dynamic["recipients"], 40)
        self.assertEqual(dynamic["regressions"], 20)
        self.assertAlmostEqual(dynamic["max_positive_increase"], bit)
        self.assertAlmostEqual(dynamic["mean_positive_increase"], bit / 2)
        self.assertEqual(full["regressions"], 20)
        self.assertEqual(full["max_increase"], 2)
        self.assertEqual(full["mean_positive_increase"], 1)
        self.assertEqual(out["recipient_risk"]["neural524"]["all"]["regressions"], 0)

    def test_shared_pair_draws_slot_denominators_and_domains(self):
        base, b, f = inputs()
        indices = np.arange(40)
        shift = (indices // 2) / 32 + np.where(indices % 2, 1.0, -1.0)
        f[:, 1, 0, ::32] = 5 - shift[:, None]
        f[:, 1, 0, 1::32] = 5 + shift[:, None] / 2
        out = summarize(*mix(base, b, f))
        table = out["scores"]["neural524"]
        delta = (b[:, 1] - f[:, 1, 0]).reshape(40, 8, 32)
        for scope, ix in (("all", slice(None)), ("first", slice(1)), ("later", slice(1, None))):
            x = delta[:, :, ix]
            cell = table[scope]["full_length"]
            self.assertAlmostEqual(cell["mean"], x.mean())
            self.assertAlmostEqual(cell["by_domain"]["en"], x[:20].mean())
            self.assertAlmostEqual(cell["by_domain"]["zh"], x[20:].mean())
            np.testing.assert_allclose(cell["ci95"], direct(x), atol=1e-14, rtol=0)
            positive = np.maximum(-x.mean((1, 2)), 0)
            risk = out["full_recipient_risk"]["neural524"][scope]
            self.assertAlmostEqual(risk["mean_positive_increase"], positive.mean())
            self.assertAlmostEqual(risk["max_positive_increase"], positive.max())
        for key in table["all"]:
            weighted = (table["first"][key]["mean"] + 31 * table["later"][key]["mean"]) / 32
            self.assertAlmostEqual(table["all"][key]["mean"], weighted)

    def test_primary_neural_width_only_and_strict_bounds(self):
        base, b, f = inputs()
        f[:, 1] = f[:, 0]
        f[:, 0, 1] = f[:, 0, 0]
        denied = summarize(*mix(base, b, f))
        self.assertEqual(denied["scores"]["neural262"]["all"]["swap"]["ci95"], [0.0, 0.0])
        self.assertGreater(denied["scores"]["neural524"]["all"]["swap"]["ci95"][0], 0)
        self.assertEqual(denied["criteria"], dict(useful=False, adaptive=False))
        # Even when all recipients prefer full history, adaptation must beat F.
        f[:, 0, 0] = 3
        f[:, 0, 1] = 8
        out = summarize(*mix(base, b, f))
        self.assertLess(out["scores"]["neural262"]["all"]["over_full"]["mean"], 0)
        self.assertEqual(out["criteria"], dict(useful=True, adaptive=False))

    def test_first_slots_cannot_rescue_a_full_suffix_regression(self):
        base, b, f = inputs()
        f[:, 0, 0] = 6.0
        f[:, 0, 0, ::32] = 3.0
        out = summarize(*mix(base, b, f))
        primary = out["scores"]["neural262"]
        self.assertGreater(primary["first"]["over_buffer"]["ci95"][0], 0)
        self.assertLess(primary["all"]["over_buffer"]["ci95"][0], 0)
        self.assertEqual(out["criteria"], dict(useful=False, adaptive=False))

    def test_adaptation_must_beat_equal_blend(self):
        base, b, f = inputs()
        f[::2, 0, 0, ::2] = 1
        f[::2, 0, 0, 1::2] = 7
        f[1::2, 0, 0, ::2] = 3
        f[1::2, 0, 0, 1::2] = 9
        out = summarize(*mix(base, b, f))
        primary = out["scores"]["neural262"]["all"]
        self.assertGreater(primary["over_full"]["ci95"][0], 0)
        self.assertLess(primary["over_static"]["ci95"][0], 0)
        self.assertEqual(out["criteria"], dict(useful=True, adaptive=False))

    def test_token_reset_blind_prior_and_prefix_drift(self):
        base, b, f, d, s = mix(*inputs())
        for k in (0, 32, -1):
            bad = d.copy()
            bad[0, 0, 1, k] += 0.01
            with self.assertRaisesRegex(ValueError, "history weights"):
                summarize(base, b, f, bad, s)
        bad = s.copy()
        bad[1, 1, 0, 65] += 0.01
        with self.assertRaisesRegex(ValueError, "history weights"):
            summarize(base, b, f, d, bad)
        bad = d.copy()
        bad[0, 1, 1, 1:101] += 2e-11
        bad[0, 1, 1, 101:201] -= 2e-11
        with self.assertRaisesRegex(ValueError, "prefix"):
            summarize(base, b, f, bad, s)
        with self.assertRaises(ValueError):
            summarize(base, b, f, d[:, :, ::-1], s)

    def test_invalid_arrays(self):
        arrays = mix(*inputs())
        for i, x in enumerate(arrays):
            changed = list(arrays)
            for item in (x[:-1], x.astype("f4"), np.ma.masked_array(x, mask=True)):
                changed[i] = item
                with self.assertRaises(ValueError):
                    summarize(*changed)
            for invalid in (-1, np.inf, np.nan):
                changed[i] = x.copy()
                changed[i].flat[-1] = invalid
                with self.assertRaises(ValueError):
                    summarize(*changed)
