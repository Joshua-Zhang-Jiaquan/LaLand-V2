"""Generated losses with an independent sequence probability oracle."""

import json
import math
import unittest

import numpy as np

from dual_history_stats import summarize


def arrays():
    return np.full((36, 2, 2, 256), 8.0), np.full((36, 2, 2, 4, 3, 256), 5.0)


def fixture(base, v):
    """Take differences of cumulative mixture losses, without posterior odds."""
    b, f = v[..., 1, 2, :][..., None, :], v[..., 2:4, 2, :]
    cumulative = math.log(2) - np.logaddexp(-b.cumsum(-1), -f.cumsum(-1))
    dynamic = np.diff(cumulative, axis=-1, prepend=0.0)
    static = -np.log((np.exp(-b) + np.exp(-f)) / 2)
    return base, v, dynamic, static


def independent(delta):
    """Stratified frequency weights applied to pair totals over all 512 targets."""
    rng = np.random.default_rng(42)
    total = np.zeros(10000)
    for part in (delta[:3], delta[3:]):
        n = len(part)
        draws = rng.integers(n, size=(10000, n))
        freq = np.zeros((10000, n))
        np.add.at(freq, (np.arange(10000)[:, None], draws), 1)
        total += freq @ part.sum(axis=(1, 2))
    return np.quantile(total / 18432, [0.025, 0.975])


class Dual(unittest.TestCase):
    def test_fixed_signs_blind_prior_and_recipient_risk(self):
        base, v = arrays()
        base[:, :, 1] = 7.0
        # Half the 65K recipients benefit from full history. All 131K recipients do.
        v[:, 0, 0, 2, 2] = 3.0
        v[:, 1, 0, 2, 2] = 7.0
        v[:, :, 1, 2, 2] = 4.0
        v[..., 3, 2, :] = 6.0
        current = fixture(base, v)
        out = summarize(*current)
        self.assertNotIn("change", out)
        self.assertEqual(out["cluster_counts"], dict(en=3, math=33))
        self.assertEqual(out["targets"], 18432)
        self.assertLessEqual(out["audit"]["max_prefix_regret"], math.log(2) + 1e-10)
        self.assertAlmostEqual(out["audit"]["max_blind_error"], 0.0)
        self.assertAlmostEqual(out["audit"]["max_prefix_error"], 0.0)
        json.dumps(out, allow_nan=False)
        cap = math.log(2) / 256
        for i, name in enumerate(("neural65", "neural131")):
            table = out["scores"][name]
            _, _, dyn, sta = current
            means = dict(
                over_buffer=1 - cap,
                over_full=1 - i - cap,
                over_static=sta[:, :, i, 0].mean() - 4 - cap,
                swap=1.0,
                over_base=4 - i - cap,
                full_length=i,
                full_swap=1 + i,
                full_over_base=3.0,
            )
            self.assertEqual(table.keys(), means.keys())
            for k, want in means.items():
                self.assertAlmostEqual(table[k]["mean"], want)
                np.testing.assert_allclose(table[k]["ci95"], [want, want], atol=1e-12, rtol=0)
            self.assertEqual(table["full_length"]["ties"], 36 if i == 0 else 0)
            self.assertEqual(table["over_buffer"]["positives"], 36)
            risk = out["recipient_risk"][name]
            self.assertEqual(risk["regressions"], 36 if i == 0 else 0)
            self.assertEqual(risk["recipients"], 72)
            self.assertAlmostEqual(risk["mean_increase"], cap - 1)
            self.assertAlmostEqual(risk["max_increase"], cap - i)
            self.assertAlmostEqual(risk["mean_positive_increase"], 0 if i else cap / 2)
            self.assertAlmostEqual(risk["max_positive_increase"], 0 if i else cap)

    def test_stratified_paired_change(self):
        base, v = arrays()
        prev = arrays()
        common = np.arange(36)[:, None] / 32
        delta = np.arange(36)[:, None] / 16 + np.array([1.0, -1.0])
        delta[1:3] *= -1
        v[:, :, 0, 2, 2, 0] += common
        prev[1][:, :, 0, 2, 2, 0] += common + delta
        earlier = fixture(*prev)
        current = fixture(base, v)
        out = summarize(*current, previous=earlier)
        json.dumps(out, allow_nan=False)
        x = np.zeros((36, 2, 256))
        x[:, :, 0] = delta
        cell = out["change"]["neural65"]["full_length"]
        self.assertAlmostEqual(cell["mean"], x.mean())
        self.assertAlmostEqual(cell["by_domain"]["en"], x[:3].mean())
        self.assertAlmostEqual(cell["by_domain"]["math"], x[3:].mean())
        self.assertEqual((cell["positives"], cell["negatives"], cell["ties"]), (33, 2, 1))
        np.testing.assert_allclose(cell["ci95"], independent(x), atol=1e-14, rtol=0)
        y = earlier[2][:, :, 0, 0] - current[2][:, :, 0, 0]
        adaptive = out["change"]["neural65"]["over_buffer"]
        np.testing.assert_allclose(adaptive["ci95"], independent(y), atol=1e-14, rtol=0)
        self.assertNotIn("previous_audit", summarize(*earlier))
        self.assertEqual(out["change"]["neural131"]["swap"]["active_targets"], 0)

    def test_ties_negligible_changes_and_large_log_odds(self):
        base, v = arrays()
        v[:, :, 0, 2, 2] += 5e-13
        v[:, :, 1, 2, 2, :128] = 25.0
        v[:, :, 1, 2, 2, 128:] = 1.0
        v[:, :, 1, 3, 2] = 1.0
        item = fixture(base, v)
        for x in item:
            x.flags.writeable = False
        report = summarize(*item)
        self.assertEqual(report["scores"]["neural65"]["full_length"]["ties"], 36)
        self.assertEqual(report["recipient_risk"]["neural65"]["regressions"], 0)
        self.assertAlmostEqual(report["scores"]["neural131"]["swap"]["mean"], -4.0)
        self.assertEqual(report["scores"]["neural131"]["full_swap"]["mean"], -12.0)

    def test_invalid_current_and_previous(self):
        item = fixture(*arrays())
        for old in (item[:3], list(item)):
            with self.assertRaises(ValueError):
                summarize(*item, previous=old)
        for k, x in enumerate(item):
            bad = list(item)
            for invalid in (x[:-1], x.astype(np.float32), np.ma.masked_array(x, mask=True)):
                bad[k] = invalid
                with self.assertRaises(ValueError):
                    summarize(*bad)
            for y in (np.nan, np.inf, -0.01):
                bad[k] = x.copy()
                bad[k].flat[0] = y
                with self.assertRaises(ValueError):
                    summarize(*item, previous=tuple(bad))

    def test_lookahead_reset_and_port_order(self):
        base, v = arrays()
        v[..., 2, 2, 0] = 2.0
        v[..., 3, 2, 0] = 9.0
        v[..., 2, 2, 1] = 8.0
        item = fixture(base, v)
        _, _, dynamic, static = item
        first = dynamic.copy()
        first[..., 0] = 2.0
        swapped = dynamic[:, :, :, ::-1]
        changed = static.copy()
        changed[0, 1, 1, 1, -1] += 0.05
        permuted = dynamic.copy()
        permuted[0, 0, 0, 0, 1:3] = dynamic[0, 0, 0, 0, 2:0:-1]
        for dyn, sta in (
            (first, static),
            (static, static),
            (swapped, static),
            (dynamic, changed),
            (permuted, static),
        ):
            with self.assertRaisesRegex(ValueError, "history weights"):
                summarize(base, v, dyn, sta)
        with self.assertRaisesRegex(ValueError, "history weights"):
            summarize(*item, previous=(base, v, permuted, static))

    def test_shared_first_token_error(self):
        base, v, dyn, sta = fixture(*arrays())
        for loss in (dyn, sta):
            loss[0, 1, 1, 0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "blind"):
            summarize(base, v, dyn, sta)

    def test_prefix_drift_cannot_hide_in_final_sum(self):
        base, v, dyn, sta = fixture(*arrays())
        dyn[0, 1, 0, 1, 1:101] += 2e-11
        dyn[0, 1, 0, 1, 101:201] -= 2e-11
        with self.assertRaisesRegex(ValueError, "prefix"):
            summarize(base, v, dyn, sta)
