"""Synthetic score arrays and independent sequence and pair-bootstrap oracles."""

import json
import math
import unittest

import numpy as np

import dual_history_stats
from strict_stats import summarize


def mixture(buffer, other):
    # Compute sequence likelihoods before taking successive differences.
    b, f = buffer[..., None, :], other
    joint = math.log(2.0) - np.logaddexp(-b.cumsum(-1), -f.cumsum(-1))
    return np.diff(joint, axis=-1, prepend=0.0), -np.log((np.exp(-b) + np.exp(-f)) / 2)


def fixture(seed):
    rng = np.random.default_rng(seed)
    base = rng.uniform(5, 7, (36, 2, 2, 256))
    values = rng.uniform(4, 6, (36, 2, 2, 4, 3, 256))
    b = values[..., 1, 2, :]
    full = values[..., 2:4, 2, :]
    child = np.where(rng.random(full.shape) < 0.3, full, b[..., None, :])
    original, _ = mixture(b, full)
    dynamic, static = mixture(b, child)
    return base, values, original, child, dynamic, static


def recipients(data, width):
    base, values, old, child, dyn, sta = data
    b = values[:, :, width, 1, 2, :].mean(-1)
    old, child, dyn, sta = [x[:, :, width].mean(-1) for x in (old, child, dyn, sta)]
    live = dyn[..., 0]
    return dict(
        over_buffer=b - live,
        over_original=old[..., 0] - live,
        over_child=child[..., 0] - live,
        over_static=sta[..., 0] - live,
        swap=dyn[..., 1] - live,
        over_base=base[:, :, width].mean(-1) - live,
        reduced_harm=np.maximum(old[..., 0] - b, 0) - np.maximum(live - b, 0),
    )


def frequencies():
    """Counts for whole pairs, with no pooling across the two strata."""
    out = np.zeros((10000, 36))
    rng = np.random.default_rng(42)
    for start, n in ((0, 3), (3, 33)):
        ids = start + rng.integers(n, size=(10000, n))
        np.add.at(out, (np.arange(10000)[:, None], ids), 1)
    return out


class Strict(unittest.TestCase):
    def test_paired_contrasts_and_changes(self):
        early, late = fixture(11), fixture(95)
        for x in (*early, *late):
            x.flags.writeable = False
        result = summarize(*late, previous=early)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["cluster_counts"], dict(en=3, math=33))
        self.assertEqual(result["targets"], 18432)
        counts = frequencies()
        for i, name in enumerate(("neural65", "neural131")):
            before, now = recipients(early, i), recipients(late, i)
            for field, expected in (
                ("scores", now),
                ("change", {k: v - before[k] for k, v in now.items()}),
            ):
                table = result[field][name]
                self.assertEqual(set(table), set(expected))
                for metric, x in expected.items():
                    cell = table[metric]
                    pairs = x.mean(1)
                    self.assertAlmostEqual(cell["mean"], x.mean())
                    self.assertAlmostEqual(cell["by_domain"]["en"], x[:3].mean())
                    self.assertAlmostEqual(cell["by_domain"]["math"], x[3:].mean())
                    self.assertEqual(cell["positives"], int((pairs > 1e-12).sum()))
                    self.assertEqual(cell["negatives"], int((pairs < -1e-12).sum()))
                    self.assertEqual(cell["ties"], int((abs(pairs) <= 1e-12).sum()))
                    ci = np.quantile((counts @ pairs) / 36, [0.025, 0.975])
                    np.testing.assert_allclose(cell["ci95"], ci, rtol=0, atol=2e-14)
        self.assertEqual(result["previous_audit"], summarize(*early)["audit"])

    def test_reduced_harm_clips_recipient_means(self):
        base = np.full((36, 2, 2, 256), 6.0)
        v = np.full((36, 2, 2, 4, 3, 256), 5.0)
        # Direction zero sees early harm but ends better. Direction one ends worse.
        v[:, 0, :, 2, 2, :2] = [6.0, 2.0]
        v[:, 1, :, 2, 2, 0] = 7.0
        b = v[..., 1, 2, :]
        original, _ = mixture(b, v[..., 2:4, 2, :])
        child = np.full_like(original, 5.0)
        report = summarize(base, v, original, child, *mixture(b, child))
        self.assertNotIn("change", report)
        self.assertNotIn("previous_audit", report)
        expected = (math.log(2) - math.log1p(math.exp(-2))) / 512
        for name in ("neural65", "neural131"):
            new, old = report["recipient_risk"][name], report["original_risk"][name]
            self.assertEqual(
                (new["recipients"], new["regressions"], old["regressions"]), (72, 0, 36)
            )
            self.assertLess(old["mean_increase"], 0)
            self.assertAlmostEqual(old["mean_positive_increase"], expected)
            cell = report["scores"][name]["reduced_harm"]
            self.assertAlmostEqual(cell["mean"], expected)
            self.assertEqual((cell["active_recipients"], cell["positives"]), (36, 36))
            self.assertNotIn("active_targets", cell)
            np.testing.assert_allclose(cell["ci95"], [expected, expected], atol=1e-14, rtol=0)

    def test_both_mixture_audits_and_original_statistics(self):
        x = fixture(291)
        base, v, old, child, dynamic, static = x
        _, fixed = mixture(v[..., 1, 2, :], v[..., 2:4, 2, :])
        original = dual_history_stats.summarize(base, v, old, fixed)
        other = v.copy()
        other[..., 2:4, 2, :] = child
        new = dual_history_stats.summarize(base, other, dynamic, static)
        strict = summarize(*x)
        self.assertEqual(strict["original_risk"], original["recipient_risk"])
        self.assertEqual(strict["recipient_risk"], new["recipient_risk"])
        self.assertEqual(strict["audit"]["dynamic"], new["audit"])
        self.assertNotIn("max_static_error", strict["audit"]["original"])
        self.assertAlmostEqual(
            strict["audit"]["original"]["max_prefix_regret"], original["audit"]["max_prefix_regret"]
        )
        for name in ("neural65", "neural131"):
            row = strict["scores"][name]
            self.assertEqual(row["over_child"], new["scores"][name]["over_full"])
            for field in ("over_buffer", "over_static", "swap", "over_base"):
                self.assertEqual(row[field], new["scores"][name][field])

    def test_reject_wrong_child_swap_static_and_prefix_drift(self):
        x = fixture(12)
        for index in (2, 3, 4, 5):
            bad = list(x)
            bad[index] = bad[index].copy()
            bad[index][0, 1, 1, 1, 0] += 0.02
            with self.subTest(index=index), self.assertRaises(ValueError):
                summarize(*bad)
            with self.subTest(previous_index=index), self.assertRaises(ValueError):
                summarize(*x, previous=tuple(bad))
        for index in (2, 4):
            bad = list(x)
            y = bad[index] = bad[index].copy()
            y[0, 0, 1, 1, 1:101] += 2e-11
            y[0, 0, 1, 1, 101:201] -= 2e-11
            with self.assertRaisesRegex(ValueError, "prefix"):
                summarize(*bad)

    def test_identity_child_and_repeated_panel(self):
        base, v, old, *_ = fixture(102)
        child = v[..., 2:4, 2, :]
        dynamic, static = mixture(v[..., 1, 2, :], child)
        inputs = (base, v, old, child, dynamic, static)
        report = summarize(*inputs, previous=inputs)
        self.assertEqual(report["original_risk"], report["recipient_risk"])
        for name in ("neural65", "neural131"):
            equal = [report["scores"][name][key] for key in ("over_original", "reduced_harm")]
            for cell in [*equal, *report["change"][name].values()]:
                self.assertEqual((cell["mean"], cell["ci95"]), (0.0, [0.0, 0.0]))
                self.assertEqual((cell["ties"], cell["active_recipients"]), (36, 0))

    def test_input_contract(self):
        x = fixture(33)
        for old in (list(x), x[:-1]):
            with self.assertRaises(ValueError):
                summarize(*x, previous=old)
        for i, part in enumerate(x):
            damaged = part.copy()
            damaged.flat[0] = np.nan
            for invalid in (part[1:], part.astype(np.float32), np.ma.array(part), damaged, -part):
                with self.assertRaises(ValueError):
                    summarize(*x[:i], invalid, *x[i + 1 :])
