"""Synthetic sequence and whole-pair oracles independent of the scoring equations."""

import json
import math
import random
import unittest

import numpy as np

import dual_history
import history_guard
import strict_history
import strict_stats
from guard_stats import summarize

BETA = math.exp(-math.log(2) / 4)
R = 1 - BETA


def mixture(*paths):
    cumulative = -np.logaddexp.reduce([math.log(p) - np.cumsum(x, axis=-1) for x, p in paths])
    return np.diff(cumulative, axis=-1, prepend=0.0)


def panel(seed, identical=False):
    rng = np.random.default_rng(seed)
    v = rng.uniform(4, 6, (36, 2, 2, 4, 3, 256))
    if identical:
        # Exact prefix sums keep differencing noise below the 1e-12 activity threshold.
        v = np.rint(v * 4) / 4
    f = v[..., 2:4, 2, :]
    b = np.broadcast_to(v[..., 1, 2, None, :], f.shape)
    child = f.copy() if identical else np.where(rng.random(f.shape) < 0.5, b, f)
    old = mixture((b, 0.5), (f, 0.5))
    strict = mixture((b, 0.5), (child, 0.5))
    guarded = mixture((b, BETA), (f, R / 2), (child, R / 2))
    return v, old, child, strict, guarded


def effects(data, width):
    v, old, child, strict, guard = data
    b = v[:, :, width, 1, 2, :].mean(-1)
    full = v[:, :, width, 2, 2, :].mean(-1)
    old, child, strict, regular = [
        x[:, :, width, 0, :].mean(-1) for x in (old, child, strict, guard)
    ]

    def budget(other):
        return -np.logaddexp(math.log(BETA) - 256 * b, math.log(R) - 256 * other) / 256

    return dict(
        over_buffer=b - regular,
        swap=guard[:, :, width, 1, :].mean(-1) - regular,
        over_original=old - regular,
        over_strict=strict - regular,
        over_full_budget=budget(full) - regular,
        over_strict_budget=budget(child) - regular,
        reduced_harm=np.maximum(old - b, 0) - np.maximum(regular - b, 0),
    )


def frequencies():
    rng = np.random.default_rng(42)
    counts = np.zeros((10000, 36))
    for start, n in ((0, 3), (3, 33)):
        np.add.at(counts, (np.arange(10000)[:, None], start + rng.integers(n, size=(10000, n))), 1)
    return counts


class Guard(unittest.TestCase):
    def test_rewards_changes_and_intervals(self):
        early, late = panel(17), panel(72)
        for x in (*early, *late):
            x.flags.writeable = False
        out = summarize(*late, previous=early)
        json.dumps(out, allow_nan=False)
        counts = frequencies()
        for i, w in enumerate(("neural65", "neural131")):
            prior, current = effects(early, i), effects(late, i)
            for label, expected in (
                ("scores", current),
                ("change", {k: v - prior[k] for k, v in current.items()}),
            ):
                table = out[label][w]
                self.assertEqual(set(table), set(expected))
                for key, x in expected.items():
                    cell = table[key]
                    avg = x.mean(1)
                    self.assertAlmostEqual(cell["mean"], x.mean())
                    self.assertEqual(cell["positives"], int((avg > 1e-12).sum()))
                    self.assertEqual(cell["negatives"], int((avg < -1e-12).sum()))
                    self.assertAlmostEqual(cell["by_domain"]["en"], x[:3].mean())
                    self.assertAlmostEqual(cell["by_domain"]["math"], x[3:].mean())
                    ci = np.quantile(counts @ avg / 36, [0.025, 0.975])
                    np.testing.assert_allclose(cell["ci95"], ci, atol=2e-14, rtol=0)
            risk = out["recipient_risk"][w]
            self.assertEqual(risk["regressions"], int((current["over_buffer"] < -1e-12).sum()))
            self.assertAlmostEqual(
                risk["mean_positive_increase"], np.maximum(-current["over_buffer"], 0).mean()
            )
            self.assertAlmostEqual(
                out["scores"][w]["reduced_harm"]["mean"],
                out["original_risk"][w]["mean_positive_increase"] - risk["mean_positive_increase"],
            )
        self.assertEqual(out["previous_audit"], summarize(*early)["audit"])

    def test_original_and_strict_identity(self):
        v, o, s, t, g = panel(24, identical=True)
        b = v[..., 1, 2, :]
        static = math.log(2) - np.logaddexp(-b[..., None, :], -s)
        old = strict_stats.summarize(b, v, o, s, t, static)
        result = summarize(v, o, s, t, g, previous=(v, o, s, t, g))
        self.assertEqual(old["original_risk"], result["original_risk"])
        self.assertEqual(old["recipient_risk"], result["strict_risk"])
        for name, row in result["scores"].items():
            for key in ("over_full_budget", "over_strict_budget"):
                self.assertEqual(row[key]["ties"], 36)
                self.assertEqual(row[key]["active_targets"], 0)
            for entry in result["change"][name].values():
                self.assertEqual(entry["ci95"], [0, 0])
            self.assertNotIn("active_targets", row["reduced_harm"])

    def test_budget_controls_follow_only_intact_histories(self):
        v = np.full((36, 2, 2, 4, 3, 256), 4.0)
        f = v[..., 2:4, 2, :]
        b = np.broadcast_to(v[..., 1, 2, None, :], f.shape)
        child = b.copy()
        f[:, :, 0, 0, 0] = 1.0
        child[:, :, 1, 0, 0] = 1.0
        # The exchanged histories favor the opposite allocation.
        f[:, :, 1, 1, 0] = 1.0
        child[:, :, 0, 1, 0] = 1.0
        result = summarize(
            v,
            mixture((b, 0.5), (f, 0.5)),
            child,
            mixture((b, 0.5), (child, 0.5)),
            mixture((b, BETA), (f, R / 2), (child, R / 2)),
        )
        table = result["scores"]
        self.assertLess(table["neural65"]["over_full_budget"]["ci95"][1], 0)
        self.assertGreater(table["neural131"]["over_full_budget"]["ci95"][0], 0)
        self.assertGreater(table["neural65"]["over_strict_budget"]["ci95"][0], 0)
        self.assertLess(table["neural131"]["over_strict_budget"]["ci95"][1], 0)

    def test_live_synthetic_readers(self):
        rng = random.Random(24)
        prefix = [rng.randrange(4) for _ in range(300)]
        old, strict, guard = [
            m.Reader(prefix, 245, 256) for m in (dual_history, strict_history, history_guard)
        ]
        active = set()
        records = []
        for _ in range(256):
            a, b, c = old.predict(), strict.predict(), guard.predict()
            self.assertEqual(b.admits, c.admitted)
            active.add(c.admitted)
            y = rng.randrange(4)
            base = math.log(4)

            def loss(pred, index):
                return dual_history.combine((0, pred.prior[index]), (pred.components[index],)).loss(
                    y, base
                )

            records.append(
                (
                    loss(a, 0),
                    loss(a, 1),
                    loss(b, 1),
                    old.observe(y, base)[0],
                    strict.observe(y, base)[0],
                    guard.observe(y, base),
                )
            )
        self.assertEqual(active, {True, False})
        buffer, full, child, original, filtered, guarded = np.transpose(records)
        v = np.zeros((36, 2, 2, 4, 3, 256))
        v[..., 1, 2, :], v[..., 2:4, 2, :] = buffer, full
        out = summarize(
            v,
            *(np.broadcast_to(a, (36, 2, 2, 2, 256)) for a in (original, child, filtered, guarded)),
        )
        self.assertLess(out["audit"]["guarded"]["max_dynamic_error"], 1e-12)
        self.assertLess(out["audit"]["via_original_strict"]["max_prefix_error"], 1e-12)
        self.assertLess(out["audit"]["via_budget_split"]["max_prefix_error"], 1e-12)

    def test_sharp_budget_and_large_odds(self):
        v = np.full((36, 2, 2, 4, 3, 256), 4.0)
        f = v[..., 2:4, 2, :]
        f[:, 0] = 24
        f[:, 1, ..., :128] = 1
        f[:, 1, ..., 128:] = 23
        b = np.broadcast_to(v[..., 1, 2, None, :], f.shape)
        old = mixture((b, 0.5), (f, 0.5))
        g = mixture((b, BETA), (f, R))
        self.assertGreater((g - b).max(), math.log(2) / 4)
        out = summarize(v, old, f, old, g)
        cap = math.log(2) / 4
        self.assertAlmostEqual(out["audit"]["guarded"]["max_prefix_regret"]["buffer"], cap)
        for w in ("neural65", "neural131"):
            self.assertAlmostEqual(out["recipient_risk"][w]["max_positive_increase"], cap / 256)
            self.assertEqual(out["recipient_risk"][w]["regressions"], 72)
            self.assertAlmostEqual(out["scores"][w]["reduced_harm"]["mean"], 3 * cap / 256)

    def test_blind_lookahead_and_cumulative_drift(self):
        data = panel(30)
        for idx in (1, 2, 3, 4):
            bad = list(data)
            x = bad[idx] = bad[idx].copy()
            x[0, 1, 1, 1, 0] += 1e-7
            with self.assertRaises(ValueError):
                summarize(*bad)
        for idx in (1, 3, 4):
            bad = list(data)
            x = bad[idx] = bad[idx].copy()
            x[0, 1, 1, 1, 0] += 1e-11
            with self.assertRaisesRegex(ValueError, "blind"):
                summarize(*bad)
            x[...] = data[idx]
            x[0, 0, 0, 0, 1:101] += 2e-11
            x[0, 0, 0, 0, 101:201] -= 2e-11
            with self.assertRaisesRegex(ValueError, "prefix"):
                summarize(*bad)
        with self.assertRaises(ValueError):
            summarize(*data, previous=tuple(bad))
        v, o, s, t, g = data
        static = -np.log(
            BETA * np.exp(-v[..., 1, 2, None, :])
            + R / 2 * (np.exp(-v[..., 2:4, 2, :]) + np.exp(-s))
        )
        with self.assertRaisesRegex(ValueError, "causal"):
            summarize(v, o, s, t, static)
        lookahead = mixture(
            (np.broadcast_to(v[..., 1, 2, None, :], s.shape), BETA),
            (v[..., 2:4, 2, :], R / 2),
            (s, R / 2),
        )
        lookahead[..., 1:] = lookahead[..., 2:].mean(-1, keepdims=True)
        with self.assertRaisesRegex(ValueError, "causal"):
            summarize(v, o, s, t, lookahead)

    def test_malformed_arrays(self):
        data = panel(49)
        for prev in (data[:-1], list(data)):
            with self.assertRaises(ValueError):
                summarize(*data, previous=prev)
        for i, x in enumerate(data):
            corrupt = x.copy()
            corrupt.flat[0] = np.nan
            for bad in (x[1:], x.astype(np.float32), np.ma.array(x), corrupt, -x):
                with self.assertRaises(ValueError):
                    summarize(*data[:i], bad, *data[i + 1 :])
