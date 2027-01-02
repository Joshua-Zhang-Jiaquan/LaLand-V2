"""Generated 64-history panels. No model, corpus or trace files."""

import copy
import json
import unittest

import numpy as np
from numpy.testing import assert_allclose

from unseen_pool import report


def _fixture(counts=None, constant=False):
    i = np.arange(64)
    if counts is None:
        counts = 12 + i // 4 - (i < 8)
    first = np.arange(256) < counts[:, None]
    loss, hit, group = {}, {}, {}
    rate = np.ones(64) / 32. if constant else (64 + i) / 4096.
    for w in (4, 16):
        for j, p in enumerate("SOFBMDU"):
            # Exact binary fractions. All gains are multiples of either one
            # document average or one ratio of sums, giving a two-column oracle.
            a = (6 - j) * (w // 4) * rate[:, None]
            loss[w, p] = np.where(first, 6., 2.) + 3.*a
            group[w, p] = first * (2. + a)
            hit[w, p] = (np.arange(256) + i[:, None] + j + w) % 5 == 0
    return loss, hit, group, first


def _independent_draws(counts):
    """Index actual replicas directly, independently of frequency-matrix arithmetic."""
    rng = np.random.default_rng(177313)
    rate = (64 + np.arange(64)) / 4096.
    draws = np.empty((20000, 2))
    for chunk in np.split(draws, 40):
        rows = rng.integers(0, 16, (500, 4, 16)) * 4 + np.arange(4)[:, None]
        values = rate[rows]
        selected = counts[rows]
        chunk[:, 0] = values.mean((1, 2))
        chunk[:, 1] = (selected * values).sum((1, 2)) / selected.sum((1, 2))
    means = np.array([rate.mean(), np.average(rate, weights=counts)])
    sd = draws.std(0, ddof=1)
    critical = np.quantile(np.max(np.abs((draws - means) / sd), axis=1), .95)
    return means, sd, critical, np.quantile(draws, [.025, .975], axis=0)


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = report.summarize(*_fixture())

    def test_all_seventy_two_intervals(self):
        s = self.result
        self.assertEqual(len(s["arms"]), 14)
        self.assertEqual(len(s["effects"]), 72)
        means, sd, critical, intervals = _independent_draws(_fixture()[3].sum(1))
        self.assertNotEqual(means[0], means[1])
        self.assertAlmostEqual(s["critical"], critical, places=11)
        expected = set()
        for item in s["effects"]:
            p, w, m = item["left"], item["width"], item["metric"]
            expected.add((p, w, m))
            self.assertEqual(item["right"], "U")
            scale = (6 - "SOFBMD".index(p)) * {4: 1, 16: 4, "16-4": 3}[w]
            scale *= {"full": 3, "first": 3, "group": 1, "conditional": 2}[m]
            j = int(m != "full")
            self.assertFalse(item["descriptive"])
            self.assertAlmostEqual(item["mean"], scale*means[j], places=13)
            self.assertAlmostEqual(item["sd"], scale*sd[j], places=13)
            assert_allclose(item["pointwise"], scale*intervals[:, j], atol=1.e-13, rtol=0)
            assert_allclose(item["simultaneous"], scale*(means[j] + sd[j]*critical*np.array([-1, 1])),
                            atol=1.e-13, rtol=0)
        self.assertEqual(len(expected), 72)
        self.assertTrue(all(s["checks"].values()))

    def test_joint_family_with_independent_perturbations(self):
        loss, hit, group, first = _fixture()
        rng = np.random.default_rng(5031)
        for key in loss:
            loss[key] += rng.uniform(-.5, .5, (64, 1))
            group[key] += first * rng.uniform(-.5, .5, (64, 1))
        summary = report.summarize(loss, hit, group, first)
        # A different draw-count construction. Recompute each effect from
        # its labels, including the interaction before standardization.
        generator = np.random.default_rng(177313)
        freq = np.zeros((64, 20000))
        for start in range(0, 20000, 500):
            draws = generator.integers(16, size=(500, 4, 16))
            idx = 4 * draws + np.arange(4)[:, None]
            np.add.at(freq, (idx, np.arange(start, start + 500)[:, None, None]), 1.)
        denominators = first.sum(1) @ freq
        maximum = np.zeros(20000)
        for row in summary["effects"]:
            path, metric = row["left"], row["metric"]
            widths = (16, 4) if row["width"] == "16-4" else (row["width"],)
            diff = np.zeros_like(loss[4, "U"])
            for sign, w in zip((1, -1), widths):
                raw = loss[w, path] - loss[w, "U"]
                g = group[w, path] - group[w, "U"]
                diff += sign * {"full": raw, "first": raw * first, "group": g,
                                "conditional": (raw - g) * first}[metric]
            n = first.sum() if metric != "full" else first.size
            draws = (diff.sum(1) @ freq) / (denominators if metric != "full" else n)
            mean = diff.sum() / n
            sd = draws.std(ddof=1)
            self.assertAlmostEqual(row["mean"], mean, places=12)
            self.assertAlmostEqual(row["sd"], sd, places=12)
            maximum = np.maximum(maximum, np.abs(draws - mean) / sd)
        self.assertAlmostEqual(summary["critical"], np.quantile(maximum, .95), places=11)

    def test_levels_and_json(self):
        s = json.loads(json.dumps(self.result, allow_nan=False, sort_keys=True))
        self.assertIs(report.validate(s), s)
        loss, hit, group, first = _fixture()
        for arm in s["arms"]:
            key = arm["width"], arm["path"]
            self.assertEqual(arm["hits"], int(hit[key].sum()))
            self.assertEqual(arm["first_hits"], int(hit[key][first].sum()))
            self.assertEqual(arm["full"], loss[key].mean())
            self.assertEqual(arm["conditional"], (loss[key] - group[key])[first].mean())
        md = report.render(s)
        self.assertEqual(md, report.render(self.result))
        self.assertIn("16K − 4K (primary)", md)
        self.assertIn("1,240", md)
        self.assertIn("All four checks passed.", md)

    def test_constants_and_nonconstant_domain_mixture(self):
        data = _fixture(constant=True)
        s = report.summarize(*data)
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        self.assertIn("†", report.render(s))
        # Constant rates by domain give a varying first-occurrence ratio
        # if the counts vary within domains, even with fixed domain sizes.
        data[0][16, "S"] += (np.arange(64) % 4)[:, None] / 32.
        s = report.summarize(*data)
        rows = {r["metric"]: r for r in s["effects"] if r["left"] == "S" and r["width"] == 16}
        self.assertTrue(rows["full"]["descriptive"])
        self.assertTrue(rows["group"]["descriptive"])
        self.assertFalse(rows["conditional"]["descriptive"])
        self.assertFalse(s["checks"]["all_pass"])

    def test_threshold_and_joint_lower_limit(self):
        # A positive interaction is insufficient if any of the three 16K gates fails.
        loss, hit, group, first = _fixture()
        tiny = (1 + np.arange(64)[:, None] / 64.) / 512.
        loss[16, "O"] = loss[16, "U"] + (group[16, "O"] - group[16, "U"]) + tiny
        s = report.summarize(loss, hit, group, first)
        self.assertEqual(s["checks"], dict(primary=True, B16=True, O16=False, F16=True, all_pass=False))
        contrast = next(e for e in s["effects"] if (e["left"], e["width"], e["metric"])
                        == ("O", 16, "conditional"))
        self.assertGreater(contrast["simultaneous"][0], 0.)
        self.assertLess(contrast["mean"], .010)
        # Concentrate a large gain on one document. The lower bound now crosses zero.
        loss[16, "O"][0] += 4.
        s = report.summarize(loss, hit, group, first)
        contrast = next(e for e in s["effects"] if (e["left"], e["width"], e["metric"])
                        == ("O", 16, "conditional"))
        self.assertGreater(contrast["mean"], .010)
        self.assertLess(contrast["simultaneous"][0], 0.)
        self.assertFalse(s["checks"]["O16"])

    def test_empty_draw_rules(self):
        # Some sampled English strata have no firsts. Keep the full draws.
        counts = np.full(64, 25)
        counts[::4] = 0
        counts[0] = 40
        result = report.summarize(*_fixture(counts))
        self.assertEqual(result["first_by_domain"]["English"], 40)
        self.assertAlmostEqual(result["critical"], _independent_draws(counts)[2], places=11)
        counts[0], counts[1] = 0, 65
        with self.assertRaisesRegex(ValueError, "roster"):
            report.summarize(*_fixture(counts))
        counts[:] = 0
        counts[:5] = 248
        with self.assertRaisesRegex(ValueError, "bootstrap draw"):
            report.summarize(*_fixture(counts))

    def test_input_checks(self):
        loss, hit, group, first = _fixture()
        key = (16, "U")
        for source, bad in ((loss, loss[key].astype(np.float32)), (hit, hit[key].astype(int)),
                            (group, group[key][:-1]), (loss, np.full_like(loss[key], np.inf)),
                            (group, np.full_like(group[key], np.nan)), (loss, -loss[key]),
                            (group, -group[key]), (group, group[key] + .01),
                            (group, (loss[key] + 3.e-6) * first)):
            saved, source[key] = source[key], bad
            with self.assertRaises(ValueError):
                report.summarize(loss, hit, group, first)
            source[key] = saved
        group[key] = first * (loss[key] + 1.e-6)
        result = report.summarize(loss, hit, group, first)
        self.assertLess(result["arms"][-1]["conditional"], 0.)
        for mask in (first.astype(float), ~first, first[:-1]):
            with self.assertRaises(ValueError):
                report.summarize(loss, hit, group, mask)
        del hit[key]
        with self.assertRaises(ValueError):
            report.summarize(loss, hit, group, first)

    def test_invalid_public_aggregates(self):
        for change in (
            lambda s: s.update(seed=1),
            lambda s: s.update(history_ids=[]),
            lambda s: s["first_by_domain"].update(math=0),
            lambda s: s["arms"][0].update(hits=True),
            lambda s: s["arms"][0].update(first_hits=1241),
            lambda s: s["arms"][0].update(group=0.),
            lambda s: s["effects"].reverse(),
            lambda s: s["effects"][8].update(mean=.042),
            lambda s: s["effects"][0].update(sd=float("nan")),
            lambda s: s["effects"][1].update(pointwise=[1., 0.]),
            lambda s: s["effects"][2].update(simultaneous=[0., 0.]),
            lambda s: s["checks"].update(primary=False),
            lambda s: s["checks"].update(all_pass=1),
        ):
            broken = copy.deepcopy(self.result)
            change(broken)
            with self.assertRaises(ValueError):
                report.render(broken)


if __name__ == "__main__":
    unittest.main()
