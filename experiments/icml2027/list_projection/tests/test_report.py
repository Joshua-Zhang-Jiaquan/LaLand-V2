"""Synthetic projection panels and a separate frequency-count bootstrap."""

from copy import deepcopy
import json
import unittest

import numpy as np

from list_projection import report


DOMAINS = ("English", "Chinese", "math", "QA")
KEYS = ("B-C", "C-X", "dominance", "C-J", "J-split", "split-X", "repeat", "unseen")


def fixture():
    rng = np.random.default_rng(82)
    i, j = np.indices((64, 256))
    rep = j < 154 + i
    x = 2. + (i % 4)/16 + j/4096
    loss = dict(X=x)
    shared = x + (3 + i)/8192
    # Tilt the balance in different directions for each arm. The first 32 targets
    # are explicitly listed hits in this generated fixture.
    for b, scoring, residual in zip("LSFR", (2, 16, 4, 8), (1, 8, 20, 8), strict=True):
        def noise():
            return rng.integers(-7, 8, (64, 1))/4096
        c = x + residual/256 + noise()
        loss[b + "_C"] = c
        loss[b] = c + scoring/256 + noise()
        loss[b + "_J"] = np.where(j < 32, x, c + noise())
        loss[b + "_split"] = np.where(~rep, shared, np.where(j < 32, x, x + .015625 + noise()))
    return loss, rep


def independent(values, repeated):
    """Resample complete aligned histories using replicate-by-document multiplicities."""
    x = values["X"]
    panel = []
    for reader in "LSFR":
        b, c, j, split = [values[reader + tag] for tag in ("", "_C", "_J", "_split")]
        panel.extend((b-c, c-x, b-2*c+x, c-j, j-split, split-x,
                      repeated*(split-x), (~repeated)*(split-x)))
    docs = np.column_stack([v.sum(axis=1)/256 for v in panel])
    gen = np.random.Generator(np.random.PCG64(177313))
    samples = np.empty((20000, 32))
    for start in range(0, 20000, 250):
        selected = gen.integers(0, 16, size=(250, 4, 16))*4 + np.arange(4)[None, :, None]
        offsets = 64*np.arange(250)[:, None, None]
        counts = np.bincount((selected + offsets).ravel(), minlength=250*64).reshape(250, 64)
        samples[start:start+250] = (counts/64) @ docs
    sd = samples.std(axis=0, ddof=1)
    maxima = np.max(np.abs((samples - docs.mean(axis=0)) / sd), axis=1)
    return docs, sd, np.percentile(samples, [2.5, 97.5], axis=0), np.percentile(maxima, 95)


class ProjectionReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.repeated = fixture()
        cls.s = report.summarize(cls.loss, cls.repeated)

    def test_all_32_ordered_contrasts_share_one_family(self):
        docs, sd, point, critical = independent(self.loss, self.repeated)
        self.assertTrue((sd > 0).all())
        s = self.s
        self.assertEqual((s["documents"], s["targets"], s["draws"], s["seed"], s["primary"]),
                         (64, 16384, 20000, 177313, "S"))
        self.assertAlmostEqual(s["critical"], critical, places=10)
        names = [(arm, key) for arm in "LSFR" for key in KEYS]
        self.assertEqual([(r["reader"], r["contrast"]) for r in s["effects"]], names)
        for j, row in enumerate(s["effects"]):
            self.assertFalse(row["descriptive"])
            self.assertEqual(row["mean"], docs[:, j].mean())
            self.assertAlmostEqual(row["sd"], sd[j], places=13)
            for i, name in enumerate(DOMAINS):
                self.assertEqual(row["domains"][name], docs[i::4, j].mean())
            np.testing.assert_allclose(row["pointwise"], point[:, j], atol=2e-14, rtol=0)
            expected = row["mean"] + np.array([-1, 1])*sd[j]*critical
            np.testing.assert_allclose(row["simultaneous"], expected, atol=2e-13, rtol=0)
        self.assertEqual([s["decisions"][b]["priority"] for b in "LSFR"],
                         ["unresolved", "scoring", "coverage", "unresolved"])
        self.assertTrue(s["decisions"]["S"]["approximate_retention"])
        self.assertFalse(s["decisions"]["F"]["approximate_retention"])

    def test_group_means_and_all_target_denominators(self):
        g = self.s["groups"]
        self.assertEqual(len(g["pooled"]), 17)
        for i, name in enumerate((*DOMAINS, None)):
            scope = g["pooled"] if name is None else g["domains"][name]
            ix = slice(None) if name is None else slice(i, None, 4)
            rep = self.repeated[ix]
            for k, x in self.loss.items():
                z = x[ix]
                for key, mask in (("total", np.ones_like(rep)), ("repeat", rep), ("unseen", ~rep)):
                    group = scope[k][key]
                    self.assertEqual(group["count"], mask.sum())
                    self.assertEqual(group["nll"], z[mask].mean())
                    self.assertEqual(group["minimum"], z[mask].min())
                    self.assertEqual(group["negative_count"], 0)
                    self.assertEqual(group["contribution"], z[mask].sum()/z.size)
        self.assertEqual(self.s["unseen_max_spread"], 0.)
        gap = self.loss["S_split"] - self.loss["X"]
        for key, mask in (("repeat", self.repeated), ("unseen", ~self.repeated)):
            row = next(r for r in self.s["effects"] if r["reader"] == "S" and r["contrast"] == key)
            self.assertEqual(row["mean"], gap[mask].sum()/16384)
            self.assertNotEqual(row["mean"], gap[mask].mean())

    def test_empty_strata_and_constant_effects(self):
        i, j = np.indices((64, 256))
        x = 1. + (i % 4)/4
        values = {k: x for k in self.loss}
        for b in "LSFR":
            values[b] = x + .125
            values[b + "_C"] = x + .03125
        for repeated in (j < 0, j >= 0, i % 4 == 3):
            s = report.summarize(values, repeated)
            self.assertIsNone(s["critical"])
            self.assertTrue(all(e["descriptive"] for e in s["effects"]))
            for b in "LSFR":
                self.assertEqual(s["decisions"][b],
                                 dict(priority="unresolved", approximate_retention=False))
            for d in DOMAINS:
                for k in ("repeat", "unseen"):
                    row = s["groups"]["domains"][d]["X"][k]
                    if not row["count"]:
                        self.assertEqual(row, dict(nll=None, count=0, negative_count=0,
                                                   minimum=None, contribution=0.))
            self.assertIn("Descriptive", report.render(s))

    def test_small_negative_values_remain_in_metrics(self):
        values = deepcopy(self.loss)
        values["F"][0, 1] = -1e-5
        values["F"][-1, -1] = -1e-9
        s = report.summarize(values, self.repeated)
        row = s["groups"]["pooled"]["F"]
        self.assertEqual((row["total"]["negative_count"], row["total"]["minimum"]), (2, -1e-5))
        self.assertEqual(row["repeat"]["negative_count"], 1)
        self.assertEqual(row["unseen"]["negative_count"], 1)
        self.assertAlmostEqual(row["total"]["nll"], values["F"].mean(), places=14)
        self.assertAlmostEqual(s["effects"][16]["mean"], (values["F"]-values["F_C"]).mean(),
                               places=14)

    def test_split_agreement_checked_at_each_unseen_target(self):
        values = deepcopy(self.loss)
        values["L_split"][0, 250] += 7e-11
        values["L_split"][0, 251] -= 7e-11
        self.assertLessEqual(report.summarize(values, self.repeated)["unseen_max_spread"], 1e-10)
        # Each arm is within the tolerance of S individually. The full spread fails.
        values["R_split"][0, 250] -= 7e-11
        values["R_split"][0, 251] += 7e-11
        with self.assertRaisesRegex(ValueError, "unseen"):
            report.summarize(values, self.repeated)

    def test_strict_panel(self):
        for bad in (np.nan, -np.inf, np.inf, np.nextafter(-1e-5, -1.)):
            bad_loss = self.loss["L"].copy()
            bad_loss[-1, 255] = bad
            with self.assertRaises(ValueError):
                report.summarize(dict(self.loss, L=bad_loss), self.repeated)
        for x in (self.loss["L"].astype(np.float32), self.loss["L"].T, np.ma.array(self.loss["L"])):
            with self.assertRaises(ValueError):
                report.summarize(dict(self.loss, L=x), self.repeated)
        for mask in (self.repeated.astype(np.uint8), self.repeated[:, 1:], np.ma.array(self.repeated)):
            with self.assertRaises(ValueError):
                report.summarize(self.loss, mask)
        for panel in ({k: v for k, v in self.loss.items() if k != "L_J"}, dict(self.loss, T=self.loss["X"])):
            with self.assertRaises(ValueError):
                report.summarize(panel, self.repeated)

    def test_decision_edges(self):
        rows = deepcopy(self.s["effects"])
        score, residual, dom = rows[8:11]
        def verdict():
            return report._decisions(rows)["S"]
        score.update(mean=.01, simultaneous=[1e-8, .02])
        dom.update(simultaneous=[1e-8, .04])
        residual.update(mean=.01, simultaneous=[1e-8, .05])
        self.assertEqual(verdict(), dict(priority="scoring", approximate_retention=False))
        score["mean"] = .01 - 1e-9
        self.assertEqual(verdict()["priority"], "unresolved")
        score.update(mean=.01, simultaneous=[0., .02])
        self.assertEqual(verdict()["priority"], "unresolved")
        dom["simultaneous"] = [-.05, 0.]
        self.assertEqual(verdict()["priority"], "unresolved")
        dom["simultaneous"] = [-.05, -1e-8]
        self.assertEqual(verdict()["priority"], "coverage")
        residual["simultaneous"] = [0., .04999]
        self.assertEqual(verdict(), dict(priority="unresolved", approximate_retention=True))
        residual.update(descriptive=True, simultaneous=[.01, .01])
        self.assertEqual(verdict(), dict(priority="unresolved", approximate_retention=False))
        score.update(simultaneous=[.01, .02])
        dom.update(descriptive=True, simultaneous=[.01, .01])
        self.assertEqual(verdict()["priority"], "unresolved")

    def test_summary_round_trip_and_mutation(self):
        saved = json.dumps(self.s, allow_nan=False, sort_keys=True)
        text = report.render(json.loads(saved))
        self.assertEqual(text, report.render(self.s))
        self.assertIn("S is the primary reader", text)
        self.assertIn("32 contrasts", text)
        self.assertIn("no model selection", text)
        self.assertNotIn("sha256", text)
        for alter in (
            lambda s: s.update(primary="R"),
            lambda s: s["decisions"]["S"].update(priority="coverage"),
            lambda s: s["effects"].reverse(),
            lambda s: s["effects"][5].update(mean=.03),
            lambda s: s["effects"][8]["simultaneous"].reverse(),
            lambda s: s["groups"]["pooled"]["X"]["repeat"].update(count=1),
            lambda s: s["groups"]["pooled"]["S_C"]["total"].update(negative_count=3),
            lambda s: s["groups"]["domains"]["QA"]["L_J"]["unseen"].update(contribution=0.),
            lambda s: s.update(unseen_max_spread=2e-10),
            lambda s: s.update(rows=[]),
        ):
            bad = deepcopy(self.s)
            alter(bad)
            with self.assertRaises(ValueError):
                report.render(bad)
            bad["sha256"] = report._digest(bad)
            with self.assertRaises(ValueError):
                report.validate(bad)
