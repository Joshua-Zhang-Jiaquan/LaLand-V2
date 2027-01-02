"""Generated panels only. Independently resample document frequencies for both metrics."""

from copy import deepcopy
import json
import unittest

import numpy as np

from competition_report import _decide, _digest, render, summarize


ARMS = "SRXOFUAB"
DOMAINS = ("English", "Chinese", "math", "QA")
PAIRS = ("SO", "SF", "SU", "OF", "OU", "FU", "AU", "BU", "RU", "XU")


def fixture():
    rng = np.random.default_rng(21)
    i, j = np.indices((64, 256))
    base = 2. + (i % 4) / 8 + j / 2048
    loss, hit = {}, {}
    for a, level, p in zip(ARMS, (10, 7, 6, 9, 8, 4, 7, 6),
                           (.48, .58, .64, .55, .59, .69, .58, .62), strict=True):
        loss[a] = base + level/32. + rng.integers(-7, 8, (64, 1))/1024
        hit[a] = rng.random((64, 256)) < p
    return loss, hit


def independent(docs):
    """Each replicate uses a frequency vector over complete documents, shared across pairs."""
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20000, 10))
    for start in range(0, 20000, 250):
        indices = 4 * rng.integers(0, 16, (250, 4, 16)) + np.arange(4)[None, :, None]
        slots = indices + np.arange(250)[:, None, None] * 64
        weights = np.bincount(slots.ravel(), minlength=250*64).reshape(250, 64)
        boot[start:start+250] = (weights/64) @ docs
    sd = boot.std(axis=0, ddof=1)
    z = np.abs(boot - docs.mean(axis=0)) / sd
    return sd, np.percentile(boot, [2.5, 97.5], axis=0), np.percentile(z.max(axis=1), 95)


class CompetitionReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit = fixture()
        cls.s = summarize(cls.loss, cls.hit)

    def test_independent_families_and_document_votes(self):
        self.assertNotEqual(self.s["loss"]["critical"], self.s["hit"]["critical"])
        for key, values, sign in (("loss", self.loss, 1), ("hit", self.hit, -1)):
            family = self.s[key]
            self.assertEqual(tuple(family[k] for k in ("documents", "targets", "seed", "draws")),
                             (64, 16384, 177313, 20000))
            levels = {a: x.mean(axis=1) for a, x in values.items()}
            docs = np.column_stack([sign*(levels[a]-levels[b]) for a, b in PAIRS])
            sd, pointwise, cv = independent(docs)
            self.assertAlmostEqual(family["critical"], cv, places=11)
            labels = [f"{a}->{b}" for a, b in PAIRS]
            self.assertEqual([r["label"] for r in family["effects"]], labels)
            for i, ((a, b), r) in enumerate(zip(PAIRS, family["effects"], strict=True)):
                v = docs[:, i]
                self.assertEqual((r["left"], r["right"]), (a, b))
                self.assertEqual(r["mean"], v.mean())
                self.assertFalse(r["descriptive"])
                self.assertAlmostEqual(r["sd"], sd[i], places=12)
                np.testing.assert_allclose(r["pointwise"], pointwise[:, i], atol=1e-14, rtol=0)
                limits = v.mean() + np.array([-1., 1.])*cv*sd[i]
                np.testing.assert_allclose(r["simultaneous"], limits, atol=1e-13, rtol=0)
                for j, d in enumerate((*DOMAINS, None)):
                    w, row = (v, r) if d is None else (v[j::4], r["by_domain"][d])
                    if d:
                        self.assertEqual(r["domains"][d], w.mean())
                    self.assertEqual((row["wins"], row["ties"], row["losses"]),
                                     ((w > 0).sum(), (w == 0).sum(), (w < 0).sum()))
                    if key == "hit":
                        idx = slice(None) if d is None else slice(j, None, 4)
                        first, second = self.hit[a][idx], self.hit[b][idx]
                        self.assertEqual(row["transitions"],
                                         dict(gains=(second & ~first).sum(),
                                              losses=(first & ~second).sum()))

    def test_reader_levels_and_json(self):
        for k in ARMS:
            row = self.s["readers"][k]
            for i, d in enumerate((*DOMAINS, None)):
                rec = row if d is None else row["domains"][d]
                idx = slice(None) if d is None else slice(i, None, 4)
                x, h = self.loss[k][idx], self.hit[k][idx]
                self.assertEqual(rec["documents"], len(x))
                self.assertEqual(rec["targets"], x.size)
                self.assertEqual(rec["nll"], x.mean())
                self.assertEqual(rec["hit_rate"], h.mean())
                self.assertEqual(rec["hits"], h.sum())
        stored = json.dumps(self.s, allow_nan=False, sort_keys=True)
        obj = json.loads(stored)
        self.assertEqual(self.s, obj)
        text = render(obj)
        self.assertEqual(text, render(self.s))
        for phrase in ["MAIN-COMPETITION", "20,000", "16,384", "B->U", "Simultaneous 95%",
                       "One-step fallback eligible", "Prioritize refresh", "Hit gains / losses"]:
            self.assertIn(phrase, text)
        def small(x):
            if isinstance(x, list):
                self.assertLessEqual(len(x), 10)
                for v in x:
                    small(v)
            if isinstance(x, dict):
                for v in x.values():
                    small(v)
        small(obj)

    def test_all_constant_by_domain_is_descriptive(self):
        i, j = np.indices((64, 256))
        loss = {a: (i % 4 + 9 - k).astype(np.float64) for k, a in enumerate(ARMS)}
        hit = {a: j < k + i % 4 for k, a in enumerate(ARMS)}
        s = summarize(loss, hit)
        for f in ("loss", "hit"):
            self.assertIsNone(s[f]["critical"])
            self.assertTrue(all(r["descriptive"] for r in s[f]["effects"]))
        self.assertFalse(any(s["material"].values()))
        self.assertFalse(any(s["decisions"].values()))
        self.assertIn("all contrasts are descriptive", render(s))

    def test_small_unresolved_loss_and_noncontiguous_inputs(self):
        loss = {k: np.zeros((64, 256)) for k in ARMS}
        loss["S"][0] = 1e-200
        s = summarize(loss, self.hit)
        self.assertFalse(any(s["material"].values()))
        self.assertTrue(s["loss"]["effects"][0]["descriptive"])
        self.assertEqual(s["loss"]["effects"][0]["wins"], 1)
        panels = [{k: np.asfortranarray(src[k]) for k in reversed(ARMS)}
                  for src in (self.loss, self.hit)]
        self.assertEqual(summarize(*panels), self.s)

    def test_transition_ties_and_independent_fallback(self):
        loss, _ = fixture()
        hit = {a: np.zeros((64, 256), bool) for a in ARMS}
        hit["S"][:, 0] = True
        hit["O"][:, 1] = True
        s = summarize(loss, hit)
        row = s["hit"]["effects"][0]
        self.assertEqual(row["transitions"], dict(gains=64, losses=64))
        self.assertEqual((row["mean"], row["ties"]), (0., 64))
        self.assertTrue(row["descriptive"])
        self.assertTrue(s["decisions"]["one_step_fallback"])
        # F has a fixed negative hit change here. It is descriptive under the stated rule.
        self.assertTrue(s["decisions"]["fixed_pool_over_S"])
        self.assertTrue(s["decisions"]["refresh_priority"])
        hit["B"][:, :64] = True
        hit["B"][::3, 100] = True
        s = summarize(loss, hit)
        self.assertLess(s["hit"]["effects"][7]["simultaneous"][1], 0)
        self.assertFalse(s["material"]["B->U"])
        self.assertFalse(s["decisions"]["refresh_priority"])
        self.assertTrue(s["decisions"]["one_step_fallback"])

    def test_refresh_needs_every_control(self):
        self.assertTrue(all(self.s["decisions"].values()))
        for control in "SOFBA":
            loss = dict(self.loss, **{control: self.loss["U"]})
            s = summarize(loss, self.hit)
            self.assertFalse(s["material"][control + "->U"])
            self.assertFalse(s["decisions"]["refresh_priority"])
        # R and X are independent diagnostics for the priority rule.
        s = summarize(dict(self.loss, R=self.loss["U"], X=self.loss["U"]), self.hit)
        self.assertTrue(s["decisions"]["refresh_priority"])
        self.assertFalse(s["decisions"]["refresh_over_R"])

    def test_exact_rule_boundaries(self):
        loss, hits = deepcopy(self.s["loss"]), deepcopy(self.s["hit"])
        a, b = loss["effects"][0], hits["effects"][0]
        def eligible():
            return _decide(loss, hits)[1]["one_step_fallback"]
        a.update(mean=.01, simultaneous=[1e-9, .02])
        b.update(simultaneous=[-.02, 0.])
        self.assertTrue(eligible())
        a.update(mean=.01-1e-9)
        self.assertFalse(eligible())
        a.update(mean=.01, simultaneous=[0., .02])
        self.assertFalse(eligible())
        a.update(simultaneous=[1e-9, .02])
        b.update(simultaneous=[-.02, -1e-9])
        self.assertFalse(eligible())
        b.update(descriptive=True)
        self.assertTrue(eligible())
        a.update(descriptive=True)
        self.assertFalse(eligible())

    def test_strict_input(self):
        for bad in (np.nan, np.inf, -np.inf, -.000001):
            x = self.loss["U"].copy()
            x[63, 255] = bad
            with self.assertRaises(ValueError):
                summarize(dict(self.loss, U=x), self.hit)
        for data, key in ((self.loss, "loss"), (self.hit, "hit")):
            invalid = (np.ma.array(data["X"]), data["X"].T, data["X"].astype(np.uint8),
                       data["X"].astype(np.float32), data["X"].tolist())
            for bad in [dict(data, extra=data["X"]), {k: data[k] for k in ARMS[1:]},
                        *(dict(data, X=x) for x in invalid)]:
                with self.assertRaises(ValueError):
                    summarize(bad if key == "loss" else self.loss, bad if key == "hit" else self.hit)

    def test_validation_before_render(self):
        for alter in (
            lambda s: s["loss"].update(seed=3),
            lambda s: s["hit"]["effects"].reverse(),
            lambda s: s["readers"]["U"].update(hits=4),
            lambda s: s["loss"]["effects"][0].update(wins=True),
            lambda s: s["loss"]["effects"][0].update(simultaneous=[.01, .01]),
            lambda s: s["hit"]["effects"][3]["transitions"].update(gains=2),
            lambda s: s["loss"]["effects"][1]["domains"].update(math=20.),
            lambda s: s["material"].update({"S->U": False}),
            lambda s: s["decisions"].update(refresh_priority=False),
            lambda s: s["readers"]["A"].update(examples=["test"]),
        ):
            fake = deepcopy(self.s)
            alter(fake)
            with self.assertRaises(ValueError):
                render(fake)
            # Reconcile redundant fields even if a new integrity digest is supplied.
            fake["sha256"] = _digest(fake)
            with self.assertRaises(ValueError):
                render(fake)
        edited = deepcopy(self.s)
        edited["hit"]["effects"][0]["pointwise"][1] += .01
        with self.assertRaises(ValueError):
            render(edited)
