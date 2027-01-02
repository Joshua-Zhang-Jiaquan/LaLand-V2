"""Generated fixtures and an independent frequency-weight bootstrap."""

import json
import unittest

import numpy as np

from width_trial import histories, offers, render


def panel():
    rng = np.random.default_rng(73)
    out = {}
    for arm, offset in (("F1", 0.), ("F2", .01)):
        x = {}
        for name, value in (("N4", 4.), ("N16", 3.95), ("R4", 3.3), ("R16", 3.2),
                            ("C4_4", 3.6), ("C4_16", 3.5), ("C16_4", 3.55), ("C16_16", 3.498)):
            noise = rng.normal(size=(64, 1)) * .002 + rng.uniform(-.01, .01, (64, 256))
            x[name] = value + noise + (np.arange(64)[:, None] % 4) / 10.
        x["R4"] -= offset
        out[arm] = x
    return out


def offered():
    rng = np.random.default_rng(74)
    views, refs = {}, {}
    for model in ("F1", "F2"):
        for width in (4, 16):
            keys = ("original", "counts", "expected")
            loss = {k: np.full((64, 256), 3.) for k in keys}
            hit = {k: np.zeros((64, 256), bool) for k in keys}
            hit["original"][:, 1] = True
            hit["expected"][:, 2:4] = True
            loss["counts"][:, 1:5] -= rng.uniform(.03, .08, (64, 4))
            loss["expected"][:, 1:5] -= rng.uniform(.2, .3, (64, 4))
            ref = dict(exact=64, short=35, empty=157, ambiguous=2)
            c = dict(ref, multi=5, with_history=4, eligible=4, native_accesses=104, max_offers=2,
                     changed=dict(zip(keys, (0, 4, 4))), loss_changed=dict(zip(keys, (0, 4, 4))),
                     top_changed=dict(zip(keys, (0, 1, 3))), ambiguous=dict(zip(keys, (2, 3, 4))))
            views[model, width] = loss, hit, [c.copy() for _ in range(64)]
            refs[model, width] = loss["original"].copy(), hit["original"].copy(), [ref.copy() for _ in range(64)]
    return views, refs


def frequency_bootstrap(documents):
    """Generate whole-stratum frequencies and compute all statistics by matrix product."""
    rng = np.random.Generator(np.random.PCG64(177313))
    indices = rng.integers(0, 16, (20000, 4, 16))
    weights = np.empty((20000, 64), np.float64)
    for j in range(16):
        weights[:, j*4:j*4+4] = (indices == j).sum(axis=-1)
    np.testing.assert_equal(weights.sum(axis=1), np.full(20000, 64))
    draws = (weights / 64) @ documents
    avg = documents.mean(axis=0)
    sd = np.sqrt(np.sum((draws - draws.mean(0)) ** 2, axis=0) / 19999)
    z = np.abs(draws - avg) / sd
    return sd, np.percentile(draws, [2.5, 97.5], axis=0), np.percentile(z.max(axis=1), 95)


class TestWidth(unittest.TestCase):
    def compare(self, out, vectors):
        self.assertEqual(len(out["effects"]), len(vectors))
        docs = np.stack(vectors, axis=1)
        sd, limits, q = frequency_bootstrap(docs)
        self.assertAlmostEqual(q, out["critical"], places=9)
        for j, r in enumerate(out["effects"]):
            mean = float(docs[:, j].mean())
            self.assertAlmostEqual(r["mean"], mean)
            self.assertAlmostEqual(r["sd"], sd[j])
            self.assertAlmostEqual(mean, np.mean(list(r["domains"].values())))
            np.testing.assert_allclose(r["pointwise"], limits[:, j], atol=2e-14, rtol=0)
            np.testing.assert_allclose(r["simultaneous"], mean + np.array([-1, 1])*q*sd[j],
                                       atol=2e-13, rtol=0)

    def test_width_family_and_interactions(self):
        p = panel()
        out = histories(p)
        self.assertTrue(all(out["checks"].values()))
        vectors = []
        for x in p.values():
            a, b, c, d = (x[k] for k in ("C4_4", "C4_16", "C16_4", "C16_16"))
            vectors.extend(v.mean(1) for v in (a-b, c-d, b-d, x["N16"]-b, b-x["R16"], x["R4"]-x["R16"]))
        self.compare(out, vectors)
        self.assertEqual(len(out["losses"]), 16)
        self.assertAlmostEqual(out["losses"][0]["domains"]["QA"], p["F1"]["N4"][3::4].mean())
        self.assertAlmostEqual(out["losses"][0]["domains"]["Chinese"], p["F1"]["N4"][1::4].mean())
        gains = []
        for key, native in (("R4", "N4"), ("R16", "N16"), ("C4_4", "N4"), ("C16_16", "N16")):
            f1, f2 = (x[native] - x[key] for x in p.values())
            gains.append((f2-f1).mean(axis=1))
        _, intervals, _ = frequency_bootstrap(np.stack(gains, axis=1))
        self.assertEqual(len(out["interactions"]), 4)
        for j, row in enumerate(out["interactions"]):
            self.assertNotIn("simultaneous", row)
            np.testing.assert_allclose(row["pointwise"], intervals[:, j], atol=2e-14, rtol=0)
            self.assertAlmostEqual(row["mean"], gains[j].mean())

    def test_offer_family_includes_ineligible_tokens(self):
        views, refs = offered()
        out = offers(views, refs)
        self.assertTrue(all(out["checks"].values()))
        self.compare(out, [(ll[k] - ll["expected"]).mean(1)
                           for ll, _, _ in views.values() for k in ("original", "counts")])
        c = out["counts"][0]
        self.assertEqual((c["multi"], c["eligible"], c["native_accesses"], c["max_offers"]),
                         (320, 256, 6656, 2))
        self.assertEqual(c["ambiguous"]["expected"], 256)
        self.assertEqual(out["effects"][0]["hit_pp"], 100 / 256)
        self.assertEqual(out["effects"][0]["corrections"], 128)
        self.assertEqual(out["effects"][0]["regressions"], 64)
        ll = views["F2", 16][0]
        ll["expected"][:] = ll["counts"] - (ll["counts"] - ll["expected"]) / 10
        checks = offers(views, refs)["checks"]
        self.assertTrue(checks["F2_16K_offer_support"])
        self.assertFalse(checks["F2_16K_practical"])

    def test_constant_effects_are_descriptive(self):
        p = panel()
        for x in p.values():
            for j, arr in enumerate(x.values()):
                arr[:] = 32 - j * (1 + np.arange(64)[:, None] % 4)
        out = histories(p)
        self.assertIsNone(out["critical"])
        self.assertTrue(all(v["descriptive"] for v in out["effects"]))
        self.assertFalse(any(out["checks"].values()))
        views, refs = offered()
        views["F2", 16][0]["expected"][:, 1:5] = 2.7
        out = offers(views, refs)
        self.assertIsNotNone(out["critical"])
        self.assertGreater(out["effects"][-2]["mean"], .001)
        self.assertFalse(any(out["checks"].values()))

    def test_checks_distinguish_models_and_directions(self):
        p = panel()
        p["F2"]["C16_16"] -= .02
        p["F1"]["C4_4"] -= .2
        self.assertEqual(histories(p)["checks"],
                         dict(F1_longer_lookup=False, F2_longer_lookup=True, F2_useful_cost=False))
        p["F2"]["C16_16"] += .02
        p["F2"]["N16"] -= 1
        self.assertFalse(histories(p)["checks"]["F2_useful_cost"])

    def test_reject_missing_invalid_or_misaligned_inputs(self):
        p = panel()
        for bad in (np.ones((64, 255)), np.ones((64, 256), np.float32), np.full((64, 256), np.nan)):
            p["F1"]["C4_16"] = bad
            with self.assertRaises(ValueError):
                histories(p)
        with self.assertRaises(ValueError):
            histories({"F1": panel()["F1"]})
        views, refs = offered()
        ll, correct, c = refs["F1", 4]
        for entry in ((np.nextafter(ll, 5.), correct, c), (ll, ~correct, c),
                      (ll, correct, [dict(c[0], exact=65), dict(c[1], exact=63), *c[2:]]),
                      (ll, correct, [dict(c[0], ambiguous=1), *c[1:]])):
            with self.assertRaises(ValueError):
                offers(views, {**refs, ("F1", 4): entry})

    def test_aggregate_renderer(self):
        h = histories(panel())
        o = offers(*offered())
        md = render(*json.loads(json.dumps([h, o], allow_nan=False)))
        for token in ("C(4,16)", "N(16)", "R(16)", "F2 16K", "Ambiguous", "Pointwise", "Joint"):
            self.assertIn(token, md)
        self.assertNotIn("nan", md.lower())
