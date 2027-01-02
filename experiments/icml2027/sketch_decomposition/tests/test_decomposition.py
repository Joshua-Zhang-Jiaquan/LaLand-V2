"""Generated inputs only. The independent interval oracle uses document counts."""

import json
import unittest

import numpy as np

from sketch_decomposition import render, summarize


def fixture():
    row, col = np.indices((64, 256))
    key = (row + col) % 8
    changed = key % 4 < 2
    posts = key % 4 == 0
    group = (row + col) % 3
    m = dict(early=group == 0, recent=group == 1, unseen=group == 2, changed=changed,
             postings=posts, found_f=(key == 0) | (key == 3), found_r=(key == 4) | (key == 3))

    base = 3 + row / 128 + col / 512
    delta = (128 + row) / 512
    a = delta * posts
    w = (64 - row) / 1024
    p = delta * changed / 4
    loss = dict(L=base + 1, S=base + .5, FF=base, FR=base - w,
                RF=base - a, RR=base - w - 1.5 * a, PF=base + p, PR=base - w + p)
    loss.update(L4=loss["L"] + delta / 4, S4=loss["S"] + delta / 2, F4=base + w,
                R4=loss["RR"] + delta)
    hit = {name: key == 0 for name in loss}
    hit.update(RF=key == 4, RR=posts.copy(), R4=key == 2)
    return loss, hit, m


def oracle(docs):
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20_000, 13))
    for i in range(0, 20_000, 400):
        indices = (rng.integers(16, size=(400, 4, 16)) * 4
                   + np.arange(4)[None, :, None] + 64 * np.arange(400)[:, None, None])
        counts = np.bincount(indices.ravel(), minlength=400 * 64).reshape(400, 64)
        boot[i:i + 400] = counts @ docs / 64
    means, sd = docs.mean(axis=0), boot.std(axis=0, ddof=1)
    critical = np.quantile(np.max(np.abs(boot - means) / sd, axis=1), .95)
    return (critical, np.quantile(boot, [.025, .975], axis=0).T,
            np.stack((means - critical * sd, means + critical * sd), axis=1))


class TestDecomposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = summarize(*fixture())

    def test_all_thirteen_and_joint_band(self):
        x, _, m = fixture()
        f = x["F4"] - x["FF"]
        r = x["R4"] - x["RR"]
        cols = [x["FF"] - x["RF"], x["FR"] - x["RR"], x["PF"] - x["RF"],
                x["PR"] - x["RR"], x["FF"] - x["FR"], x["RF"] - x["RR"],
                x["L4"] - x["L"], x["S4"] - x["S"], f, r, r - f,
                np.where(m["early"], r, 0), np.where(m["early"], r - f, 0)]
        docs = np.stack(cols).mean(axis=2).T
        critical, point, simultaneous = oracle(docs)
        s = self.summary
        e = s["effects"]
        self.assertEqual([x["number"] for x in e], list(range(1, 14)))
        self.assertEqual(s["checks"], {"address": True, "distant_lookup": True})
        self.assertAlmostEqual(s["critical"], critical, places=12)
        np.testing.assert_allclose([x["pointwise"] for x in e], point, atol=1e-14)
        np.testing.assert_allclose([x["simultaneous"] for x in e], simultaneous, atol=1e-14)
        np.testing.assert_array_equal([x["mean"] for x in e], docs.mean(axis=0))
        for i, domain in enumerate(("English", "Chinese", "math", "QA")):
            np.testing.assert_array_equal([x["domains"][domain] for x in e], docs[i::4].mean(0))

    def test_shapley_and_zero_fill(self):
        s, e = self.summary, self.summary["effects"]
        split = s["shapley"]
        self.assertEqual(split["address"]["mean"], (e[0]["mean"] + e[1]["mean"]) / 2)
        self.assertEqual(split["weights"]["mean"], (e[4]["mean"] + e[5]["mean"]) / 2)
        self.assertEqual(split["total"]["mean"], split["address"]["mean"] + split["weights"]["mean"])
        self.assertEqual(split["total"]["mean"], s["readers"]["FF"]["nll"] - s["readers"]["RR"]["nll"])
        early = s["diagnostics"][3]["groups"]["early"]
        self.assertAlmostEqual(e[11]["mean"], early["gain"] * early["targets"] / s["targets"])
        self.assertNotEqual(e[11]["mean"], early["gain"])

    def test_groups_and_paired_hits(self):
        s, (loss, hit, masks) = self.summary, fixture()
        self.assertEqual([(p["reader"], p["control"]) for p in s["diagnostics"]],
                         [("RF", "FF"), ("RR", "FR"), ("RR", "FF"), ("RR", "R4")])
        groups = s["diagnostics"][0]["groups"]
        self.assertEqual(set(groups), {"all", "early", "recent", "unseen", "changed",
                                       "postings", "f_only", "r_only"})
        self.assertEqual(groups["f_only"]["regressions"], 2048)
        self.assertEqual(groups["r_only"]["wins"], 2048)
        self.assertEqual(groups["all"]["hit_change_pp"], 0)
        self.assertEqual(groups["postings"]["domains"]["QA"]["wins"], 512)
        for pair in s["diagnostics"]:
            a, b = pair["reader"], pair["control"]
            for k, group in pair["groups"].items():
                self.assertEqual(group["targets"], s["coverage"][k]["targets"])
                self.assertEqual(group["hits"] - group["control_hits"],
                                 group["wins"] - group["regressions"])
                if k in masks:
                    mask = masks[k]
                    self.assertEqual(group["gain"], (loss[b][mask] - loss[a][mask]).mean())
                    self.assertEqual(group["hits"], hit[a][mask].sum())
                    self.assertEqual(group["control_hits"], hit[b][mask].sum())
        self.assertEqual(s["readers"]["RF"]["domains"]["Chinese"]["hit_rate"], .125)

    def test_placebo_and_early_can_each_veto(self):
        loss, hit, m = fixture()
        loss["PF"] = loss["RF"] - m["changed"] * loss["FF"] / 16
        loss["R4"][m["early"]] = loss["RR"][m["early"]] - .125
        s = summarize(loss, hit, m)
        self.assertEqual(s["checks"], {"address": False, "distant_lookup": False})
        for i in (0, 1, 3, 9):
            self.assertGreater(s["effects"][i]["simultaneous"][0], 0)
        self.assertLess(s["effects"][2]["simultaneous"][1], 0)
        self.assertLess(s["effects"][11]["simultaneous"][1], 0)

    def test_no_variation_and_empty_groups(self):
        loss, hit, m = fixture()
        for x in m.values():
            x.fill(False)
        m["early"].fill(True)
        for x in loss.values():
            x.fill(1.)
        loss["R4"].fill(2.)
        for x in hit.values():
            x.fill(False)
        s = summarize(loss, hit, m)
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        self.assertTrue(all(e["descriptive"] for e in s["effects"]))
        self.assertEqual(s["effects"][9]["simultaneous"][0], 1.)
        self.assertEqual(s["effects"][11]["mean"], 1.)
        empty = s["diagnostics"][0]["groups"]["recent"]
        self.assertEqual(empty["targets"], 0)
        self.assertIsNone(empty["gain"])
        self.assertIsNone(empty["hit_rate"])
        self.assertIn("—", render(s))

    def test_invariant_violations(self):
        for key in ("early", "recent", "unseen", "changed", "postings", "found_f", "found_r"):
            loss, hit, m = fixture()
            pos = (0, 0) if key == "changed" else (0, 2)
            m[key][pos] ^= True
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(loss, hit, m)
        for addr, col in (("F", 1), ("R", 1), ("P", 2)):
            for coeff in "FR":
                for i in (0, 1):
                    args = fixture()
                    x = args[i][addr + coeff]
                    x[0, col] = not x[0, col] if i else np.nextafter(x[0, col], np.inf)
                    with self.subTest(addr=addr, coeff=coeff, panel=i), self.assertRaises(ValueError):
                        summarize(*args)

    def test_schema(self):
        for i, key in enumerate(("S4", "L", "unseen")):
            for change in (lambda a: a[:, 1:], lambda a: a.astype(np.float32),
                           lambda a: np.ma.array(a), lambda a: a.tolist()):
                args = fixture()
                args[i][key] = change(args[i][key])
                with self.assertRaises(ValueError):
                    summarize(*args)
            args = fixture()
            args[i]["unknown"] = args[i].pop(key)
            with self.assertRaises(ValueError):
                summarize(*args)
        for v in (-.01, np.nan, np.inf):
            args = fixture()
            args[0]["S"][0, 0] = v
            with self.assertRaises(ValueError):
                summarize(*args)

    def test_json_markdown_and_input_immutability(self):
        args = fixture()
        for panel in args:
            for x in panel.values():
                x.setflags(write=False)
        s = summarize(*args)
        self.assertEqual(s, self.summary)
        recovered = json.loads(json.dumps(s, allow_nan=False, sort_keys=True))
        md = render(recovered)
        self.assertEqual(md, render(s))
        for text in ("FF-RF", "PR-RR", "× early", "20,000", "Regressions", "QA diagnostics"):
            self.assertIn(text, md)
        self.assertEqual(md.count("<details>"), 4)
        self.assertEqual(md.count("</details>"), 4)
        self.assertNotIn("None", md)


if __name__ == "__main__":
    unittest.main()
