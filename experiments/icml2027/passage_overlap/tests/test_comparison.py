"""Generated paired histories and negative controls for the fixed retrieval comparison."""

from copy import deepcopy
from math import exp, log
from unittest import TestCase

import numpy as np

from history_profile import GROUPS
from passage_overlap import BASES, EDIT, MIXES, header, report, score, verify


def anchors():
    return {a: np.full(256, log(1024. + i)) for i, a in enumerate(BASES)}


def synthetic():
    results = []
    for i in range(64):
        costs = {}
        for j, a in enumerate(BASES):
            base = np.full(256, 4. + .1 * j)
            c = {"base": base}
            for k, m in enumerate(MIXES):
                # A shared signal that changes by domain and history.
                change = .010 / (j + 1.) + .000003 * i if k == 0 else .000002 * (i + k)
                c[m] = base - change
            c["stop"] = c["select"] + .00001*i
            costs[a] = c
        work = dict(votes=4096, reads=256, blocks=1024, occupied=256, changed=256, atoms=256,
                    pool=25, bag=30, edits=7 if i == 0 else 0, prefixes=479 if i == 0 else 0,
                    stops={b: dict(reads=128, blocks=512) for b in BASES})
        test = {a + "/" + k: dict(peak=.1, reads=256, maximum=1e-14)
                for a in BASES for k in MIXES}
        results.append((costs, work, test))
    return results, (np.arange(64 * 256, dtype=np.uint8).reshape(64, 256) % 4)


class Indicators(TestCase):
    def test_stops_and_misses(self):
        x = (np.arange(16384, dtype=np.uint32) % 128)
        x[:12288].reshape(-1, 256)[:, 128:] = 172
        losses = anchors()
        costs, work, error = score.evaluate(x, losses, edits=True)
        self.assertEqual(work["edits"], len(EDIT))
        self.assertEqual(work["prefixes"], 479)
        self.assertEqual(work["changed"], 0)
        self.assertEqual(work["bag"], 129)
        self.assertEqual(work["pool"], 1)
        # Independent product when every posterior update is a miss.
        ratio = np.mean([(1-r)**41 for r in (0., 1/128, 1/32, 1/8)])
        for a in BASES:
            z = costs[a]
            self.assertEqual(work["stops"][a], {"reads": 41, "blocks": 164})
            self.assertLess(error[a+"/stop"]["maximum"], 1.e-10)
            self.assertAlmostEqual((z["stop"] - z["base"]).sum(), -log(ratio))
            np.testing.assert_array_equal(z["stop"][41:], losses[a][41:])
            for name in ("pool", "rotate"):
                np.testing.assert_array_equal(z[name], z["select"])
            self.assertTrue((z["bag"] < z["select"]).all())

    def test_empty_selected_and_active_counts(self):
        x = np.full(16384, 13, np.uint32)
        x[:12288].reshape(-1, 256)[:, :128] = 14
        result, w, _ = score.evaluate(x, anchors())
        self.assertEqual(w["blocks"], 0)
        for c in result.values():
            for k in ("select", "rotate", "stop"):
                np.testing.assert_array_equal(c[k], c["base"])
            # The first accepted word has probability 1 under pool, 1/2 under bag.
            r = (1/128 + 1/32 + 1/8) / 4.
            for k, p in (("pool", 1.), ("bag", .5)):
                self.assertAlmostEqual(exp(-c[k][0]), (1.-r)*exp(-c["base"][0]) + r*p)

    def test_rotation_breaks_locality(self):
        x = np.full(16384, 10, np.uint32)
        blocks = x[:12288].reshape(48, 256)
        blocks[:24] = 22
        x[16128:] = 10
        results, work, _ = score.evaluate(x, anchors())
        self.assertEqual(work["changed"], 256)
        for costs in results.values():
            self.assertTrue((costs["select"] < costs["rotate"]).all())

    def test_bad_input(self):
        x = np.zeros(16384, np.uint32)
        with self.assertRaises(ValueError):
            score.evaluate(x[:4096], anchors())
        alt = anchors()
        alt["RL"][0] = np.nan
        with self.assertRaises(ValueError):
            score.evaluate(x, alt)
        x[33] = 248070
        with self.assertRaises(ValueError):
            score.evaluate(x, anchors())

    def test_reduction(self):
        rows, groups = synthetic()
        r = report.summarize(rows, groups)
        self.assertEqual(r["documents"], 64)
        self.assertEqual(len(r["effects"]), 17)
        self.assertTrue(r["decisions"]["RL"]["stopped"])
        self.assertIn("RL", report.render(r))
        self.assertAlmostEqual(r["effects"][-2]["mean"], .005)
        self.assertAlmostEqual(r["effects"][-1]["mean"], .005/3)
        self.assertLess(r["count_error"], 1e-9)
        self.assertTrue(all(r["groups"]["RL"][k]["targets"] == 4096 for k in GROUPS))
        altered = deepcopy(r)
        altered["decisions"]["RL"]["selection"] = False
        with self.assertRaises(ValueError):
            report.validate(altered)
        altered = deepcopy(r)
        altered["effects"][16]["simultaneous"][0] += .0001
        with self.assertRaises(ValueError):
            report.validate(altered)

    def test_no_transfer_from_other_histories(self):
        x, g = synthetic()
        s = report.summarize(x, g)
        h = header()
        receipt = dict(records=64, replayed=64, receipts="0"*64, panel_digest=h["panel_digest"],
                       linked_targets=h["linked_targets"])
        with self.assertRaisesRegex(ValueError, "different frozen forecast"):
            verify.validate(dict(source=h, witness=receipt, comparison=s))

    def test_constant_and_insufficient_controls(self):
        rows, groups = synthetic()
        for costs, _, _ in rows:
            for k in BASES:
                costs[k]["pool"] = costs[k]["select"].copy()
        s = report.summarize(rows, groups)
        for k in BASES:
            self.assertFalse(s["decisions"][k]["selection"])
            self.assertFalse(s["decisions"][k]["stopped"])
        self.assertTrue(s["effects"][2]["descriptive"])
        self.assertEqual(s["effects"][2]["sd"], 0.)
