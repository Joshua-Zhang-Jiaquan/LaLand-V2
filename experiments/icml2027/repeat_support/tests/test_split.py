"""Generated target-level checks of the repeat partition and pooled transitions."""

from copy import deepcopy
import json
import unittest

import numpy as np

from repeat_support import BUCKETS, DOMAINS, READERS, render, summarize

KEYS = ("L", "S", "F", "R", "X")
SHAPE = (64, 256)


def empty():
    def arrays(dtype):
        return {k: np.zeros(SHAPE, dtype=dtype) for k in KEYS}

    return arrays(float), arrays(bool), arrays(bool), np.zeros(SHAPE, bool)


def generated():
    rng = np.random.default_rng(841)
    domain = np.arange(64)[:, None] % 4
    repeated = rng.random(SHAPE) < (0.15 + 0.2 * domain)
    listed = {k: rng.random(SHAPE) < 0.1 * (i + 1) for i, k in enumerate(KEYS)}
    listed["X"] &= repeated
    hits = {k: rng.random(SHAPE) < (0.1 + 0.03 * i + 0.1 * domain) for i, k in enumerate(KEYS)}
    losses = {k: rng.exponential(0.2 + i, size=SHAPE) + domain for i, k in enumerate(KEYS)}
    return losses, hits, listed, repeated


class SplitTest(unittest.TestCase):
    def test_every_cell_against_direct_indexing(self):
        self.assertEqual(READERS, KEYS[:4])
        self.assertEqual(DOMAINS, ("English", "Chinese", "math", "QA"))
        self.assertEqual(
            BUCKETS,
            ("both", "sketch_only", "context_only", "neither", "repeated", "unseen", "total"),
        )
        loss, hit, listed, repeated = generated()
        for x in (*loss.values(), *hit.values(), *listed.values(), repeated):
            x.flags.writeable = False
        s = summarize(loss, hit, listed, repeated)
        self.assertEqual(s, json.loads(json.dumps(s, sort_keys=True, allow_nan=False)))
        self.assertEqual(s["targets"], 16384)
        for i in range(5):
            table = s["pooled"] if i == 4 else s["domains"][DOMAINS[i]]
            active = np.ones(SHAPE, bool)
            if i < 4:
                active[np.arange(64) % 4 != i, :] = False
            n = int(active.sum())
            for reader in READERS:
                # Independent binary category codes, with a fifth code for unseen.
                codes = np.where(repeated, 2 * listed[reader] + listed["X"], 4)
                for bucket, k in zip(BUCKETS, (3, 2, 1, 0, None, 4, None), strict=True):
                    if bucket == "total":
                        idx = active
                    elif bucket == "repeated":
                        idx = active & (codes != 4)
                    else:
                        idx = active & (codes == k)
                    row = table[reader][bucket]
                    count = int(idx.sum())
                    self.assertEqual(row["count"], count)
                    for name, key in (("sketch", reader), ("context", "X")):
                        self.assertEqual(row[name + "_listed"], int(listed[key][idx].sum()))
                        self.assertEqual(row[name + "_hits"], int(hit[key][idx].sum()))
                        if count:
                            self.assertAlmostEqual(
                                row[name + "_nll"], loss[key][idx].mean(), delta=1e-12
                            )
                        else:
                            self.assertIsNone(row[name + "_nll"])
                    gap = (loss[reader][idx].sum() - loss["X"][idx].sum()) / n
                    self.assertAlmostEqual(row["loss_contribution"], gap, delta=1e-12)
                    change = hit["X"][idx].astype(int) - hit[reader][idx].astype(int)
                    self.assertEqual(row["fixed"], int((change == 1).sum()))
                    self.assertEqual(row["regressed"], int((change == -1).sum()))
                    self.assertEqual(row["net_contribution"], change.sum() / n)

    def test_support_is_separate_from_greedy_correctness(self):
        loss, hit, listed, repeated = empty()
        repeated[0, :4] = True
        listed["L"][0, [0, 1, 4]] = True
        listed["X"][0, [0, 2]] = True
        loss["L"][0, :4] = [2.0, 5.0, 3.0, 0.0]
        loss["X"][0, :4] = [1.0, 2.0, 4.0, 0.0]
        hit["L"][0, [1, 2]] = True
        hit["X"][0, [0, 2, 5]] = True
        s = summarize(loss, hit, listed, repeated)
        rows = s["pooled"]["L"]
        for bucket, delta in zip(BUCKETS[:4], (1, 3, -1, 0), strict=True):
            self.assertEqual(rows[bucket]["count"], 1)
            self.assertEqual(rows[bucket]["loss_contribution"], delta / 16384)
            self.assertEqual(
                s["domains"]["English"]["L"][bucket]["loss_contribution"], delta / 4096
            )
        self.assertEqual(rows["both"]["fixed"], 1)
        self.assertEqual(rows["sketch_only"]["regressed"], 1)
        self.assertEqual(rows["repeated"]["net_contribution"], 0.0)
        self.assertEqual(rows["unseen"]["context_listed"], 0)
        self.assertEqual(rows["unseen"]["sketch_listed"], 1)
        self.assertEqual(rows["unseen"]["fixed"], 1)
        self.assertEqual(rows["total"]["net_contribution"], 1 / 16384)
        self.assertEqual(rows["total"]["loss_contribution"], 3 / 16384)

    def test_empty_groups_and_render(self):
        loss, hit, listed, repeated = empty()
        for value, missing in ((False, "repeated"), (True, "unseen")):
            repeated.fill(value)
            s = summarize(loss, hit, listed, repeated)
            row = s["pooled"]["F"][missing]
            self.assertIsNone(row["sketch_nll"])
            self.assertIsNone(row["context_nll"])
            self.assertEqual(row["loss_contribution"], 0.0)
            self.assertEqual(row["net_contribution"], 0.0)
            self.assertEqual(row["count"], 0)
            text = render(json.loads(json.dumps(s, sort_keys=True)))
            self.assertEqual(text, render(s))
            self.assertIn("—", text)
            self.assertNotIn("None", text)
            self.assertEqual(text.count("| R | "), 7)
            self.assertNotIn("English", text)

    def test_invalid_inputs(self):
        loss, hit, listed, repeated = empty()
        for i in (0, 1, 2):
            for bad in ({**[loss, hit, listed][i], "other": repeated}, {}, None):
                inputs = [loss, hit, listed, repeated]
                inputs[i] = bad
                with self.assertRaises(ValueError):
                    summarize(*inputs)
        for i, bad in (
            (0, loss["S"].astype(np.float32)),
            (1, repeated.T),
            (2, repeated.astype(np.int8)),
            (0, np.ma.array(loss["S"])),
        ):
            data = list(empty())
            data[i]["S"] = bad
            with self.assertRaises(ValueError):
                summarize(*data)
        for value in (-1e-30, float("inf"), float("nan")):
            loss["F"][6, 4] = value
            with self.assertRaises(ValueError):
                summarize(loss, hit, listed, repeated)
        loss["F"][6, 4] = 0.0
        with self.assertRaises(ValueError):
            summarize(loss, hit, listed, repeated.astype(int))
        listed["X"][0, 0] = True
        with self.assertRaises(ValueError):
            summarize(loss, hit, listed, repeated)

    def test_render_rejects_broken_reconciliations(self):
        source = summarize(*generated())
        for field in (
            "sketch_hits",
            "context_listed",
            "fixed",
            "regressed",
            "count",
            "loss_contribution",
            "net_contribution",
            "context_nll",
        ):
            s = deepcopy(source)
            s["domains"]["Chinese"]["S"]["repeated"][field] += 1
            with self.assertRaises(ValueError):
                render(s)
        # One entire domain is internally consistent but no longer matches the pool.
        source["domains"]["QA"] = source["domains"]["English"]
        with self.assertRaises(ValueError):
            render(source)


if __name__ == "__main__":
    unittest.main()
