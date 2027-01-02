"""Compare macro estimates to the original historical layouts on fabricated terms."""
from math import log
from unittest import TestCase

import numpy as np

from backoff_shared import ARMS, READERS, header, analysis as a
from shared_overlay import paired


def fixture():
    meta = [dict(domain=k, nbytes=n//4 + (i < n%4) + (i-1)*110 - 55)
            for k,n in paired.BYTES.items() for i in range(4)]
    coverage = dict(candidates=96, ties_kept=80, active=64, correct=32, inactive=4032)
    old = dict(panel="synthetic", readers={})
    losses = {}
    for j, name in enumerate(READERS):
        x = np.zeros((16,5,256))
        base = np.arange(16)/20 + 3 - j/10
        x[:] = base[:,None,None]
        x[:,1:,0:4] -= .3
        x[:,2:,0:4] -= .1
        # Gains for F1 and F2, losses for H1, no change H2, mixed for reference.
        v = [.002, .001, -.001, 0., .001][j] * (np.arange(16)%4+1)
        if name == "Qwen":
            v[1::2] *= -1.
        x[:,4,4:14] -= v[:,None]
        x[:,3,4:14] -= v[:,None] * .9
        losses[name] = x

    for arm in ARMS:
        raw = {}
        for key in paired.READERS:
            x = losses["Qwen" if key == "Qwen" else arm]
            raw[key] = {r: x[:,0 if r == "base" else 1].copy() for r in paired.RULES}
        anchor = paired.summarize(meta, raw)
        old["qwen"] = anchor["scores"]["Qwen"]
        old["readers"][arm] = dict(native=anchor["scores"]["F2"], gap=anchor["gaps"],
                                   audit=dict(coverage=coverage))
    counts = dict(four_votes=96, four_kept=80, four_active=64, four_correct=32, covered=160)
    for j in range(1,4):
        counts.update({f"active_{j}": 320//j, f"votes_{j}": 416//j, f"correct_{j}": 160//j})
    return meta, losses, dict.fromkeys(READERS, 0.), counts, old


def sample():
    args = fixture()
    old = args[-1]
    return dict(**header(old), **a.summarize(*args)), old


class Analysis(TestCase):
    def test_bands_and_omissions(self):
        obj, old = sample()
        self.assertEqual(obj["decision"]["positive"], ["F1","F2"])
        self.assertEqual(obj["decision"]["negative"], ["H1"])
        self.assertEqual(obj["decision"]["unresolved"], ["H2","Qwen"])
        self.assertEqual(obj["gaps"]["base"], old["readers"]["F2"]["gap"]["base"])
        self.assertLess(obj["readers"]["H1"]["audit"]["worst_prefix"], log(2))
        self.assertGreater(obj["radius"], 0.)
        self.assertEqual(obj["readers"]["F2"]["gain"]["positive"], 16)
        for key in READERS:
            cell = obj["readers"][key]["gain"]
            self.assertAlmostEqual(cell["band95"][1]-cell["mean"], obj["radius"])
            self.assertEqual(cell["leave_one_out"]["positive"] +
                             cell["leave_one_out"]["negative"] + cell["leave_one_out"]["ties"], 16)

    def test_unbalanced_bytes_paired_draws(self):
        meta, losses, *_ = fixture()
        rates = a.estimates(meta, losses)
        rng = np.random.default_rng(42)
        idx = np.arange(0,16,4)[:,None] + rng.integers(4,size=(4,4))
        x = losses["F1"]
        z = sum(sum(x[i,4].sum() for i in draw) / sum(meta[i]["nbytes"] for i in draw)
                for draw in idx) / (4*log(2))
        self.assertAlmostEqual(z, rates["F1"]["adaptive"][-10000])
        meta[0]["nbytes"] += 1
        with self.assertRaises(ValueError):
            a.estimates(meta, losses)

    def test_parent_change_and_prefix_violation(self):
        meta, losses, errors, counts, old = fixture()
        with self.assertRaises(ValueError):
            a.summarize(meta, losses, errors, dict(counts,four_votes=99), old)
        with self.assertRaises(ValueError):
            a.summarize(meta, losses, dict(errors,H2=1.), counts, old)
        losses["F1"][0,4,5] += 1.
        with self.assertRaises(ValueError):
            a.summarize(meta, losses, errors, counts, old)
