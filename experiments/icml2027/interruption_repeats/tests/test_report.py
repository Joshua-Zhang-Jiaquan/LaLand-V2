"""Check the post-hoc aggregates on generated token differences only."""

from copy import deepcopy
import json
from math import fsum
from statistics import median
from unittest import TestCase

import numpy as np

from interrupted import report as prior
from interruption_repeats import report as r

PATHS = ("recent", "removed", "exchange", "rotate", "pooled", "fixed", "alone")
LABELS = (0, 1, 2, 5, 17, 32)
DOMAINS = ("english", "chinese", "math", "qa")


def fixture():
    rng = np.random.default_rng(88)
    splits = tuple(int(k) for _ in DOMAINS for k in rng.permutation([0, 1] * 15))
    x = rng.integers(-80, 81, size=(240, 7, 256))/4096
    x += np.repeat([-.03, .01, .02, .04], 60)[:, None, None]
    x[::2] += .25
    x[1::2] -= .25
    labels = np.zeros((240, 256), dtype=np.uint8)
    labels[:, 1] = 1
    labels[::2, 4:7] = 2
    labels[1::2, 15:23] = 5
    labels[:, 48:69] = 17
    for i, split in enumerate(splits):
        if i % 30 < (1, 3, 8, 11)[i//30] + split:
            labels[2*i + i%2, 110:150] = 32
            if i % 4 == 0:
                labels[2*i + 1-i%2, 180:215] = 32
    x.setflags(write=False)
    labels.setflags(write=False)
    return x, labels, splits


class Repeats(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.labels, cls.splits = fixture()
        cls.s = r.summarize(cls.x, cls.labels, cls.splits)

    def test_independent_counts_means_and_pair_summary(self):
        self.assertEqual((r.PATHS, r.LABELS), (PATHS, LABELS))
        for i, part in enumerate([*self.s["splits"], self.s]):
            ids = [k for k in range(120) if i == 2 or self.splits[k] == i]
            hist = [j for k in ids for j in (2*k, 2*k+1)]
            clean = [k for k in ids if self.labels[2*k:2*k+2].max() < 32]
            groups = [[k for k in clean if k//30 == d] for d in range(4)]
            self.assertEqual(part["overlap_histories"], sum(32 in self.labels[j] for j in hist))
            self.assertEqual(part["overlap_pairs"], len(ids) - len(clean))
            self.assertEqual(part["retained"], dict(zip(DOMAINS, map(len, groups), strict=True)))
            self.assertTrue(all(part["retained"].values()))
            tags = self.labels[hist].ravel()
            self.assertEqual(part["counts"], [sum(tags == k) for k in LABELS])
            for j, path in enumerate(PATHS):
                e = part["effects"][path]
                values = self.x[hist, j].ravel()
                self.assertAlmostEqual(e["mean"], fsum(values)/len(values), places=14)
                for label, b in zip(LABELS, e["bins"], strict=True):
                    v = values[tags == label]
                    self.assertAlmostEqual(b["mean"], fsum(v)/len(v), places=14)
                    self.assertAlmostEqual(b["contribution"], fsum(v)/len(values), places=14)
                self.assertAlmostEqual(sum(b["contribution"] for b in e["bins"]), e["mean"])
                pairs = {k: fsum(self.x[2*k:2*k+2, j].ravel())/512 for k in ids}
                positives = sorted(v for v in pairs.values() if v > 1.e-12)
                bad = sum(v < -1.e-12 for v in pairs.values())
                self.assertEqual((e["better"], e["worse"], e["ties"]),
                                 (len(positives), bad, len(ids) - len(positives) - bad))
                self.assertAlmostEqual(e["median"], median(pairs.values()), places=14)
                self.assertAlmostEqual(e["top3"], fsum(positives[-3:])/len(ids), places=14)
                by_domain = [fsum(pairs[k] for k in block)/len(block) for block in groups]
                for d, v in zip(DOMAINS, by_domain, strict=True):
                    self.assertAlmostEqual(e["remaining_by_domain"][d], v, places=14)
                self.assertAlmostEqual(e["equal_domain"], fsum(by_domain)/4, places=14)
                self.assertAlmostEqual(e["remaining"], fsum(pairs[k] for k in clean)/len(clean),
                                       places=14)
                self.assertNotAlmostEqual(e["remaining"], e["equal_domain"])

    def test_prior_means_and_signs(self):
        scores = np.full((240, len(prior.LEVELS)), 3.)
        for j, name in enumerate(PATHS):
            scores[:, prior.LEVELS.index(name)] += self.x[:, j].mean(1)
        old = prior.summarize(scores, self.splits, (False,)*120)
        for a, b in zip([old, *old["splits"]], [self.s, *self.s["splits"]], strict=True):
            for name in PATHS:
                x, y = a["effects"][name], b["effects"][name]
                self.assertAlmostEqual(x["mean"], y["mean"], places=13)
                for d in DOMAINS:
                    self.assertAlmostEqual(x["by_domain"][d], y["by_domain"][d], places=13)
                for key in ("better", "ties", "worse"):
                    self.assertEqual(x[key], y[key])

    def test_ties_empty_bins_and_zero_net_gain(self):
        x = np.zeros_like(self.x)
        x[:10, 0] = np.repeat([.5, 1., .75, .25, -2.5], 2)[:, None]
        x[:, 1, 0] = np.tile([1., 1., -1., -1.], 60) * (256*1.e-12)
        x[:2, 2] = .125
        x[:, 3] = -.25
        s = r.summarize(x, np.zeros_like(self.labels), self.splits)
        self.assertEqual(s["counts"], [61440, 0, 0, 0, 0, 0])
        e = s["effects"]
        self.assertEqual(e["recent"]["mean"], 0.)
        self.assertEqual(e["recent"]["top3"], 2.25/120)
        self.assertEqual(e["removed"]["ties"], 120)
        self.assertEqual(e["removed"]["top3"], 0.)
        self.assertEqual(e["exchange"]["top3"], .125/120)
        self.assertEqual(e["rotate"]["top3"], 0.)
        for part in (s, *s["splits"]):
            for row in part["effects"].values():
                self.assertEqual(row["bins"][1:], [dict(mean=None, contribution=0.)]*5)
                self.assertAlmostEqual(row["remaining"], row["mean"])
                self.assertAlmostEqual(row["equal_domain"], row["mean"])
        self.assertIn("—", r.render(s))

    def test_missing_domain_and_no_survivors(self):
        labels = np.zeros_like(self.labels)
        labels[1:60:2, -32:] = 32
        s = r.summarize(self.x, labels, self.splits)
        self.assertEqual((s["overlap_histories"], s["overlap_pairs"]), (30, 30))
        for part in (s, *s["splits"]):
            self.assertEqual(part["retained"]["english"], 0)
            for row in part["effects"].values():
                self.assertIsNone(row["remaining_by_domain"]["english"])
                self.assertIsNone(row["equal_domain"])
                self.assertIsNotNone(row["remaining"])
        labels[::2, -32:] = 32
        s = r.summarize(self.x, labels, self.splits)
        self.assertEqual((s["overlap_histories"], s["overlap_pairs"]), (150, 120))
        for part in (s, *s["splits"]):
            for row in part["effects"].values():
                self.assertIsNone(row["remaining"])
                self.assertIsNone(row["equal_domain"])
                self.assertEqual(row["remaining_by_domain"], dict.fromkeys(DOMAINS))

    def test_one_split_loses_a_domain(self):
        labels = np.zeros_like(self.labels)
        for k in range(30):
            if self.splits[k] == 1:
                labels[2*k, 32:64] = 32
        s = r.summarize(self.x, labels, self.splits)
        a, b = s["splits"]
        self.assertEqual((a["counts"][-1], b["counts"][-1]), (0, 15*32))
        for name, row in s["effects"].items():
            self.assertIsNone(b["effects"][name]["equal_domain"])
            self.assertIsNotNone(row["equal_domain"])
            self.assertEqual(row["remaining_by_domain"]["english"],
                             a["effects"][name]["by_domain"]["english"])
        flipped = r.summarize(self.x, labels, tuple(1-k for k in self.splits))
        s["splits"].reverse()
        for i, part in enumerate(s["splits"]):
            part["split"] = i
        self.assertEqual(flipped, s)

    def test_reject_invalid_inputs(self):
        for x in (self.x[:, :6], self.x[:, :, :255], self.x[:239], self.x.astype(np.float32),
                  np.ma.array(self.x), None):
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.splits)
        for bad in (np.inf, np.nan, -np.inf):
            x = self.x.copy()
            x[-1, -1, -1] = bad
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.splits)
        for labels in (self.labels.T, self.labels[:-1], self.labels.astype(np.int64),
                       np.ma.array(self.labels), self.labels.tolist()):
            with self.assertRaises(ValueError):
                r.summarize(self.x, labels, self.splits)
        for bad in (3, 16, 31, 33, 255):
            labels = self.labels.copy()
            labels[0, 0] = bad
            with self.assertRaises(ValueError):
                r.summarize(self.x, labels, self.splits)
        for splits in ((0,)*60 + (1,)*60, self.splits[:-1], list(self.splits), (False, 1)*60,
                       (np.int64(0), 1)*60, (2, -1)*60):
            with self.assertRaises(ValueError):
                r.summarize(self.x, self.labels, splits)

    def test_reject_tampering(self):
        pooled = ("effects", "recent")
        p = ("splits", 0)
        row = p + ("effects", "alone")
        for path, value in (
            (("ids",), []), (("decisions",), {}), (("splits",), self.s["splits"][1:]),
            (("overlap_pairs",), 55), (("overlap_histories",), 0), (("counts", 1), True),
            (pooled + ("bins", 0, "contribution"), .6), (pooled + ("median",), 10.),
            (pooled + ("top3",), 1.), (pooled + ("ties",), 1), (pooled + ("band",), []),
            (p + ("split",), False), (p + ("split",), 1), (p + ("retained", "math"), 16),
            (row + ("bins", 1, "mean"), None), (row + ("bins", 1, "contribution"), None),
            (row + ("by_domain", "qa"), 1.), (row + ("remaining",), float("inf")),
            (row + ("remaining_by_domain", "english"), .7), (row + ("equal_domain",), None),
            (row + ("top3",), -.01), (row + ("better",), 61), (row + ("worse",), 0),
        ):
            with self.subTest(path=path, value=value):
                s = deepcopy(self.s)
                target = s
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    r.render(s)
        s = r.summarize(self.x, np.zeros_like(self.labels), self.splits)
        s["effects"]["recent"]["bins"][-1]["mean"] = 0.
        with self.assertRaises(ValueError):
            r.validate(s)

    def test_case_free_round_trip_and_rendered_tables(self):
        s = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIs(r.validate(s), s)
        text = r.render(s)
        self.assertEqual(text, r.render(self.s))
        self.assertTrue(text.endswith("\n"))
        self.assertIn("post-hoc", text)
        self.assertNotIn("interval", text)
        self.assertEqual(text.count("### Contribution to overall gain"), 3)
        for i, part in enumerate([*s["splits"], s]):
            expected = {"effects", "overlap_histories", "overlap_pairs", "retained", "counts",
                        "split" if i < 2 else "splits"}
            self.assertEqual(set(part), expected)
            title = f"## Split {i}" if i < 2 else "## All 240 histories"
            section = text.split(title + "\n")[1].split("\n## ")[0]
            counts = [f"{n:,}" for n in part["counts"]]
            self.assertIn("| Targets | " + " | ".join(counts) + " |", section)
            for name in PATHS:
                row = part["effects"][name]
                for field in ("mean", "contribution"):
                    values = [f"{b[field]:+.7f}" for b in row["bins"]]
                    self.assertIn("| " + " | ".join([name, *values]) + " |", section)
                signs = f'{row["better"]} / {row["ties"]} / {row["worse"]}'
                cells = [name, f'{row["mean"]:+.7f}', f'{row["median"]:+.7f}', signs,
                         f'{row["top3"]:+.7f}', f'{row["remaining"]:+.7f}',
                         f'{row["equal_domain"]:+.7f}']
                self.assertIn("| " + " | ".join(cells) + " |", section)
