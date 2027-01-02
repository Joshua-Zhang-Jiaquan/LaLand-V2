"""Generated histories and independent checks on selective archive lookup."""

from copy import deepcopy
import json
from math import nextafter
from unittest import TestCase

import numpy as np

from rate_archive import report as rate
from sparse_keys import report as r

NAMES = tuple("RL RA R16 Q C2 M H S C P Stride Recent Rotate Cascade".split())
ORDER = tuple(tuple(k.split("-")) for k in (
    "C-S P-S H-S Stride-S Recent-S Rotate-S S-M S-Q S-RA RL-S C2-S S-R16 Cascade-S "
    "M-Q H-Q C-P P-M Stride-Cascade").split())
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")
GATES = ("increment", "allocation", "selection", "retain", "address")


def generated():
    rng = np.random.default_rng(784)
    i, j = np.indices((64, 256))
    base = 2. + i / 512 + j / 4096
    offsets = (27, -3, -5, -4, 14, -1, 6, 0, 10, 7, 8, 6, 4, 2)
    loss, hit = {}, {}
    for name, offset in zip(NAMES, offsets, strict=True):
        x = base + offset / 512 + rng.integers(-12, 13, (64, 1)) / 4096
        x[0] = base[0]  # Include a tied history in every comparison.
        loss[name] = x
        hit[name] = rng.random(base.shape) < .42
    groups = rng.integers(4, size=base.shape, dtype=np.uint8)
    for arr in (*loss.values(), *hit.values(), groups):
        arr.setflags(write=False)
    return loss, hit, groups


def replay(docs):
    """Use a frequency matrix per draw, with each domain in a separate block."""
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20000, 18))
    by_domain = docs.reshape(16, 4, 18).transpose(1, 0, 2).reshape(64, 18)
    for i in range(0, len(boot), 250):
        indexes = rng.integers(16, size=(250, 4, 16)) + 16 * np.arange(4)[None, :, None]
        offsets = indexes + 64 * np.arange(250)[:, None, None]
        counts = np.bincount(offsets.ravel(), minlength=250 * 64).reshape(250, 64)
        boot[i:i + 250] = counts @ by_domain / 64
    mean, sd = docs.mean(0), boot.std(0, ddof=1)
    cv = np.percentile(np.max(abs(boot - mean) / sd, axis=1), 95)
    joint = np.column_stack((mean - cv * sd, mean + cv * sd))
    return cv, sd, joint, np.percentile(boot, [2.5, 97.5], axis=0).T


class SparseKeysReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit, cls.membership = generated()
        cls.s = r.summarize(cls.loss, cls.hit, cls.membership)

    def test_family_and_paired_bootstrap(self):
        self.assertEqual((r.PATHS, r.PAIRS), (NAMES, ORDER))
        self.assertEqual([self.s[k] for k in ("targets", "documents", "draws", "seed")],
                         [16384, 64, 20000, 177313])
        self.assertEqual(self.s["interactions"], [])
        self.assertEqual(tuple(self.s["checks"]), GATES)
        self.assertTrue(all(self.s["checks"].values()))
        docs = np.column_stack([self.loss[a].mean(1) - self.loss[b].mean(1) for a, b in ORDER])
        cv, sd, bands, points = replay(docs)
        self.assertAlmostEqual(self.s["critical"], cv, places=11)
        for i, (pair, e) in enumerate(zip(ORDER, self.s["effects"], strict=True)):
            self.assertEqual((e["left"], e["right"]), pair)
            self.assertFalse(e["descriptive"])
            self.assertEqual(e["mean"], docs[:, i].mean())
            self.assertAlmostEqual(e["sd"], sd[i], places=13)
            np.testing.assert_allclose(e["pointwise"], points[i], atol=1.e-14, rtol=0)
            np.testing.assert_allclose(e["simultaneous"], bands[i], atol=1.e-14, rtol=0)
        worse = dict(self.loss, S=self.loss["S"] + .125)
        self.assertFalse(any(r.summarize(worse, self.hit, self.membership)["checks"].values()))

    def test_levels_and_group_arithmetic(self):
        for name, level in zip(NAMES, self.s["losses"], strict=True):
            self.assertEqual(level["path"], name)
            self.assertEqual(level["mean"], self.loss[name].mean())
            self.assertEqual(level["correct"], self.hit[name].sum())
            for i, d in enumerate(DOMAINS):
                self.assertEqual(level["domains"][d], self.loss[name][i::4].mean())
                self.assertEqual(level["by_domain"][d], self.hit[name][i::4].sum())
        for (a, b), e in zip(ORDER, self.s["effects"], strict=True):
            for i, d in enumerate((*DOMAINS, None)):
                sl = slice(i, None, 4) if d else slice(None)
                row = e["by_domain"][d] if d else e
                diff = self.loss[a][sl] - self.loss[b][sl]
                docs = diff.mean(1)
                if d:
                    self.assertEqual(e["domains"][d], diff.mean())
                self.assertEqual([row[k] for k in ("wins", "ties", "losses")],
                                 [(docs > 0).sum(), (docs == 0).sum(), (docs < 0).sum()])
                fixed = ~self.hit[a][sl] & self.hit[b][sl]
                broken = self.hit[a][sl] & ~self.hit[b][sl]
                self.assertEqual((row["fixed"], row["broken"]), (fixed.sum(), broken.sum()))
                for code, group in enumerate(GROUPS):
                    mask = self.membership[sl] == code
                    self.assertEqual(row["groups"][group], dict(
                        targets=mask.sum(), contribution=diff[mask].sum()/diff.size,
                        gain=diff[mask].mean(), fixed=fixed[mask].sum(), broken=broken[mask].sum()))

    def test_unrounded_thresholds(self):
        margins = (.005, .002, .002, .002, 1.e-8, 1.e-8, .010, .020)
        gates = ("increment", "allocation", "allocation", "selection", "selection", "selection",
                 "retain", "address")
        rows = [dict(descriptive=False, mean=m, simultaneous=[m/2, 1.5*m]) for m in margins]
        for i in (6, 7):
            rows[i].update(mean=margins[i]/2, simultaneous=[0., nextafter(margins[i], 0.)])
        # An arbitrary diagnostic cannot rescue or veto any decision.
        rows.extend(dict(descriptive=True, mean=-10., simultaneous=[-10., -10.]) for _ in ORDER[8:])
        self.assertTrue(all(r._checks(rows).values()))
        for i, key in enumerate(gates):
            for field in ("constant", "limit", "mean") if i < 4 else ("constant", "limit"):
                changed = deepcopy(rows)
                if field == "constant":
                    changed[i]["descriptive"] = True
                elif field == "mean":
                    changed[i]["mean"] = nextafter(margins[i], 0.)
                elif i < 6:
                    changed[i]["simultaneous"][0] = 0.
                else:
                    changed[i]["simultaneous"][1] = margins[i]
                self.assertEqual([k for k, ok in r._checks(changed).items() if not ok], [key])

    def test_fixed_and_empty_groups(self):
        label = np.indices((64, 256))[0].astype(np.uint8) % 4
        fixed = {name: 1. + i * (label + 1) / 16 for i, name in enumerate(NAMES)}
        s = r.summarize(fixed, self.hit, np.zeros_like(label))
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        for row in s["effects"]:
            self.assertTrue(row["descriptive"])
            self.assertEqual(row["pointwise"], [row["mean"]] * 2)
            for group in GROUPS[1:]:
                self.assertEqual(row["groups"][group], dict(targets=0, gain=None, contribution=0.,
                                                            fixed=0, broken=0))
        text = r.render(s)
        for part in ("undefined for constant contrasts", "†", "far (0)"):
            self.assertIn(part, text)
        s["effects"][0]["pointwise"][1] += .001
        with self.assertRaises(ValueError):
            r.validate(s)

    def test_mixed_constants_and_extreme_hits(self):
        labels = np.indices((64, 256))[0].astype(np.uint8) % 4
        loss = dict(self.loss, Recent=self.loss["S"], M=self.loss["S"] - labels / 1024.)
        hit = dict(self.hit, S=labels == 2, M=labels != 2, P=labels == 1)
        s = r.summarize(loss, hit, labels)
        self.assertIsNotNone(s["critical"])
        self.assertEqual([i for i, e in enumerate(s["effects"]) if e["descriptive"]], [4, 6])
        self.assertEqual(s["effects"][4]["ties"], 64)
        self.assertFalse(s["checks"]["selection"] or s["checks"]["retain"])
        for e in s["effects"]:
            for i, d in enumerate(DOMAINS):
                g = e["by_domain"][d]["groups"]
                self.assertEqual(g[GROUPS[i]]["targets"], 4096)
                self.assertIsNone(g[GROUPS[(i+1) % 4]]["gain"])

    def test_roundtrip_and_budget_language(self):
        snapshot = rate.PATHS, rate.PAIRS, rate._checks, rate.validate
        obj = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIs(r.validate(obj), obj)
        text = r.render(obj)
        self.assertEqual(text, r.render(self.s))
        n = 12288
        self.assertEqual(len(range(5, n, 6)), 2048)
        self.assertEqual(n * 64 + 2048 * 96, n * 80)
        self.assertEqual(n * 64 + 4608 * 16 + 1536 * 80, n * 80)
        for phrase in ("18 contrasts", "20,000", "PCG64 seed 177313", "first eight",
                       "4,608", "1,536", "6,144", "offset 5", "remaining 96 bytes",
                       "full 160-byte key", "first 64 bytes", "first 80", "80 logical key bytes",
                       f"{n*80:,} key bytes per query", "storage, memory traffic or runtime"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("<details>"), 4)
        for i, (a, b) in enumerate(ORDER, 1):
            e = obj["effects"][i-1]
            lo, hi = e["simultaneous"]
            self.assertIn(f'| {i} | {a} − {b} | {e["mean"]:+.6f} |', text)
            self.assertIn(f'| [{lo:+.6f}, {hi:+.6f}] |', text)
        self.assertEqual((rate.PATHS, rate.PAIRS, rate._checks, rate.validate), snapshot)
        self.assertEqual((len(rate.PATHS), len(rate.PAIRS)), (12, 14))
        with self.assertRaises(ValueError):
            rate.validate(obj)
        self.assertEqual(r.summarize(self.loss, self.hit, self.membership), obj)

    def test_malformed_inputs(self):
        class Array(np.ndarray):
            pass

        x = self.loss["S"]
        for bad in (x[:, :-1], x.astype(np.float32), x.view(Array), np.ma.array(x, mask=False), -x,
                    np.full_like(x, np.inf), np.full_like(x, np.nan), np.full_like(x, 1.e308)):
            with self.assertRaises(ValueError):
                r.summarize(dict(self.loss, S=bad), self.hit, self.membership)
        for bad in (dict(self.hit, Q=x), dict(self.hit, extra=self.hit["S"]),
                    dict(self.hit, M=self.hit["M"].view(Array)),
                    {k: v for k, v in self.hit.items() if k != "Recent"}):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, bad, self.membership)
        for bad in (self.membership.astype(np.int8), self.membership.T, self.membership.view(Array),
                    np.full_like(self.membership, 4), np.ma.array(self.membership, mask=True)):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, self.hit, bad)

    def test_malformed_aggregates(self):
        upper = self.s["effects"][6]["simultaneous"].copy()
        upper[1] = nextafter(upper[1], 1.)
        for path, value in (
            (("documents",), 64.), (("targets",), 64), (("draws",), 10000),
            (("seed",), 42), (("ids",), [0]), (("interactions",), [{}]),
            (("critical",), float("nan")), (("checks", "increment"), 1),
            (("checks", "alignment"), False), (("losses", 2, "path"), "S"),
            (("losses", 4, "by_domain", "QA"), 0), (("effects", 0, "left"), "RA"),
            (("effects", 1, "mean"), 0.), (("effects", 2, "groups", "inside", "gain"), None),
            (("effects", 3, "by_domain", "math", "wins"), 17),
            (("effects", 4, "descriptive"), True), (("effects", 5, "sd"), -.1),
            (("effects", 6, "simultaneous"), upper), (("effects", 7, "pointwise"), [.2, .1]),
            (("effects", 8, "groups", "boundary", "contribution"), float("inf")),
            (("effects", 9, "groups", "unseen", "fixed"), -1),
            (("effects", 10, "groups", "far", "targets"), 0),
            (("effects", 11, "groups", "far", "ids"), [0]),
            (("effects", 12, "by_domain", "English", "broken"), True),
            (("effects", 13, "right"), "H"), (("effects", 17, "left"), "Recent"),
            *((("checks", k), False) for k in GATES),
        ):
            bad = deepcopy(self.s)
            target = bad
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.render(bad)

    def test_cross_pair_consistency_with_unchanged_totals(self):
        # Move losses or corrected predictions between groups within a domain.
        # Each individual contrast retains the correct means and hit totals.
        for pair in ORDER[13:]:
            for mode in ("gain", "fixed"):
                bad = deepcopy(self.s)
                edge = bad["effects"][ORDER.index(pair)]
                for row, total in ((edge, 16384), (edge["by_domain"]["English"], 4096)):
                    for g, sign in (("inside", 1), ("far", -1)):
                        cell = row["groups"][g]
                        if mode == "gain":
                            cell["contribution"] += sign / total
                            cell["gain"] = cell["contribution"] * total / cell["targets"]
                        else:
                            cell["fixed"] += sign
                self.assertIs(r._validate_archive(bad), bad)
                with self.subTest(pair=pair, mode=mode), self.assertRaisesRegex(ValueError, "through S"):
                    r.validate(bad)

    def test_conflicting_group_hits_on_unrelated_edges(self):
        # Two contrasts without a direct comparison still require a single
        # feasible count of hits by S inside each domain and occurrence group.
        bad = deepcopy(self.s)
        for pair in (("RL", "S"), ("S", "RA")):
            edge = bad["effects"][ORDER.index(pair)]
            part = edge["by_domain"]["English"]
            cell = part["groups"]["inside"]
            shift = cell["targets"] // 2 + 1 - cell["fixed"]
            for row in (edge, part):
                row["groups"]["inside"]["fixed"] += shift
                for i, key in enumerate(GROUPS[1:]):
                    row["groups"][key]["fixed"] -= shift // 3 + (i < shift % 3)
        self.assertIs(r._validate_archive(bad), bad)
        with self.assertRaisesRegex(ValueError, "through S"):
            r.validate(bad)
