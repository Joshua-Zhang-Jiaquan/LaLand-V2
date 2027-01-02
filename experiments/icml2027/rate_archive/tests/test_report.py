"""Synthetic aligned histories, independent resampling and consistency attacks."""

from copy import deepcopy
from itertools import product
import json
from math import nextafter
from unittest import TestCase

import numpy as np

import archive_report
from dot_code import report as dot
from rate_archive import report as r

NAMES = tuple("RL RA R16 Q C2 M D4 D2 Raw Z T H".split())
ORDER = tuple(tuple(k.split("-")) for k in (
    "RL-M M-RA M-Q C2-M T-M M-Z Z-Q D4-M D2-M Raw-M H-M M-R16 H-Q D2-Raw").split())
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")
CHECKS = ("improves", "retains", "address", "recovery", "alignment")


def generate():
    rng = np.random.default_rng(2601)
    i, j = np.indices((64, 256))
    base = 2. + i / 512 + j / 4096
    shifts = (22, -1, -3, -2, 12, 0, 4, 7, 8, -1, 7, 4)
    loss, hit = {}, {}
    for name, shift in zip(NAMES, shifts, strict=True):
        x = base + shift / 512 + rng.integers(-12, 13, (64, 1)) / 4096
        x[0] = base[0]
        loss[name] = x
        hit[name] = rng.random(base.shape) < .45
    groups = rng.integers(4, size=base.shape, dtype=np.uint8)
    for arr in (*loss.values(), *hit.values(), groups):
        arr.setflags(write=False)
    return loss, hit, groups


def replay(docs):
    """Use draw multiplicities rather than gathering rows of the loss matrix."""
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20000, 14))
    for i in range(0, len(boot), 250):
        chosen = 4 * rng.integers(16, size=(250, 4, 16)) + np.arange(4)[None, :, None]
        offsets = chosen + 64 * np.arange(250)[:, None, None]
        counts = np.bincount(offsets.ravel(), minlength=250 * 64).reshape(250, 64)
        boot[i:i + 250] = counts @ docs / 64
    mean = docs.mean(0)
    sd = boot.std(0, ddof=1)
    cv = np.percentile(np.max(abs(boot - mean) / sd, axis=1), 95)
    bands = np.column_stack((mean - cv * sd, mean + cv * sd))
    return cv, sd, bands, np.percentile(boot, [2.5, 97.5], axis=0).T


class RateReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit, cls.membership = generate()
        cls.s = r.summarize(cls.loss, cls.hit, cls.membership)

    def test_full_family_and_independent_bootstrap(self):
        self.assertEqual((r.PATHS, r.PAIRS), (NAMES, ORDER))
        self.assertEqual([self.s[k] for k in ("targets", "documents", "draws", "seed")],
                         [16384, 64, 20000, 177313])
        self.assertEqual(self.s["interactions"], [])
        self.assertEqual(list(self.s["checks"]), list(CHECKS))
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
        # Only changing the primary reader reverses all decisions.
        losses = dict(self.loss, M=self.loss["M"] + .125)
        self.assertFalse(any(r.summarize(losses, self.hit, self.membership)["checks"].values()))

    def test_levels_transitions_and_group_denominators(self):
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
                x = self.loss[a][sl] - self.loss[b][sl]
                documents = x.mean(1)
                if d:
                    self.assertEqual(e["domains"][d], x.mean())
                self.assertEqual([row[k] for k in ("wins", "ties", "losses")],
                                 [(documents > 0).sum(), (documents == 0).sum(), (documents < 0).sum()])
                fixed, broken = (~self.hit[a][sl] & self.hit[b][sl], self.hit[a][sl] & ~self.hit[b][sl])
                self.assertEqual((row["fixed"], row["broken"]), (fixed.sum(), broken.sum()))
                for code, group in enumerate(GROUPS):
                    mask = self.membership[sl] == code
                    self.assertEqual(row["groups"][group], dict(
                        targets=mask.sum(), contribution=x[mask].sum()/x.size, gain=x[mask].mean(),
                        fixed=fixed[mask].sum(), broken=broken[mask].sum()))

    def test_unrounded_decisions(self):
        rows = [dict(mean=.010, descriptive=False, simultaneous=[.001, nextafter(.020, 0.)])
                for _ in ORDER]
        rows[4]["mean"] = .005
        for x in rows[5:]:
            x["descriptive"] = True
        self.assertTrue(all(r._checks(rows).values()))
        for i, key in enumerate(CHECKS):
            change = deepcopy(rows)
            change[i]["descriptive"] = True
            self.assertFalse(r._checks(change)[key])
            change[i]["descriptive"] = False
            if key in ("retains", "address"):
                change[i]["simultaneous"][1] = .020
            else:
                change[i]["simultaneous"][0] = 0.
                self.assertFalse(r._checks(change)[key])
                change[i] = dict(rows[i], mean=nextafter(rows[i]["mean"], 0.))
            self.assertEqual([k for k, passed in r._checks(change).items() if not passed], [key])

    def test_constants_and_empty_groups(self):
        domain = 1 + np.indices((64, 256))[0] % 4
        fixed = {name: 1. + i * domain / 16 for i, name in enumerate(NAMES)}
        s = r.summarize(fixed, self.hit, np.zeros_like(self.membership))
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

    def test_roundtrip_and_prior_studies(self):
        copy = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIs(r.validate(copy), copy)
        text = r.render(copy)
        self.assertEqual(text, r.render(self.s))
        for phrase in ("all 14 contrasts", "20,000", "PCG64 seed 177313", "Gain over C2",
                       "6,144", "40 code bytes", "80 code bytes", "160 code bytes", "Lloyd",
                       "480 principal axes", "one byte of write surprise", "equal-count"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("<details>"), 4)
        for i, (a, b) in enumerate(ORDER, 1):
            self.assertIn(f"| {i} | {a} − {b} |", text)
        for prior, n in ((archive_report, 20), (dot, 13)):
            self.assertEqual((len(prior.PATHS), len(prior.PAIRS)), (n, n))
            with self.assertRaises(ValueError):
                prior.validate(copy)
        self.assertEqual(r.summarize(self.loss, self.hit, self.membership), copy)

    def test_bad_inputs(self):
        x = self.loss["M"]
        for bad in (x[:, :-1], x.astype(np.float32), np.ma.array(x, mask=False), -x,
                    np.full_like(x, np.inf), np.full_like(x, np.nan), np.full_like(x, 1.e308)):
            with self.assertRaises(ValueError):
                r.summarize(dict(self.loss, M=bad), self.hit, self.membership)
        for bad in (dict(self.hit, Q=x), dict(self.hit, extra=self.hit["M"]),
                    {k: v for k, v in self.hit.items() if k != "Raw"}):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, bad, self.membership)
        for bad in (self.membership.astype(np.int8), self.membership.T,
                    np.full_like(self.membership, 4), np.ma.array(self.membership, mask=True)):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, self.hit, bad)

    def test_aggregate_mutations(self):
        upper = self.s["effects"][2]["simultaneous"].copy()
        upper[1] = nextafter(upper[1], 1.)
        for path, value in (
            (("documents",), 64.), (("targets",), 64), (("draws",), 10000),
            (("seed",), 42), (("ids",), [0]), (("interactions",), [{}]),
            (("critical",), float("nan")), (("checks", "recovery"), 1),
            (("checks", "alignment"), False), (("losses", 2, "path"), "M"),
            (("losses", 4, "by_domain", "QA"), 0), (("effects", 0, "left"), "RA"),
            (("effects", 1, "mean"), 0.), (("effects", 2, "simultaneous"), upper),
            (("effects", 3, "by_domain", "math", "wins"), 17),
            (("effects", 4, "descriptive"), True), (("effects", 5, "sd"), -.1),
            (("effects", 6, "pointwise"), [.2, .1]),
            (("effects", 7, "groups", "inside", "gain"), None),
            (("effects", 8, "groups", "boundary", "contribution"), float("inf")),
            (("effects", 9, "groups", "unseen", "fixed"), -1),
            (("effects", 10, "groups", "far", "targets"), 0),
            (("effects", 11, "groups", "far", "labels"), []),
            (("effects", 12, "by_domain", "English", "broken"), True),
            (("effects", 13, "right"), "D4"),
        ):
            bad = deepcopy(self.s)
            target = bad
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.render(bad)

    def test_inconsistent_triangles_with_unchanged_row_totals(self):
        # Transfer losses or corrections between two groups in the same domain.
        for pair in (("Z", "Q"), ("H", "Q"), ("D2", "Raw")):
            for mode in ("gain", "fixed"):
                bad = deepcopy(self.s)
                edge = bad["effects"][ORDER.index(pair)]
                for row, total in ((edge, 16384), (edge["by_domain"]["English"], 4096)):
                    for group, sign in (("inside", 1), ("far", -1)):
                        cell = row["groups"][group]
                        if mode == "gain":
                            cell["contribution"] += sign / total
                            cell["gain"] = cell["contribution"] * total / cell["targets"]
                        else:
                            cell["fixed"] += sign
                self.assertIs(r._validate_archive(bad), bad)
                with self.subTest(pair=pair, mode=mode), self.assertRaises(ValueError):
                    r.validate(bad)

    def test_impossible_shared_hits(self):
        # Force M to be both right and wrong for most of one occurrence group.
        bad = deepcopy(self.s)
        for edge in bad["effects"][:2]:
            part = edge["by_domain"]["English"]
            cell = part["groups"]["inside"]
            shift = cell["targets"] // 2 + 1 - cell["fixed"]
            for row in (edge, part):
                row["groups"]["inside"]["fixed"] += shift
                for i, key in enumerate(GROUPS[1:]):
                    row["groups"][key]["fixed"] -= shift // 3 + (i < shift % 3)
        self.assertIs(r._validate_archive(bad), bad)
        with self.assertRaisesRegex(ValueError, "M group hits"):
            r.validate(bad)

    def test_group_hit_bounds_by_exhaustive_enumeration(self):
        # Enumerate all joint outcomes for three readers and three predictions.
        def transitions(a, b):
            return sum(x < y for x, y in zip(a, b)), sum(x > y for x, y in zip(a, b))

        def group(change):
            return dict(targets=3, contribution=0., gain=0., fixed=change[0], broken=change[1])

        possible = {}
        for m, z, q in product(product((0, 1), repeat=3), repeat=3):
            key = transitions(m, z), transitions(m, q), transitions(z, q)
            possible.setdefault(key, set()).add(sum(m))
        moves = [(i, j) for i in range(4) for j in range(4 - i)]
        for a, b, c in product(moves, repeat=3):
            cells = {("RL", "M"): group((0, 0)), ("M", "Z"): group(a),
                     ("M", "Q"): group(b), ("Z", "Q"): group(c)}
            if (a, b, c) in possible:
                low, high = r._bounds(cells)
                self.assertEqual(set(range(low, high+1)), possible[a, b, c])
            else:
                with self.assertRaises(ValueError):
                    r._bounds(cells)

    def test_mixed_constants_and_domain_specific_groups(self):
        labels = np.indices((64, 256))[0].astype(np.uint8) % 4
        # Within each stratum Z has a fixed difference to M. D4 ties on every history.
        x = dict(self.loss, Z=self.loss["M"] + labels / 8., D4=self.loss["M"])
        hit = dict(self.hit, M=(labels == 2), H=(labels != 2), D2=(labels == 1))
        s = r.summarize(x, hit, labels)
        self.assertIsNotNone(s["critical"])
        self.assertEqual([i for i, e in enumerate(s["effects"]) if e["descriptive"]], [5, 7])
        self.assertEqual(s["effects"][7]["ties"], 64)
        for e in s["effects"]:
            for i, d in enumerate(DOMAINS):
                g = e["by_domain"][d]["groups"]
                self.assertEqual(g[GROUPS[i]]["targets"], 4096)
                self.assertIsNone(g[GROUPS[(i+1) % 4]]["gain"])
