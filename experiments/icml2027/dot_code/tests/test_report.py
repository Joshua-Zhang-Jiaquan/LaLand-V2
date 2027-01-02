"""Generated 16K-development suffixes and an independent document bootstrap."""

from copy import deepcopy
import json
import unittest

import numpy as np

import archive_report as archive
from dot_code import report as r

NAMES = tuple("RL RA R16 Q Cluster ClusterAll C2 C1 C4 C8 T Z A".split())
ORDER = tuple(tuple(x.split("-")) for x in (
    "RL-C2 C2-RA C2-Q Cluster-C2 ClusterAll-C2 T-C2 C2-Z Z-Q C1-C2 C4-C2 C8-C2 C2-A C2-R16"
).split())
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def generate():
    rng = np.random.default_rng(85)
    i, j = np.indices((64, 256))
    base = 2. + i / 512 + j / 4096
    loss, hit = {}, {}
    offsets = (22, -1, -3, -2, 10, 8, 0, 5, -1, 11, 12, -1, 3)
    for k, (name, shift) in enumerate(zip(NAMES, offsets, strict=True)):
        x = base + shift / 512 + rng.integers(-15, 16, size=(64, 1)) / 4096
        x[0] = base[0]  # Include a tie in every comparison.
        loss[name] = x
        hit[name] = rng.random(base.shape) < .39 + k / 64
    membership = rng.integers(0, 4, size=base.shape, dtype=np.uint8)
    for a in (*loss.values(), *hit.values(), membership):
        a.setflags(write=False)
    return loss, hit, membership


def replay(docs):
    """Use resampled whole-document counts and matrix multiplication."""
    rng = np.random.Generator(np.random.PCG64(177313))
    draws = np.empty((20000, len(ORDER)))
    batch = 250
    for start in range(0, len(draws), batch):
        chosen = rng.integers(0, 16, (batch, 4, 16))
        samples = chosen * 4 + np.arange(4)[None, :, None] + np.arange(batch)[:, None, None] * 64
        counts = np.bincount(samples.ravel(), minlength=batch * 64).reshape(batch, 64)
        draws[start:start + batch] = counts @ docs / 64
    center = docs.mean(axis=0)
    sd = draws.std(axis=0, ddof=1)
    cv = np.percentile(np.max(abs(draws - center) / sd, axis=1), 95)
    joint = np.column_stack((center - cv * sd, center + cv * sd))
    return cv, sd, joint, np.percentile(draws, [2.5, 97.5], axis=0).T


class DotCodeReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit, cls.membership = generate()
        cls.s = r.summarize(cls.loss, cls.hit, cls.membership)

    def test_independent_replay(self):
        self.assertEqual((r.PATHS, r.PAIRS), (NAMES, ORDER))
        self.assertEqual([self.s[k] for k in ("targets", "documents", "draws", "seed")],
                         [16384, 64, 20000, 177313])
        self.assertEqual(self.s["interactions"], [])
        self.assertEqual(self.s["checks"], dict(improves=True, retains=True, address=True,
                                                organization=True, alignment=True))
        docs = np.column_stack([self.loss[a].mean(1) - self.loss[b].mean(1) for a, b in ORDER])
        cv, sd, joint, pointwise = replay(docs)
        self.assertAlmostEqual(self.s["critical"], cv, places=11)
        self.assertEqual(len(self.s["effects"]), len(ORDER))
        for i, row in enumerate(self.s["effects"]):
            self.assertEqual((row["left"], row["right"]), ORDER[i])
            self.assertFalse(row["descriptive"])
            self.assertEqual(row["mean"], docs[:, i].mean())
            self.assertAlmostEqual(row["sd"], sd[i], places=13)
            np.testing.assert_allclose(row["pointwise"], pointwise[i], atol=1e-14, rtol=0)
            np.testing.assert_allclose(row["simultaneous"], joint[i], atol=1e-14, rtol=0)

    def test_counts_and_contributions(self):
        for path, level in zip(NAMES, self.s["losses"], strict=True):
            self.assertEqual(path, level["path"])
            self.assertEqual(level["mean"], self.loss[path].mean())
            self.assertEqual(level["correct"], self.hit[path].sum())
            for j, name in enumerate(DOMAINS):
                self.assertEqual(level["domains"][name], self.loss[path][j::4].mean())
                self.assertEqual(level["by_domain"][name], self.hit[path][j::4].sum())
        for (a, b), row in zip(ORDER, self.s["effects"], strict=True):
            for j, name in enumerate((*DOMAINS, None)):
                use = slice(j, None, 4) if name else slice(None)
                view = row["by_domain"][name] if name else row
                diff = self.loss[a][use] - self.loss[b][use]
                doc = diff.mean(axis=1)
                if name:
                    self.assertEqual(row["domains"][name], doc.mean())
                self.assertEqual([view[k] for k in ("wins", "ties", "losses")],
                                 [(doc > 0).sum(), (doc == 0).sum(), (doc < 0).sum()])
                fixed = self.hit[b][use] & ~self.hit[a][use]
                broken = self.hit[a][use] & ~self.hit[b][use]
                self.assertEqual((view["fixed"], view["broken"]), (fixed.sum(), broken.sum()))
                for k, group in enumerate(GROUPS):
                    mask = self.membership[use] == k
                    expected = dict(targets=mask.sum(), contribution=diff[mask].sum() / diff.size,
                                    gain=diff[mask].mean(), fixed=fixed[mask].sum(),
                                    broken=broken[mask].sum())
                    self.assertEqual(view["groups"][group], expected)

    def test_rules_at_unrounded_limits(self):
        effects = [dict(mean=.005, simultaneous=[.001, .009], descriptive=False) for _ in ORDER]
        effects[0].update(mean=.01, simultaneous=[.001, .019])
        under = float(np.nextafter(.02, 0))
        for i in (1, 2):
            effects[i]["simultaneous"][1] = under
        self.assertTrue(all(r._checks(effects).values()))
        keys = ["improves", "retains", "address", "organization", "organization", "alignment"]
        for i, key in enumerate(keys):
            rows = deepcopy(effects)
            rows[i]["descriptive"] = True
            self.assertFalse(r._checks(rows)[key])
            rows[i]["descriptive"] = False
            if key in ("retains", "address"):
                rows[i]["simultaneous"][1] = .02
            else:
                rows[i]["simultaneous"][0] = 0.
                self.assertFalse(r._checks(rows)[key])
                rows[i] = dict(effects[i], mean=float(np.nextafter(effects[i]["mean"], 0)))
            self.assertEqual([name for name, ok in r._checks(rows).items() if not ok], [key])
        for row in effects[6:]:
            row["descriptive"] = True
        self.assertTrue(all(r._checks(effects).values()))

    def test_fixed_and_empty_groups(self):
        domain = (np.indices((64, 256))[0] % 4) + 1
        fixed = {arm: (1. + i * domain / 16) for i, arm in enumerate(NAMES)}
        s = r.summarize(fixed, self.hit, np.zeros_like(self.membership))
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        for row in s["effects"]:
            self.assertTrue(row["descriptive"])
            self.assertEqual(row["pointwise"], [row["mean"]] * 2)
            for group in GROUPS[1:]:
                self.assertEqual(row["groups"][group], dict(targets=0, contribution=0.,
                                                            gain=None, fixed=0, broken=0))
        text = r.render(s)
        self.assertIn("undefined for constant contrasts", text)
        self.assertIn("†", text)
        self.assertIn("far (0)", text)

    def test_roundtrip_and_frozen_archive(self):
        snapshot = (archive.PATHS, archive.PAIRS, archive._checks, archive.validate)
        copy = json.loads(json.dumps(self.s, allow_nan=False, sort_keys=True))
        self.assertIs(r.validate(copy), copy)
        text = r.render(self.s)
        self.assertEqual(r.render(copy), text)
        for bit in ("all 13 contrasts", "40 code bytes", "6,144", "training data alone",
                    "ClusterAll", "R16", "Gap to exact dot products"):
            self.assertIn(bit, text)
        self.assertEqual(text.count("<details>"), 4)
        for i, (a, b) in enumerate(ORDER, 1):
            self.assertIn(f"| {i} | {a} − {b} |", text)
        after = (archive.PATHS, archive.PAIRS, archive._checks, archive.validate)
        self.assertEqual(snapshot, after)
        self.assertEqual((len(archive.PATHS), len(archive.PAIRS)), (20, 20))
        self.assertIsNot(archive._checks, r._checks)
        with self.assertRaises(ValueError):
            archive.validate(copy)
        self.assertEqual(r.summarize(self.loss, self.hit, self.membership), copy)

    def test_invalid_input(self):
        x = self.loss["C2"]
        for bad in (x[:, :-1], x.astype(np.float32), np.ma.array(x, mask=False), -x,
                    np.full_like(x, np.inf), np.full_like(x, np.nan), np.full_like(x, 1e308)):
            with self.assertRaises(ValueError):
                r.summarize(dict(self.loss, C2=bad), self.hit, self.membership)
        for bad in (dict(self.hit, T=x), dict(self.hit, extra=self.hit["Q"]),
                    {k: v for k, v in self.hit.items() if k != "ClusterAll"}):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, bad, self.membership)
        for bad in (self.membership.astype(np.int8), self.membership.T,
                    np.full_like(self.membership, 4), np.ma.array(self.membership, mask=True)):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, self.hit, bad)

    def test_aggregate_mutations(self):
        for path, value in (
            (("documents",), 64.), (("targets",), 16383), (("draws",), 100),
            (("seed",), 0), (("identities",), [0]), (("interactions",), None),
            (("critical",), float("nan")), (("checks", "address"), 1),
            (("checks", "organization"), False), (("losses", 0, "path"), "Q"),
            (("losses", 1, "by_domain", "QA"), 1),
            (("effects", 0, "left"), "RA"), (("effects", 1, "mean"), 0.),
            (("effects", 2, "by_domain", "math", "wins"), 17),
            (("effects", 3, "descriptive"), True), (("effects", 4, "sd"), -.1),
            (("effects", 5, "pointwise"), [.2, .1]), (("effects", 6, "simultaneous"), [0., .1]),
            (("effects", 7, "groups", "inside", "gain"), None),
            (("effects", 8, "groups", "far", "contribution"), float("inf")),
            (("effects", 9, "groups", "unseen", "fixed"), -1),
            (("effects", 10, "groups", "boundary", "targets"), 4),
            (("effects", 11, "groups", "far", "ids"), [0]),
            (("effects", 12, "by_domain", "English", "broken"), True),
        ):
            bad = deepcopy(self.s)
            target = bad
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.render(bad)

    def test_incompatible_c2_outcomes(self):
        # C2 cannot be both right and wrong on a strict majority of one group.
        bad = deepcopy(self.s)
        for index in (0, 1):
            edge = bad["effects"][index]
            domain = edge["by_domain"]["English"]
            inside = domain["groups"]["inside"]
            change = inside["targets"] // 2 + 1 - inside["fixed"]
            inside["fixed"] += change
            edge["groups"]["inside"]["fixed"] += change
            for i, name in enumerate(GROUPS[1:]):
                share = change // 3 + (i < change % 3)
                domain["groups"][name]["fixed"] -= share
                edge["groups"][name]["fixed"] -= share
        self.assertIs(r._validate_archive(bad), bad)
        with self.assertRaisesRegex(ValueError, "C2 group hits"):
            r.validate(bad)

    def test_cross_pair_identity(self):
        # Exchange gain or rescues across two groups while preserving each group's
        # denominator and all per-pair and per-domain totals in the archive schema.
        for mode in ("mass", "rescues"):
            bad = deepcopy(self.s)
            direct = bad["effects"][2]
            for item, n in ((direct, 16384), (direct["by_domain"]["math"], 4096)):
                for key, sign in (("inside", 1), ("far", -1)):
                    cell = item["groups"][key]
                    if mode == "mass":
                        cell["contribution"] += sign / n
                        cell["gain"] = cell["contribution"] * n / cell["targets"]
                    else:
                        cell["fixed"] += sign
            self.assertIs(r._validate_archive(bad), bad)
            with self.assertRaises(ValueError):
                r.validate(bad)
