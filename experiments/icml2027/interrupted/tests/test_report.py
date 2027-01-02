"""Check the two conditional families independently on generated losses."""

from copy import deepcopy
import json
from math import nextafter
from unittest import TestCase

import numpy as np

from interrupted import report as r
from vote_state import stats, wire

NAMES = ("posterior", "recent", "removed", "exchange", "rotate", "pooled", "fixed",
         "global", "alone", "native")
DOMAINS = ("english", "chinese", "math", "qa")
PASS = dict(distance=True, mechanism=True, advance=True)


def generate():
    rng = np.random.default_rng(361)
    splits = tuple(int(x) for _ in DOMAINS for x in rng.permutation([0, 1] * 15))
    # Uneven exclusions make weighting by the surviving pair count observable.
    flags = tuple(i % (3 if part else 11) == 0 for i, part in enumerate(splits))
    losses = np.empty((240, 10))
    offsets = (11, 8, 9, 6, 7, -3, 5, -2, 2)
    for pair, split in enumerate(splits):
        mu = 2. + pair / 512 + split / 4
        for index, direction in ((2 * pair, 1), (2 * pair + 1, -1)):
            losses[index, 0] = mu
            # Within-pair changes have opposite signs even on a large gain.
            noise = rng.integers(-32, 33, 9)
            losses[index, 1:] = mu + direction/4 + np.array(offsets)/512 + (split*12 + noise)/8192
    losses.setflags(write=False)
    return losses, splits, flags


def oracle(losses, splits, flags, split):
    # Select complete pair identities before differencing. Use direct gathers
    # with separate index ranges rather than the production count matrices.
    ids = [i for i, part in enumerate(splits) if part == split]
    x, y = losses[2*np.array(ids)], losses[2*np.array(ids) + 1]
    vectors = (x[:, 1:] + y[:, 1:] - x[:, :1] - y[:, :1]).T / 2
    levels = (x + y) / 2
    rng = np.random.Generator(np.random.PCG64(42))
    samples = np.zeros((9, 10000))
    for start in range(0, 60, 15):
        picks = rng.integers(start, start+15, size=(10000, 15))
        for j, v in enumerate(vectors):
            samples[j] += v[picks].mean(axis=1)/4
    sd = samples.std(axis=1, ddof=1)
    deviations = np.abs(samples - vectors.mean(axis=1)[:, None]) / sd[:, None]
    critical = np.percentile(deviations.max(axis=0), 97.5, method="linear")
    point = np.percentile(samples, [2.5, 97.5], axis=1, method="linear").T
    band = vectors.mean(axis=1)[:, None] + [-1., 1.] * (sd[:, None] * critical)
    return levels, vectors, sd, critical, point, band, np.array([not flags[k] for k in ids])


class InterruptedReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.labels, cls.flags = generate()
        cls.s = r.summarize(cls.x, cls.labels, cls.flags)

    def test_split_oracle_all_nine_contrasts(self):
        self.assertEqual((r.LEVELS, r.DIFFS), (NAMES, tuple((k, "posterior") for k in NAMES[1:])))
        self.assertEqual(self.s["decisions"], PASS)
        for i, part in enumerate(self.s["splits"]):
            levels, pairs, sd, cv, points, joint, kept = oracle(self.x, self.labels, self.flags, i)
            self.assertEqual(part["split"], i)
            self.assertEqual(part["flagged"], 60 - sum(kept))
            self.assertLess(part["resample_error"], 1.e-12)
            self.assertAlmostEqual(part["critical"], cv, places=11)
            for j, key in enumerate(NAMES):
                row = part["levels"][key]
                self.assertEqual(row["mean"], levels[:, j].mean())
                for d, block in zip(DOMAINS, np.split(levels[:, j], 4), strict=True):
                    self.assertEqual(row["by_domain"][d], block.mean())
            for j, key in enumerate(NAMES[1:]):
                e, v = part["effects"][key], pairs[j]
                self.assertEqual(e["mean"], v.mean())
                self.assertEqual(e["unflagged"], v[kept].mean())
                for d, block in zip(DOMAINS, np.split(v, 4), strict=True):
                    self.assertEqual(e["by_domain"][d], block.mean())
                good, bad = int((v > 1.e-12).sum()), int((v < -1.e-12).sum())
                self.assertEqual((e["better"], e["worse"], e["ties"]), (good, bad, 60-good-bad))
                self.assertEqual(e["removed"], min(good, 3))
                self.assertEqual(e["trimmed"], np.mean(sorted(v, reverse=True)[min(good, 3):]))
                self.assertAlmostEqual(e["scale"], sd[j], places=13)
                np.testing.assert_allclose(e["pointwise"], points[j], atol=1.e-13, rtol=0)
                np.testing.assert_allclose(e["band"], joint[j], atol=1.e-13, rtol=0)

    def test_pooled_is_descriptive_and_unflagged_is_pair_weighted(self):
        self.assertEqual(set(self.s), {"levels", "effects", "flagged", "splits", "decisions"})
        self.assertEqual(self.s["flagged"], sum(self.flags))
        self.assertNotEqual(*[p["flagged"] for p in self.s["splits"]])
        for j, name in enumerate(NAMES):
            level = stats._level(self.x[:, j].copy(), DOMAINS)
            self.assertEqual(wire(self.s["levels"][name]), wire(level))
            if not j:
                continue
            row = self.s["effects"][name]
            self.assertEqual(set(row), {"mean", "by_domain", "better", "worse", "ties", "unflagged"})
            vector = (self.x[:, j] - self.x[:, 0]).reshape(120, 2).mean(1)
            self.assertEqual(row["mean"], vector.mean())
            self.assertEqual(row["unflagged"], vector[~np.array(self.flags)].mean())
            for k in ("better", "worse", "ties"):
                self.assertEqual(row[k], sum(p["effects"][name][k] for p in self.s["splits"]))

    def test_strict_decision_boundaries_on_each_split(self):
        for i in (0, 1):
            for j, name in enumerate(("recent", "removed", "exchange", "rotate", "pooled", "global")):
                expected = dict(distance=j >= 3, mechanism=j >= 5, advance=False)
                for field in ("scale", "band", "trimmed"):
                    parts = deepcopy(self.s["splits"])
                    e = parts[i]["effects"][name]
                    for x, target in ((0., expected), (nextafter(0., 1.), PASS)):
                        e[field] = [x, 1.] if field == "band" else x
                        self.assertEqual(r.decisions(parts), target)
        # Optional paths can all lose without changing a primary decision.
        parts = deepcopy(self.s["splits"])
        for part in parts:
            for name in ("fixed", "alone", "native"):
                part["effects"][name].update(scale=0., band=[-1., -1.], trimmed=-1.)
        self.assertEqual(r.decisions(parts), PASS)

    def test_one_failed_split_blocks_a_positive_pooled_result(self):
        x = self.x.copy()
        idx = np.repeat(np.array(self.labels) == 1, 2)
        x[idx, 4] = x[idx, 0] - .0001
        s = r.summarize(x, self.labels, self.flags)
        self.assertGreater(s["effects"]["rotate"]["mean"], 0.)
        self.assertTrue(s["splits"][0]["effects"]["rotate"]["band"][0] > 0)
        self.assertLess(s["splits"][1]["effects"]["rotate"]["band"][1], 0.)
        self.assertEqual(s["decisions"], dict(distance=True, mechanism=False, advance=False))

    def test_stratum_constants_ties_and_partial_trim(self):
        x = np.zeros_like(self.x)
        x[:, 1] = np.repeat([.25, .5, .75, 1.], 60)
        x[:, 2] = 1.e-12
        s = r.summarize(x, self.labels, self.flags)
        self.assertEqual(s["decisions"], dict.fromkeys(PASS, False))
        for part in s["splits"]:
            self.assertEqual(part["critical"], 0.)
            self.assertEqual(part["effects"]["recent"]["band"], [.625, .625])
            self.assertEqual(part["effects"]["removed"]["ties"], 60)
        first = np.flatnonzero(np.array(self.labels) == 0)[:2]
        x[2*first, 2] = 1.
        s = r.summarize(x, self.labels, self.flags)
        e = s["splits"][0]["effects"]["removed"]
        self.assertEqual((e["better"], e["removed"], e["ties"]), (2, 2, 58))
        self.assertAlmostEqual(e["trimmed"], 1.e-12, places=23)
        self.assertIn("recent − posterior †", r.render(s))

    def test_zero_and_full_overlap_do_not_change_gates(self):
        for flags in ((False,)*120, (True,)*120, tuple(k == 1 for k in self.labels)):
            s = r.summarize(self.x, self.labels, flags)
            self.assertEqual(s["decisions"], self.s["decisions"])
            for part in s["splits"]:
                for e in part["effects"].values():
                    self.assertEqual(e["unflagged"], None if part["flagged"] else e["mean"])
            for name, e in s["effects"].items():
                expected = None if all(flags) else (e["mean"] if not any(flags)
                                                    else s["splits"][0]["effects"][name]["mean"])
                self.assertEqual(e["unflagged"], expected)
            if any(flags):
                self.assertIn("—", r.render(s))

    def test_split_swap_preserves_pooled_numbers_and_each_family(self):
        flipped = r.summarize(self.x, tuple(1-k for k in self.labels), self.flags)
        expected = deepcopy(self.s)
        expected["splits"].reverse()
        for i, part in enumerate(expected["splits"]):
            part["split"] = i
        self.assertEqual(wire(flipped), wire(expected))

    def test_non_dyadic_losses_match_reference_level_arithmetic(self):
        x = np.random.default_rng(18).uniform(1., 6., self.x.shape)
        s = r.summarize(x, self.labels, self.flags)
        self.assertEqual(s, r.summarize(np.asfortranarray(x), self.labels, self.flags))
        for part in (s, *s["splits"]):
            rows = x if part is s else x[np.repeat(np.array(self.labels) == part["split"], 2)]
            for j, key in enumerate(NAMES):
                level = stats._level(rows[:, j].copy(), DOMAINS)
                self.assertEqual(wire(part["levels"][key]), wire(level))

    def test_reject_invalid_inputs_before_resampling(self):
        for x in (self.x.tolist(), np.ma.array(self.x), self.x.astype(np.float32),
                  self.x.astype(np.complex128), self.x[:, :9], self.x[:239], self.x.T):
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.flags)
        for bad in (-1., np.nan, np.inf):
            x = self.x.copy()
            x[-1, -1] = bad
            with self.assertRaises(ValueError):
                r.summarize(x, self.labels, self.flags)
        for labels in (self.labels[:-1], list(self.labels), (0,)*60 + (1,)*60,
                       *((bad,) + self.labels[1:] for bad in
                         (bool(self.labels[0]), np.int64(self.labels[0]), 0., 2, -1))):
            with self.assertRaises(ValueError):
                r.summarize(self.x, labels, self.flags)
        for flags in (self.flags + (True,), list(self.flags), (0,) + self.flags[1:],
                      (np.bool_(False),) + self.flags[1:]):
            with self.assertRaises(ValueError):
                r.summarize(self.x, self.labels, flags)

    def test_reject_modified_aggregates_and_decisions(self):
        p = ("splits", 1)
        row = p + ("effects", "recent")
        low = self.s["splits"][1]["effects"]["recent"]["band"][0]
        for path, value in (
            (("ids",), []), (("flagged",), 0), (("splits",), self.s["splits"][:1]),
            (("effects", "global", "band"), [-1., 1.]),
            (("effects", "alone", "unflagged"), .2),
            (("levels", "posterior", "by_domain", "math"), 2.),
            (("decisions", "distance"), False), (("decisions", "advance"), 1),
            (p + ("split",), True), (p + ("split",), 0), (p + ("flagged",), 61),
            (p + ("critical",), 0.), (p + ("resample_error",), 1.e-12),
            (p + ("levels", "native", "mean"), float("nan")),
            (row + ("mean",), .5), (row + ("by_domain", "english"), -.5),
            (row + ("removed",), 0), (row + ("trimmed",), -10.),
            (row + ("unflagged",), None), (row + ("unflagged",), .4),
            (row + ("scale",), False), (row + ("better",), 61),
            (row + ("pointwise",), [-1., 1.]), (row + ("band", 0), nextafter(low, 0.)),
        ):
            with self.subTest(path=path, value=value):
                s = deepcopy(self.s)
                owner = s
                for key in path[:-1]:
                    owner = owner[key]
                owner[path[-1]] = value
                with self.assertRaises(ValueError):
                    r.render(s)
        s = deepcopy(self.s)
        s["effects"]["recent"].update(better=119, ties=1)
        with self.assertRaises(ValueError):
            r.validate(s)

    def test_markdown_after_json_round_trip(self):
        s = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIs(r.validate(s), s)
        text = r.render(s)
        self.assertEqual(r.render(self.s), text)
        self.assertTrue(text.endswith("\n"))
        for phrase in ("286,720", "1/46", "10,000", "PCG64 seed 42", "frozen donor bank",
                       "## Split 0", "## Split 1", "## All 240 histories, descriptive only"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("Joint 97.5%"), 2)
        self.assertEqual(text.count("Pointwise 95%"), 2)
        for i, part in enumerate(s["splits"]):
            table = text.split(f"## Split {i}\n")[1].split("### Gain by domain")[0]
            for name in NAMES[1:]:
                e = part["effects"][name]
                values = [name + " − posterior", f'{e["mean"]:+.7f}']
                for key in ("band", "pointwise"):
                    values.append("[{:+.7f}, {:+.7f}]".format(*e[key]))
                values.extend([f'{e["better"]} / {e["worse"]} / {e["ties"]}', str(e["removed"]),
                               f'{e["trimmed"]:+.7f}', f'{e["unflagged"]:+.7f}'])
                self.assertIn("| " + " | ".join(values) + " |", table)
