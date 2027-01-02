"""Generated histories and a document-count bootstrap independent of the reducer."""

import json
import unittest

import numpy as np

from crossed_history import PAIRS, PATHS, _checks, render, summarize
from history_profile import bucket


DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")
NAMES = ("N4 C4 C4_16 L4 S4 R4 A4 N16 C16 L16 S16 R16 A16 LX SX RL AL RA AA RP AP").split()
CONTRASTS = ("L4-LX S4-SX R4-RL A4-AL RL-RA AL-AA RP-RA AP-AA "
             "RL-R16 RA-R16 C4_16-RL SX-RL").split()


def fixture():
    i, j = np.indices((64, 256))
    z = 3 + i / 512 + j / 1024
    step = (128 + i) / 8192 + j / 131072
    loss = {k: z + (m + 1) * step for m, k in enumerate(NAMES)}
    loss.update(L4=z + step, LX=z + step / 2, S4=z + 2 * step, SX=z + step,
                R4=z + 2 * step, RL=z.copy(), RA=z - step, RP=z - step / 4,
                R16=z - step / 4, C4_16=z - step / 2, A4=z + (i % 3 - 1) * step,
                AL=z.copy(), AA=z - step / 2, AP=z + step / 4)
    hit = {k: (i + 3 * j + m) % 11 < 4 + m % 5 for m, k in enumerate(NAMES)}

    # One known 16K sequence yields all four buckets. Include exactly 4096
    # positions back on the outside of the crop and a much earlier match.
    ids = np.zeros(16384, dtype=np.uint32)
    ids[-256:] = np.arange(1, 257)
    for col, token in enumerate(ids[-256:]):
        if col % 4 != 3:
            ids[16128 + col - (256, 4096, 8192)[col % 4]] = token
    labels = bucket(ids)
    np.testing.assert_array_equal(labels, np.arange(256) % 4)
    categories = np.stack([np.roll(labels, row) for row in range(64)])
    return loss, hit, categories


def oracle(docs):
    rng = np.random.Generator(np.random.PCG64(177313))
    boot = np.empty((20_000, 12))
    for i in range(0, 20_000, 250):
        selected = 4 * rng.integers(16, size=(250, 4, 16)) + np.arange(4)[None, :, None]
        cells = 64 * np.arange(250)[:, None, None] + selected
        counts = np.bincount(cells.ravel(), minlength=250 * 64).reshape(250, 64)
        boot[i:i + 250] = counts @ docs / 64
    mean, sd = docs.mean(0), boot.std(axis=0, ddof=1)
    quantile = np.quantile(np.max(np.abs(boot - mean) / sd, axis=1), .95)
    return (quantile, np.quantile(boot, [.025, .975], axis=0).T,
            np.stack((mean - quantile * sd, mean + quantile * sd), axis=1))


class CrossedHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = fixture()
        for x in [*cls.args[0].values(), *cls.args[1].values(), cls.args[2]]:
            x.setflags(write=False)
        cls.s = summarize(*cls.args)

    def test_paths_and_draws(self):
        self.assertEqual(PATHS, tuple(NAMES))
        self.assertEqual(PAIRS, tuple(tuple(k.split("-")) for k in CONTRASTS))
        s, loss = self.s, self.args[0]
        self.assertEqual((s["seed"], s["draws"], s["targets"]), (177313, 20000, 16384))
        rows = s["effects"]
        self.assertEqual([(e["left"], e["right"]) for e in rows], list(PAIRS))
        docs = np.stack([(loss[a] - loss[b]).mean(axis=1) for a, b in PAIRS], axis=1)
        q, point, band = oracle(docs)
        self.assertAlmostEqual(s["critical"], q, places=12)
        np.testing.assert_array_equal([e["mean"] for e in rows], docs.mean(0))
        np.testing.assert_allclose([e["pointwise"] for e in rows], point, atol=1e-14, rtol=0)
        np.testing.assert_allclose([e["simultaneous"] for e in rows], band, atol=1e-14, rtol=0)
        self.assertTrue(all(s["checks"].values()))
        self.assertEqual([rows[3][k] for k in ("wins", "ties", "losses")], [21, 21, 22])

    def test_scores_and_domains(self):
        loss, hit, _ = self.args
        self.assertEqual([r["path"] for r in self.s["losses"]], NAMES)
        for row in self.s["losses"]:
            k = row["path"]
            self.assertEqual(row["mean"], loss[k].mean())
            self.assertEqual(row["correct"], np.count_nonzero(hit[k]))
            for i, d in enumerate(DOMAINS):
                self.assertEqual(row["domains"][d], loss[k][i::4].mean())
                self.assertEqual(row["by_domain"][d], int(hit[k][i::4].sum()))
        self.assertGreater(self.s["losses"][2]["correct"], 0)

    def test_changes_and_group_contributions(self):
        loss, hit, labels = self.args
        for row, (a, b) in zip(self.s["effects"], PAIRS, strict=True):
            net = loss[a] - loss[b]
            gain = hit[b].astype(int) - hit[a].astype(int)
            for i, name in enumerate((*DOMAINS, None)):
                view = slice(None) if name is None else slice(i, None, 4)
                sub = row if name is None else row["by_domain"][name]
                mean = row["mean"] if name is None else row["domains"][name]
                delta, turns, groups = net[view], gain[view], labels[view]
                self.assertEqual(mean, delta.mean())
                self.assertEqual(sub["fixed"], int((turns == 1).sum()))
                self.assertEqual(sub["broken"], int((turns == -1).sum()))
                self.assertEqual(sub["wins"], int((delta.sum(1) > 0).sum()))
                self.assertEqual(sub["ties"], int((delta.sum(1) == 0).sum()))
                self.assertEqual(sub["losses"], int((delta.sum(1) < 0).sum()))
                for j, group in enumerate(GROUPS):
                    x = sub["groups"][group]
                    active = groups == j
                    self.assertEqual(x["targets"], int(active.sum()))
                    self.assertEqual(x["contribution"], np.where(active, delta, 0).mean())
                    self.assertEqual(x["gain"], delta[active].mean())
                    self.assertEqual(x["fixed"], int((turns[active] == 1).sum()))
                    self.assertEqual(x["broken"], int((turns[active] == -1).sum()))

    def test_materiality_is_distinct_from_alignment(self):
        loss, hit, labels = fixture()
        v, step = loss["RL"], loss["RL"] - loss["RA"]
        loss.update(R4=v + step / 8, RA=v - step / 4, RP=v + step / 4,
                    R16=v - 4 * step, SX=v + step / 8)
        s = summarize(loss, hit, labels)
        self.assertEqual(s["checks"], dict(local_history=False, retains_full=False,
                                           archive=False, alignment=True, beyond_lexical=False))
        for j in (2, 4, 11):
            self.assertGreater(s["effects"][j]["simultaneous"][0], 0)
        loss.update(RA=v - step, RP=v - 2 * step)
        checks = summarize(loss, hit, labels)["checks"]
        self.assertTrue(checks["archive"])
        self.assertFalse(checks["alignment"])

    def test_strict_check_boundaries(self):
        rows = [dict(mean=.01, simultaneous=[.001, .019], descriptive=False) for _ in PAIRS]
        rows[8]["simultaneous"][1] = .05
        checks = _checks(rows)
        self.assertTrue(checks["local_history"] and checks["archive"] and checks["beyond_lexical"])
        self.assertFalse(checks["retains_full"])
        rows[8]["simultaneous"][1] = .049999
        rows[4]["simultaneous"][0] = 0.
        checks = _checks(rows)
        self.assertTrue(checks["retains_full"])
        self.assertFalse(checks["archive"] or checks["alignment"])
        rows[4]["simultaneous"][0] = .001
        rows[6]["descriptive"] = True
        checks = _checks(rows)
        self.assertTrue(checks["archive"])
        self.assertFalse(checks["alignment"])

    def test_descriptive_only_and_empty_groups(self):
        loss, hit, labels = fixture()
        for k in PATHS:
            loss[k] = np.tile(loss[k][:4], (16, 1))
        labels.fill(0)
        s = summarize(loss, hit, labels)
        self.assertTrue(all(r["descriptive"] for r in s["effects"]))
        self.assertIsNone(s["critical"])
        self.assertFalse(any(s["checks"].values()))
        self.assertEqual(s["effects"][0]["groups"]["far"],
                         dict(targets=0, gain=None, contribution=0., fixed=0, broken=0))
        self.assertIn("†", render(s))
        self.assertIn("—", render(s))

    def test_invalid_panels(self):
        loss, hit, labels = self.args
        for panel, other in ((loss, hit), (hit, loss)):
            first = panel["C4_16"]
            for bad in (first[:, :-1], first.astype(np.float32), np.ma.array(first), first.tolist()):
                args = (dict(panel, C4_16=bad), other)
                with self.assertRaises(ValueError):
                    summarize(*(args if panel is loss else args[::-1]), labels)
            for wrong in (dict(panel, extra=first), {k: v for k, v in panel.items() if k != "C4_16"}):
                args = (wrong, other)
                with self.assertRaises(ValueError):
                    summarize(*(args if panel is loss else args[::-1]), labels)
        for v in (-1., np.nan, np.inf):
            changed = loss["N16"].copy()
            changed[-1, -1] = v
            with self.assertRaises(ValueError):
                summarize(dict(loss, N16=changed), hit, labels)
        for m in (labels + 1, labels.astype(np.int16), labels[:-1], np.ma.array(labels)):
            with self.assertRaises(ValueError):
                summarize(loss, hit, m)

    def test_strict_json_and_markdown(self):
        out = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        text = render(out)
        self.assertEqual(text, render(self.s))
        for a, b in PAIRS:
            self.assertIn(f"{a} − {b}", text)
        self.assertIn("C4_16", text)
        self.assertIn("Fixed / broken", text)
        self.assertIn("20,000", text)
        self.assertNotIn("None", text)


if __name__ == "__main__":
    unittest.main()
