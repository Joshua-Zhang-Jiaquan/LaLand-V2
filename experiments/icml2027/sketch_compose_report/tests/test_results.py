"""Generated prefixes, paired contrasts and a document-frequency bootstrap."""

from copy import deepcopy
import json
import unittest

import numpy as np

from history_profile import bucket
from sketch_compose_report import PAIRS, PATHS, _checks, render, summarize, validate

NAMES = "LL LS LF LR GL GS GF GR C X B T".split()
N = 64 * 256
DOMAINS = ("English", "Chinese", "math", "QA")
GROUPS = ("inside", "boundary", "far", "unseen")


def fixture():
    doc, col = np.indices((64, 256))
    categories = np.empty((64, 256), np.uint8)
    # A subset of previously seen targets fall just across the 4K boundary.
    for i in range(64):
        ids = np.zeros(16384, np.uint32)
        ids[-256:] = np.arange(1, 257)
        for j, token in enumerate(ids[-256:]):
            lag = (256, 256, 256, 256, 4096, 4096, 8192, None)[(i + j) % 8]
            if lag:
                ids[16128 + j - lag] = token
        categories[i] = bucket(ids)
    base = 3. + doc / 512 + col / 2048
    step = (64 + doc) / 16384 + (col % 5) / 131072
    scales = (9, 8, 6, 3, 4, 2, 1, 0, 5, -1, -2, -3)
    loss = {name: base + m * step for name, m in zip(NAMES, scales)}
    loss["LR"][categories == 3] = (base - 2 * step)[categories == 3]
    hit = {k: (doc + 3 * col + j) % 13 < 4 + j % 5 for j, k in enumerate(NAMES)}
    return loss, hit, categories


def reference(loss, membership):
    pairs = ("LL-GL LS-GS LF-GF LR-GR GL-GR GS-GF GF-GR "
             "C-GR GR-X GR-B GR-T").split()
    vectors = [(loss[a] - loss[b]).mean(1) for a, b in (k.split("-") for k in pairs)]
    delta = loss["LR"] - loss["GR"]
    for code in (2, 3):
        vectors.append((delta * (membership == code)).sum(1) / 256)
    vectors.append((delta - loss["LF"] + loss["GF"]).mean(1))
    return np.stack(vectors, axis=1)


def oracle(documents):
    # Resample stratum frequencies in small blocks to bound temporary storage.
    rng = np.random.default_rng(177313)
    boot = np.empty((20000, 14))
    for start in range(0, len(boot), 200):
        slots = rng.integers(16, size=(200, 4, 16))
        counts = np.empty((200, 64))
        for j in range(16):
            counts[:, j * 4:j * 4 + 4] = (slots == j).sum(2)
        boot[start:start + 200] = (counts @ documents) / 64.
    mean = documents.mean(0)
    sd = boot.std(axis=0, ddof=1)
    critical = np.percentile(np.max(np.abs((boot - mean) / sd), axis=1), 95)
    point = np.percentile(boot, [2.5, 97.5], axis=0).T
    return critical, point, np.column_stack((mean - critical * sd, mean + critical * sd))


class Compose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit, cls.groups = fixture()
        for panel in [*cls.loss.values(), *cls.hit.values(), cls.groups]:
            panel.setflags(write=False)
        cls.summary = summarize(cls.loss, cls.hit, cls.groups)

    def test_single_joint_family(self):
        self.assertEqual(list(PATHS), NAMES)
        self.assertEqual(len(PAIRS), 11)
        self.assertTrue(all(self.summary["checks"].values()))
        docs = reference(self.loss, self.groups)
        q, pointwise, joint = oracle(docs)
        self.assertAlmostEqual(self.summary["critical"], q, places=11)
        self.assertEqual(len(self.summary["effects"]), 14)
        for j, row in enumerate(self.summary["effects"]):
            x = docs[:, j]
            self.assertAlmostEqual(row["mean"], x.mean(), places=14)
            self.assertTrue(np.allclose(row["pointwise"], pointwise[j], atol=1e-13, rtol=0))
            self.assertTrue(np.allclose(row["simultaneous"], joint[j], atol=1e-13, rtol=0))
            for i, domain in enumerate(DOMAINS):
                self.assertAlmostEqual(row["domains"][domain], x[i::4].mean(), places=14)
            self.assertEqual((row["wins"], row["ties"], row["losses"]),
                             (int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())))

    def test_levels_and_group_denominators(self):
        for row in self.summary["losses"]:
            k = row["path"]
            self.assertEqual(row["correct"], int(self.hit[k].sum()))
            self.assertAlmostEqual(row["mean"], self.loss[k].mean())
            for i, domain in enumerate(DOMAINS):
                self.assertEqual(row["by_domain"][domain], int(self.hit[k][i::4].sum()))
        for row in self.summary["effects"][:11]:
            a, b = row["left"], row["right"]
            diff = self.loss[a] - self.loss[b]
            change = self.hit[b].astype(int) - self.hit[a]
            self.assertEqual(row["fixed"], int((change == 1).sum()))
            self.assertEqual(row["broken"], int((change == -1).sum()))
            for i, name in enumerate(GROUPS):
                selected = self.groups == i
                g = row["groups"][name]
                self.assertEqual(g["targets"], selected.sum())
                self.assertEqual(g["gain"], diff[selected].mean())
                self.assertEqual(g["contribution"], diff[selected].sum() / N)
                self.assertEqual(g["fixed"], int((change[selected] == 1).sum()))
                self.assertEqual(g["broken"], int((change[selected] == -1).sum()))
        rows = self.summary["effects"]
        for j, name in [(11, "far"), (12, "unseen")]:
            ref = rows[3]["groups"][name]
            self.assertEqual(rows[j]["mean"], ref["contribution"])
            self.assertNotEqual(rows[j]["mean"], ref["gain"])
        self.assertGreater(rows[11]["mean"], 0.)
        self.assertLess(rows[12]["mean"], 0.)

    def test_constant_strata_and_empty_groups(self):
        x = {k: np.full((64, 256), 3.) for k in NAMES}
        x["LR"] += (np.arange(64)[:, None] % 4 + 1) / 32.
        r = summarize(x, self.hit, np.zeros_like(self.groups))
        self.assertIsNone(r["critical"])
        self.assertFalse(any(r["checks"].values()))
        self.assertTrue(all(t["descriptive"] for t in r["effects"]))
        self.assertEqual(r["effects"][11]["ties"], 64)
        self.assertIsNone(r["effects"][3]["groups"]["far"]["gain"])
        self.assertIn("Beyond 4,096 (0)", render(r))

    def test_decision_boundaries(self):
        rows = [dict(mean=.01, simultaneous=[.001, .019], descriptive=False) for _ in range(14)]
        rows[6]["mean"] = .002
        self.assertTrue(all(_checks(rows).values()))
        for row, key in ((4, "complementary"), (5, "complementary"), (7, "feedback"),
                         (8, "calibrated"), (4, "distant"), (12, "distant"),
                         (9, "retains_X"), (10, "retains_B"), (11, "retains_T")):
            changed = deepcopy(rows)
            target = changed[row - 1]
            target["descriptive"] = True
            self.assertFalse(_checks(changed)[key])
            target["descriptive"] = False
            target["simultaneous"] = [.001, .05] if key.startswith("retains") else [0., .019]
            self.assertFalse(_checks(changed)[key])
        rows[3]["mean"] -= 1.e-8
        rows[6]["mean"] -= 1.e-8
        rows[7]["mean"] -= 1.e-8
        self.assertFalse(_checks(rows)["complementary"])
        self.assertTrue(_checks(rows)["distant"])
        self.assertFalse(_checks(rows)["feedback"])
        self.assertFalse(_checks(rows)["calibrated"])

    def test_reject_incomplete_inputs(self):
        x, h, m = self.loss, self.hit, self.groups
        for bad in [x["LR"].astype(np.float32), x["LR"].T, np.full(m.shape, -1.),
                    np.full(m.shape, np.nan), np.ma.masked_array(x["LR"], mask=False)]:
            with self.assertRaises(ValueError):
                summarize({**x, "LR": bad}, h, m)
        with self.assertRaises(ValueError):
            summarize(x, {**h, "C": h["C"].astype(np.uint8)}, m)
        with self.assertRaises(ValueError):
            summarize({k: x[k] for k in NAMES[:-1]}, h, m)
        for bad in (np.full_like(m, 4), m.astype(np.int8), m[:, :1]):
            with self.assertRaises(ValueError):
                summarize(x, h, bad)

    def test_render_and_validate(self):
        r = self.summary
        text = render(r)
        self.assertEqual(text, render(json.loads(json.dumps(r, sort_keys=True, allow_nan=False))))
        self.assertIn("14 | (LR − GR) − (LF − GF)", text)
        self.assertIn("| Gain on distant repeats | 4 and 12 |", text)
        self.assertIn("Beyond 4,096 (2,048)", text)
        for path, value in [(("effects", 3, "fixed"), 0),
                            (("effects", 5, "domains", "English"), 0.),
                            (("effects", 11, "group"), "boundary"),
                            (("effects", 12, "simultaneous"), [0., .1]),
                            (("effects", 13, "left"), "LF − GF"),
                            (("checks", "feedback"), False)]:
            copy = deepcopy(r)
            node = copy
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate(copy)
