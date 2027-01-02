"""Generated panels. Independently verify the family and decision rules."""

from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

from prefix_ridge import report as r

ARMS = tuple("ODKTEAPX")
PAIRS = ("OD", "OK", "OT", "OE", "DK", "DT", "DE", "KT", "AT", "PT", "TE", "XT")
DOMAINS = ("English", "Chinese", "math", "QA")


def sample():
    """Dyadic fractions make order-independent reference subtraction exact."""
    rng = np.random.default_rng(811)
    i, j = np.indices((64, 256))
    base = 2. + (i % 4) / 8 + j / 2048
    loss, hit = {}, {}
    for k, arm in enumerate(ARMS):
        level = (14, 12, 10, 8, 7, 10, 11, 4)[k]
        p = (.36, .43, .5, .6, .64, .52, .54, .73)[k]
        loss[arm] = base + level / 32 + rng.integers(-7, 8, (64, 1)) / 1024
        hit[arm] = rng.random((64, 256)) < p
        # A tied document can still have many individual hit transitions.
        loss[arm][0] = base[0]
        hit[arm][0] = (j[0] + k) % 2 == 0
    return loss, hit


def reference(docs):
    """Resample via document multiplicities rather than expanding gains per draw."""
    rng = np.random.Generator(np.random.PCG64(177313))
    draws = np.empty((20000, len(PAIRS)))
    batch = 250
    for start in range(0, len(draws), batch):
        chosen = rng.integers(0, 16, size=(batch, 4, 16))
        ix = chosen * 4 + np.arange(4)[None, :, None] + np.arange(batch)[:, None, None] * 64
        counts = np.bincount(ix.ravel(), minlength=batch * 64).reshape(batch, 64)
        draws[start:start + batch] = counts @ docs / 64
    sd = draws.std(axis=0, ddof=1)
    z = abs(draws - docs.mean(axis=0)) / sd
    return sd, np.percentile(draws, [2.5, 97.5], axis=0), np.percentile(z.max(axis=1), 95)


def digest(record):
    clean = {key: value for key, value in record.items() if key != "sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


class PrefixRidgeReport(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loss, cls.hit = sample()
        cls.s = r.summarize(cls.loss, cls.hit)

    def test_independent_bands_counts_and_orientation(self):
        self.assertEqual((r.ARMS, r.PAIRS), (ARMS, PAIRS))
        self.assertNotEqual(self.s["loss"]["critical"], self.s["hit"]["critical"])
        for metric, panel in (("loss", self.loss), ("hit", self.hit)):
            family = self.s[metric]
            self.assertEqual([family[k] for k in ("documents", "targets", "draws", "seed")],
                             [64, 16384, 20000, 177313])
            levels = {a: panel[a].mean(axis=1) for a in ARMS}
            docs = np.column_stack([levels[a] - levels[b] for a, b in PAIRS])
            if metric == "hit":
                docs *= -1
            sd, pointwise, critical = reference(docs)
            self.assertAlmostEqual(family["critical"], critical, places=11)
            labels = [f"{a}->{b}" for a, b in PAIRS]
            self.assertEqual([x["label"] for x in family["effects"]], labels)
            for i, row in enumerate(family["effects"]):
                a, b = PAIRS[i]
                self.assertEqual((row["left"], row["right"]), (a, b))
                self.assertFalse(row["descriptive"])
                v = docs[:, i]
                self.assertEqual(row["mean"], v.mean())
                self.assertAlmostEqual(row["sd"], sd[i], places=12)
                limits = v.mean() + np.array([-1, 1]) * critical * sd[i]
                np.testing.assert_allclose(row["pointwise"], pointwise[:, i], rtol=0, atol=1e-14)
                np.testing.assert_allclose(row["simultaneous"], limits, rtol=0, atol=1e-13)
                for j, d in enumerate((*DOMAINS, None)):
                    sub = row["by_domain"][d] if d else row
                    idx = slice(j, None, 4) if d else slice(None)
                    x = v[idx]
                    if d:
                        self.assertEqual(row["domains"][d], x.mean())
                    self.assertEqual([sub[k] for k in ("wins", "ties", "losses")],
                                     [(x > 0).sum(), (x == 0).sum(), (x < 0).sum()])
                    if metric == "hit":
                        first, last = panel[a][idx], panel[b][idx]
                        self.assertEqual(sub["transitions"], dict(gains=(last & ~first).sum(),
                                                                  losses=(first & ~last).sum()))
                    else:
                        self.assertNotIn("transitions", sub)

    def test_levels_json_and_render(self):
        self.assertEqual(self.s["protocol"], "MAIN-PREFIX-RIDGE")
        self.assertEqual(self.s["sha256"], digest(self.s))
        self.assertEqual(self.s["decisions"], dict(priority="T", extra_memory_history=True))
        for arm in ARMS:
            row = self.s["readers"][arm]
            for j, d in enumerate((*DOMAINS, None)):
                sub = row["domains"][d] if d else row
                idx = slice(j, None, 4) if d else slice(None)
                x, y = self.loss[arm][idx], self.hit[arm][idx]
                self.assertEqual(sub["documents"], len(x))
                self.assertEqual(sub["targets"], x.size)
                self.assertEqual(sub["nll"], x.mean())
                self.assertEqual(sub["hits"], y.sum())
                self.assertEqual(sub["hit_rate"], y.mean())
        # No identifiers or per-document vectors survive, even for noncontiguous views.
        restored = json.loads(json.dumps(self.s, sort_keys=True, allow_nan=False))
        self.assertIsNone(r.validate(restored))
        text = r.render(restored)
        self.assertEqual(text, r.render(self.s))
        self.assertIn("Rescues / regressions", text)
        self.assertIn("P retains the full neural history and original S search", text)
        self.assertIn("Development priority is **T**", text)
        for a, b in PAIRS:
            self.assertEqual(text.count(f"| {a}->{b} |"), 2)
        views = [{a: np.asfortranarray(panel[a]) for a in reversed(ARMS)}
                 for panel in (self.loss, self.hit)]
        self.assertEqual(r.summarize(*views), self.s)

    def test_mixed_and_fixed_contrasts(self):
        # A and T have identical predictions. This blocks T, leaving K eligible.
        loss = dict(self.loss, A=self.loss["T"], P=self.loss["T"])
        hit = dict(self.hit, A=self.hit["T"], P=self.hit["T"])
        s = r.summarize(loss, hit)
        self.assertEqual(s["decisions"], dict(priority="K", extra_memory_history=False))
        for metric in ("loss", "hit"):
            self.assertEqual([e["label"] for e in s[metric]["effects"] if e["descriptive"]],
                             ["A->T", "P->T"])
        # Vary by domain only. Even large positive improvements have no bootstrap spread.
        i, j = np.indices((64, 256))
        loss = {a: 4. - k * (i % 4 + 1) / 16 for k, a in enumerate(ARMS)}
        hit = {a: j < k * (i % 4 + 1) for k, a in enumerate(ARMS)}
        fixed = r.summarize(loss, hit)
        self.assertEqual(fixed["decisions"], dict(priority="O", extra_memory_history=False))
        self.assertFalse(any(fixed["material"].values()))
        for metric in ("loss", "hit"):
            self.assertIsNone(fixed[metric]["critical"])
            for e in fixed[metric]["effects"]:
                self.assertTrue(e["descriptive"])
                self.assertEqual(e["pointwise"], [e["mean"]] * 2)
                self.assertEqual(e["simultaneous"], [e["mean"]] * 2)
        self.assertIn("undefined because all contrasts are descriptive", r.render(fixed))
        fixed["loss"]["effects"][0]["pointwise"][0] -= .2
        fixed["sha256"] = digest(fixed)
        with self.assertRaises(ValueError):
            r.validate(fixed)

    def test_decision_boundaries_and_exploratory_isolation(self):
        # Exercise the decision function directly so the exact 0.01 boundary and zero
        # interval limits are tested without a bootstrap rounding assumption.
        def decision(*, below=(), fixed=(), zero=(), harm=(), descriptive_hit=False):
            loss, hit = [], []
            for a, b in PAIRS:
                p = a + b
                mean = float(np.nextafter(.01, 0)) if p in below else .01
                loss.append(dict(label=f"{a}->{b}", mean=mean, descriptive=p in fixed,
                                 simultaneous=[0. if p in zero else .005, .015]))
                upper = -.001 if p in harm else 0.
                hit.append(dict(descriptive=descriptive_hit, simultaneous=[-.02, upper]))
            return r._decide(dict(effects=loss), dict(effects=hit))[1]

        self.assertEqual(decision(), dict(priority="T", extra_memory_history=True))
        self.assertEqual(decision(below=("OD", "OK", "DK", "DE", "OE", "TE", "XT")),
                         decision())
        for contrast in ("OT", "DT", "KT", "AT"):
            for key in ("below", "fixed", "zero", "harm"):
                self.assertEqual(decision(**{key: (contrast,)})["priority"], "K")
            self.assertEqual(decision(harm=(contrast,), descriptive_hit=True), decision())
        self.assertEqual(decision(harm=("PT",)), dict(priority="T", extra_memory_history=False))
        for contrast in ("OK", "DK"):
            self.assertEqual(decision(zero=("OT", contrast))["priority"], "O")

    def test_realized_hit_harm_blocks_t(self):
        hit = dict(self.hit, T=np.zeros((64, 256), bool))
        result = r.summarize(self.loss, hit)
        self.assertFalse(result["material"]["O->T"])
        self.assertEqual(result["decisions"], dict(priority="K", extra_memory_history=False))

    def test_bad_panels(self):
        good = self.loss["O"]
        bad = (good.astype(np.float32), good[1:], good[:, :-1], good.reshape(-1),
               np.ma.array(good, mask=False), -good, np.full_like(good, np.inf),
               np.full_like(good, np.nan), np.full_like(good, np.finfo(float).max))
        for value in bad:
            with self.assertRaises(ValueError):
                r.summarize(dict(self.loss, O=value), self.hit)
        for value in (self.hit["K"].astype(np.int8), self.hit["K"].T,
                      np.ma.masked_array(self.hit["K"], mask=True)):
            with self.assertRaises(ValueError):
                r.summarize(self.loss, dict(self.hit, K=value))
        with self.assertRaises(ValueError):
            r.summarize({k: v for k, v in self.loss.items() if k != "P"}, self.hit)
        with self.assertRaises(ValueError):
            r.summarize(self.loss, dict(self.hit, extra=self.hit["K"]))

    def test_tampering(self):
        corrupt = deepcopy(self.s)
        corrupt["loss"]["effects"][0]["pointwise"][0] -= 1.
        with self.assertRaises(ValueError):
            r.validate(corrupt)
        # Rehash to exercise independent consistency checks as well as digest checks.
        for path, value in [
            (("protocol",), "another study"),
            (("readers", "D", "nll"), 9.),
            (("readers", "D", "domains", "QA", "documents"), 15),
            (("readers", "D", "hits"), True),
            (("decisions", "priority"), "O"),
            (("decisions", "extra_memory_history"), 1),
            (("material", "K->T"), False),
            (("hit", "seed"), 1),
            (("loss", "draws"), 999),
            (("hit", "effects", 0, "transitions", "losses"), 0),
            (("loss", "effects", 1, "label"), "K->O"),
            (("loss", "effects", 1, "by_domain", "math", "wins"), 17),
            (("loss", "effects", 2, "mean"), -0.01),
            (("loss", "effects", 3, "domains", "QA"), 0.0),
            (("loss", "effects", 4, "simultaneous"), [-.1, .1]),
            (("hit", "effects", 6, "descriptive"), True),
            (("hit", "effects", 7, "pointwise"), [-1.1, .1]),
            (("hit", "effects", 8, "pointwise"), [.1, -.1]),
            (("hit", "effects", 9, "transitions", "gains"), -3),
            (("hit", "effects", 10, "identifiers"), [0]),
            (("hit", "critical"), None),
            (("loss", "effects"), self.s["loss"]["effects"][:-1]),
            (("hit", "effects", 11), None),
        ]:
            summary = deepcopy(self.s)
            item = summary
            for k in path[:-1]:
                item = item[k]
            item[path[-1]] = value
            summary["sha256"] = digest(summary)
            with self.subTest(path=path), self.assertRaises(ValueError):
                r.render(summary)
