"""Synthetic checks for the longitudinal comparison. No model or corpus access."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

import fixed_131 as f
from window_gain import TRIALS


def fake(width, arm, step):
    def stats(v):
        return {"nll": v, "first": v / 2}

    index = f.ARMS.index(arm)
    gain = (step - f.BASE) / 1024 * (index + 1) / 8
    ordinary = []
    for d in f.STRATA:
        for i in range(64):
            ordinary.append(
                dict(
                    domain=d,
                    id=i,
                    source="a" * 64,
                    suffix="b" * 64,
                    tokens=256,
                    bytes=400,
                    span=16384,
                )
            )

    constructed, trials = [], []
    for d in f.DOMAINS:
        for i in range(20):
            item = dict(domain=d, id=i, source=f"{width+i:064x}", span=width)
            # For each step the short predictions are invariant across caps.
            score = 4.0 + (0.125 if d == "english" else 0)
            constructed.append(
                dict(
                    **item,
                    suffix="7" * 64,
                    tokens=256,
                    bytes=400,
                    short=stats(score),
                    long=stats(score - gain - width / f.WIDTH / 16),
                )
            )
            yes = int(i < (2 if step == f.BASE else 9))
            trial = dict.fromkeys(TRIALS, 0)
            trial.update(latest=yes, stale=1 - yes, exact=1)
            trials.append(dict(**item, gap=5000, **trial))
    return dict(constructed=constructed, trials=trials, rows=ordinary)


def fixture(stop):
    fixed, extra = {}, {}
    for k in f.grid(stop):
        fixed[k] = {a: fake(f.WIDTH, a, k) for a in f.ARMS}
        if f.STEPS[k] != f.WIDTH:
            extra[k] = {a: fake(f.STEPS[k], a, k) for a in f.ARMS}
    return fixed, extra


class TestFixed(TestCase):
    def test_paired_effects(self):
        step = 11650
        d = f.report(*fixture(step), step)
        self.assertEqual(set(d["changes"]), {"10882-11650", "11394-11650"})
        group = d["families"]["10882-11650"]["F"]
        self.assertTrue(group["absolute_and_change"])
        self.assertTrue(group["two_read_advantage_and_change"])
        expected = {
            "absolute": 0.25,
            "change": 0.1875,
            "advantage": 0.09375,
            "interaction": 0.09375,
        }
        for name, val in expected.items():
            z = group["contrasts"][name]
            self.assertAlmostEqual(z["mean"], val)
            np.testing.assert_allclose(z["band95"], [val, val])
        change = d["changes"]["10882-11650"]["F2"]
        self.assertAlmostEqual(change["nll_4k"]["all"]["mean"], 0)
        self.assertAlmostEqual(change["nll_131k"]["all"]["mean"], 0.1875)
        self.assertAlmostEqual(change["nll_131k"]["first"]["mean"], 0.09375)
        self.assertAlmostEqual(change["nll_131k"]["later"]["mean"], 0.1875 * 31.5 / 31)
        self.assertEqual(
            change["revision"]["all"]["transitions"],
            [[4, 0, 0], [14, 22, 0], [0, 0, 0]],
        )
        self.assertEqual(change["revision"]["english"]["learned"], 7)
        self.assertAlmostEqual(d["adjacent"]["10882"]["H2"]["all"]["mean"], 0.03125)
        self.assertAlmostEqual(d["adjacent"]["11650"]["H1"]["all"]["mean"], 0.0625)

    def test_interim_excludes_future(self):
        d = f.report(*fixture(11394), 11394)
        self.assertEqual(set(d["families"]), {"10882-11394"})
        self.assertEqual(set(d["adjacent"]), {"10882"})
        with self.assertRaises(ValueError):
            f.report(*fixture(11650), 11394)
        with self.assertRaises(ValueError):
            f.grid(11778)

    def test_pairing_and_simultaneous_band(self):
        w = f.draws()
        a = np.arange(40).reshape(2, 20).astype(float) / 20 - 3.0
        b = a + 0.125
        c = a + 0.25
        d = a + 0.75
        out = f.contrasts(a, b, c, d, w)
        self.assertFalse(out["absolute_supported"])
        self.assertGreater(out["radius"], 0)
        target = d.reshape(-1)
        expected = (w[0] @ target[:20] + w[1] @ target[20:]) / 2
        self.assertAlmostEqual(
            out["radius"], np.quantile(abs(expected - target.mean()), 0.95)
        )
        compare = out["contrasts"]["interaction"]
        np.testing.assert_allclose(compare["ci95"], [0.375, 0.375])
        self.assertLess(compare["band95"][0], compare["ci95"][0])
        self.assertEqual(compare["positive"], 40)

    def test_reject_crossed_panels(self):
        fixed, extra = fixture(11394)
        anchor = fixed[10882]["F1"]
        after = fixed[11394]["F1"]
        for p, field, value in (
            ("trials", "gap", 3),
            ("constructed", "source", "1" * 64),
            ("rows", "bytes", 107),
            ("constructed", "suffix", "c" * 64),
            ("constructed", "span", 65536),
            ("trials", "domain", "chinese"),
        ):
            other = deepcopy(after)
            other[p][0][field] = value
            with self.subTest(panel=p, field=field), self.assertRaises(ValueError):
                f.matched(anchor, other)
        old = extra[10882]["F1"]
        for p, field in (("constructed", "short"), ("rows", "bytes")):
            other = deepcopy(old)
            other[p][0][field] = 6.0
            with self.assertRaises(ValueError):
                f.adjacent(anchor, other, 65536)
        after["trials"][0].update(latest=1, stale=1)
        with self.assertRaises(ValueError):
            f.edits(anchor, after)

    def test_reject_bad_losses(self):
        for bad in (0.0, float("inf"), float("nan"), 1, 200.0):
            packet = fake(f.WIDTH, "F2", 11394)
            packet["constructed"][0]["long"]["first"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                f.view(packet, "long")


class TestPublic(TestCase):
    def test_render_and_reject_changed_effect(self):
        import fixed_131.table as t

        for step in (11394, 11650):
            d = f.report(*fixture(step), step)
            t.check_results(d, step)
            text = "\n".join(t.lines(dict(results=d, step=step)))
            self.assertIn(f"{step:,}", text)
            self.assertIn("interaction", text)
            original = d["families"][f"10882-{step}"]["F"]
            original["contrasts"]["interaction"]["band95"][1] += 0.005
            with self.assertRaises(ValueError):
                t.check_results(d, step)
