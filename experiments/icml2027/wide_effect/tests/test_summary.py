import json
import unittest
from unittest import mock

import numpy as np

from wide_effect import summarize
from window_gain.progression import effects


def panels(arms=("F1", "F2", "H1", "H2")):
    # Different slopes across documents make unpaired changes detectable.
    def panel(arm, now):
        k = ("F1", "F2", "H1", "H2").index(arm) + 1
        records = []
        for d, domain in enumerate(("english", "chinese", "math", "qa")):
            for i in range(64):
                pos = d * 64 + i
                x = (pos + 1) / 256
                large = 5 + k * x / 32 - now * k * x / 8
                short = large + 1 / 8 + k * x / 8 + now * k * x / 16
                records.append(
                    dict(
                        domain=domain,
                        id=i,
                        span=16384,
                        bytes=500 + pos,
                        tokens=256,
                        source=f"{pos+1:064x}",
                        suffix=f"{pos+257:064x}",
                        short=dict(nll=short, first=short + k * x / 8),
                        long=dict(nll=large, first=large - now * k * x / 16),
                    )
                )
        return records

    return tuple({a: panel(a, now) for a in arms} for now in (1, 0))


class TestSummary(unittest.TestCase):
    def test_all_arms_and_slot_reconstruction(self):
        current, anchor = panels()
        result = summarize(current, anchor)
        self.assertEqual(result["progression_checked"], 18)
        self.assertEqual(result["targets"], dict(all=65536, first=2048, later=63488))
        self.assertNotIn(current["F1"][0]["source"], json.dumps(result, allow_nan=False))
        all_, first, later = (result["effects"][s] for s in ("all", "first", "later"))
        self.assertIn("H1_vs_F2_context_change", all_)
        for name in all_:
            self.assertAlmostEqual(
                32 * all_[name]["mean"], first[name]["mean"] + 31 * later[name]["mean"]
            )

        # Independently project the first-slot losses onto progression's ordinary score.
        def project(panel):
            return [
                {width: {"nll": r[width]["first"]} for width in ("short", "long")} for r in panel
            ]

        projected = effects({a: (None, project(anchor[a]), project(current[a])) for a in current})
        for name, cell in projected.items():
            self.assertAlmostEqual(cell["mean"], first[name]["mean"])
            np.testing.assert_allclose(cell["ci95"], first[name]["ci95"], atol=2e-12)

    def test_pair_and_paired_change(self):
        for family in "FH":
            arms = (family + "1", family + "2")
            pair = arms[1] + "_vs_" + arms[0]
            r = summarize(*panels(arms))
            self.assertEqual(r["progression_checked"], 0)
            self.assertEqual(r["arms"], list(arms))
            data = r["effects"]["all"]
            self.assertNotIn("H1_vs_F2", data)
            x = np.arange(1, 257, dtype=float) / 256
            base = x if family == "F" else 3 * x
            contrasts = {
                pair + "_anchor": -x / 32,
                pair: 3 * x / 32,
                pair + "_change": x / 8,
                pair + "_context": 3 * x / 16,
                pair + "_anchor_context": x / 8,
                pair + "_context_change": x / 16,
                arms[0] + "_since_profile": base / 8,
                arms[0] + "_4K_since_profile": base / 16,
                arms[0] + "_context_change": base / 16,
            }
            for name, vals in contrasts.items():
                cell = data[name]
                self.assertAlmostEqual(cell["mean"], vals.mean())
                for j, d in enumerate(("english", "chinese", "math", "qa")):
                    self.assertAlmostEqual(cell["by_domain"][d], vals.reshape(4, 64)[j].mean())
            # Direct document gathers, no bootstrap frequency matrix.
            rng = np.random.default_rng(42)
            means = (
                sum(
                    v[rng.integers(64, size=(10000, 64))].mean(axis=1)
                    for v in (x / 8).reshape(4, 64)
                )
                / 4
            )
            np.testing.assert_allclose(
                data[pair + "_change"]["ci95"], np.quantile(means, [0.025, 0.975]), atol=2e-12
            )
            self.assertAlmostEqual(
                r["effects"]["first"][pair + "_change"]["mean"], 3 * x.mean() / 16
            )

    def test_foreign_or_malformed(self):
        for names in ((), ("F2",), ("F2", "H1"), ("F1", "F2", "H2"), ("Q1", "Q2")):
            with self.assertRaises(ValueError):
                summarize(dict.fromkeys(names), dict.fromkeys(names))
        current, anchor = panels(("F1", "F2"))
        with self.assertRaises(ValueError):
            summarize(current, {"F1": anchor["F1"]})
        with self.assertRaises(ValueError):
            summarize(current, dict(anchor, F1=anchor["F1"][:-1]))
        for field, bad in (
            ("bytes", 502),
            ("span", 65536),
            ("tokens", 255),
            ("domain", "math"),
            ("id", 1),
            ("id", False),
            ("suffix", "a" * 64),
            ("source", "b" * 64),
            ("long", {}),
        ):
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                with mock.patch.dict(current["F1"][0], {field: bad}):
                    summarize(current, anchor)
        for key, bad in (
            ("first", float("nan")),
            ("first", float("inf")),
            ("first", -1),
            ("first", 999),
            ("nll", False),
            ("nll", float("-inf")),
            ("background", float("nan")),
            ("accuracy", 1.5),
        ):
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                with mock.patch.dict(anchor["F1"][0]["short"], {key: bad}):
                    summarize(current, anchor)

    def test_disagreement_with_progression(self):
        with mock.patch("wide_effect.reference", return_value={}), self.assertRaises(ValueError):
            summarize(*panels())
