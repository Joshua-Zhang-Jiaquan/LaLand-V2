"""Small CPU archive and launch-limit checks. No distributed work starts here."""

import json
import math
from pathlib import Path
from unittest import TestCase

from replay_distributed import ARMS, CELLS, guard, source


class Checks(TestCase):
    def test_decimal_limits(self):
        self.assertEqual(guard(10_749_999_999, starting=True), 10_749_999_999)
        self.assertEqual(guard(13_450_000_000, starting=False), 13_450_000_000)
        for n, start in ((0, True), (True, False), (10_750_000_000, True), (13_450_000_001, False)):
            with self.assertRaises(ValueError):
                guard(n, starting=start)

    def test_two_rank_receipt(self):
        here = Path(__file__).resolve().parents[1]
        report = json.loads((here / "cpu.json").read_bytes())
        previous = json.loads((here.parent / "replay_budget/cpu.json").read_bytes())
        self.assertEqual(report["source"], source())
        self.assertEqual((report["ranks"], report["backend"]), (2, "gloo"))
        self.assertEqual(set(report["readers"]), set(ARMS))
        for arm, r in report["readers"].items():
            self.assertEqual(set(r["paths"]), set(CELLS))
            self.assertEqual(len(r["reference"]), 2)
            self.assertEqual(len({v["trajectory"] for v in r["paths"].values()}), 1)
            for cell, v in r["paths"].items():
                self.assertEqual(v["hook_rows"], [[[1], [1]], [[1], [1]]])
                counts = previous["cpu_bfloat16"][arm]["work"][cell]
                e = dict(
                    ce=sum(x["ce"] for x in counts.values()),
                    entries=sum(x["segment"] for x in counts.values()),
                )
                if cell != "native":
                    e.update(casts=8, layouts=e["entries"])
                self.assertEqual(v["calls"], e)

            for i, d in enumerate(r["reference"], 1):
                self.assertEqual(d["step"], i)
                self.assertEqual(d["post"]["step"], i)
                self.assertEqual(len(set(d["first_local"])), 2)
                self.assertEqual(len(set(d["accumulated"])), 2)
                self.assertNotEqual(d["post"]["gradients"], d["pre_clip"])
                self.assertGreater(d["norm"], 1)
                self.assertAlmostEqual(d["clipped_norm"], 1, places=5)
                self.assertAlmostEqual(d["coefficient"], 1 / (d["norm"] + 1e-6), places=6)
                a, b = d["rank_inputs"]["norms"]
                corr = d["rank_inputs"]["cosine"]
                self.assertTrue(min(a, b) > 0 and abs(corr) <= 1)
                expected = math.sqrt(a * a + b * b + 2 * a * b * corr) / 2
                self.assertTrue(math.isclose(expected, d["norm"], rel_tol=2e-6))
                self.assertTrue(0 < d["rank_inputs"]["gradient_bytes"] < 64 * 2**20)
