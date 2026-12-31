"""Generated CPU updates only. Confirm the controls and reproduce the checked report."""

import json
from pathlib import Path
import unittest

import torch
from state_tile import production
from state_tile.probe import _check, metrics, run
from stream_outer import geometry


class Checks(unittest.TestCase):
    def test_contrasts(self):
        x = torch.tensor([1.0, -3.0])
        m = metrics(x, -x)
        self.assertAlmostEqual(m["cosine"], -1.0)
        self.assertEqual(
            (m["norm_ratio"], m["relative_l2"], m["sign_flips"], m["max_abs"]), (1, 2, 2, 6)
        )
        z = metrics(x * 0, x)
        self.assertIsNone(z["relative_l2"])
        self.assertIsNone(z["cosine"])
        for bad in (x[:1], x * float("nan")):
            with self.assertRaises(ValueError):
                metrics(x, bad)

    def test_isolation(self):
        _check("tiny", 1056, 512, 2, 512)
        with self.assertRaises(ValueError):
            geometry.check("tiny", 1056, 512, 2, 512)
        for args in (
            ("200m", 1056, 512, 2, 512),
            ("tiny", 1056, 256, 2, 512),
            ("tiny", 1056, 512, 2, 13),
        ):
            with self.assertRaises(ValueError):
                _check(*args)

    def test_work(self):
        for width in (131072, 262144, 524288):
            before, after = (production(width, t) for t in (256, 512))
            saved = width // 256 * 6
            self.assertEqual(after["saved_per_pass"], saved)
            self.assertEqual(after["fp32_logit_bytes"], 2 * before["fp32_logit_bytes"])
            for key in ("forward", "replay"):
                self.assertEqual(before[key] - after[key], saved)
            self.assertEqual([n - saved for n in before["derivatives"]], after["derivatives"])
        for args in ((65536, 256), (524288, 256.0), (524288, 1024)):
            with self.assertRaises(ValueError):
                production(*args)

    def test_generated(self):
        actual = run()
        for arm in ("D2", "P2"):
            panel = actual["students"][arm]
            for k, n in (("128", 27), ("256", 15), ("512", 9)):
                series = panel["measurements"][k]
                self.assertEqual(
                    series["ordinary"]["work"],
                    dict(derivatives=n, forward=n, replay=n, targets=3168),
                )
                self.assertEqual(
                    series["sparse"]["work"], dict(derivatives=2, forward=3, replay=3, targets=11)
                )
                self.assertGreater(series["norm_before_clip"], 1)
                self.assertGreater(series["ordinary"]["output_edge_vs_whole"]["changed"], 0)
            for contrast in panel["contrasts"].values():
                self.assertEqual(contrast["sparse"]["gradient"]["changed"], 0)
                self.assertGreater(contrast["ordinary"]["gradient"]["changed"], 0)
                self.assertGreater(contrast["update"]["changed"], 0)
        # Exact local reproduction on the documented CPU build.
        path = Path(__file__).parents[1] / "summary.json"
        self.assertEqual(
            json.dumps(actual, indent=2, sort_keys=True, allow_nan=False) + "\n", path.read_text()
        )
