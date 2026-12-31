"""Synthetic fixtures only. No scorer, checkpoint, or private files."""

import base64
import unittest

import numpy as np

from . import PAIRS, decompose, reconstruct
from .__main__ import compare, pair


class Check(unittest.TestCase):
    def test_interactions(self):
        # Three singleton effects, a two-way bonus and a three-way penalty.
        x = np.array([16, 15, 14, 7, 13, 12, 11, 7], dtype=float)
        v = decompose(x)
        self.assertEqual([v[k] for k in ("linear", "sparse", "pointer")], [3, 4, 2])
        self.assertEqual(v["total"], 9)
        self.assertEqual(
            [v["without_" + k] for k in ("linear", "sparse", "pointer")], [4, 5, 0]
        )

    def test_cancel_paired_nuisance(self):
        # Opposite member effects cancel within each pair. Large pair variation
        # cancels only when the same pair is used for both widths in every draw.
        x = np.full((PAIRS, 2, 2, 8, 2, 256), 256.0)
        n = np.full((PAIRS, 2, 2, 2, 256), 128, dtype="<f4")
        n[:, 0] -= 64
        n[:, 1] += 64
        x[:, :, :, 1::2] -= np.arange(PAIRS)[:, None, None, None, None, None]
        x[:, :, 1, 1::2, :, ::32] -= 32
        out, old, worst = reconstruct(x, n)
        self.assertEqual(old["live"]["all"]["mid"]["ci95"], [128, 128])
        self.assertEqual(old["live"]["all"]["gain_16"]["ci95"], [0, 0])
        self.assertTrue(out["linear_length_criterion_met"])
        self.assertEqual(worst, 0)
        for part, gain in (("all", 1), ("first", 32), ("later", 0)):
            self.assertEqual(
                out["attribution"]["live_extra"][part]["linear"]["ci95"], [gain, gain]
            )
        self.assertEqual(
            out["attribution"]["live_16384"]["all"]["linear"]["by_domain"],
            {"en": 7.5, "zh": 19, "math": 30.5, "qa": 46.5},
        )
        x[0, 0, 0, 4, 1, 0] += 1
        with self.assertRaisesRegex(ValueError, "pointer leakage"):
            reconstruct(x, n)

    def test_archive(self):
        addresses = np.tile([0, 1], (2, 2, 8)).tolist()
        item = dict(
            index=0,
            checked=True,
            worst=0.0,
            addresses=addresses,
            values=base64.b64encode(bytes(2 * 2 * 8 * 2 * 256 * 8)).decode(),
            native=base64.b64encode(bytes(2 * 2 * 2 * 256 * 4)).decode(),
        )
        pair(0, item)
        for invalid in (1, -1, (16384 - 256) // 16 - 1):
            addresses[0][0][0] = invalid
            with self.assertRaisesRegex(ValueError, "page"):
                pair(0, item)

    def test_strict_metadata(self):
        for invalid in (1, "true", 1.0):
            with self.assertRaises(ValueError):
                compare({"decision": True}, {"decision": invalid})
        with self.assertRaises(ValueError):
            compare([float("nan")], [0.0])
        self.assertEqual(compare({"a": [1.5, -2.0]}, {"a": [1.5, -2.25]}), 0.25)


class TestStudyBinding(unittest.TestCase):
    def test_unknown_window_and_prior(self):
        from .__main__ import STUDY, binding

        for step in (True, 8954.0, 10883, 11394):
            with self.assertRaises(ValueError):
                binding({}, STUDY[8954], step)
        for a, b in ((8954, 10882), (10882, 8954)):
            with self.assertRaisesRegex(ValueError, "wrong prior"):
                binding({}, STUDY[a], b)
