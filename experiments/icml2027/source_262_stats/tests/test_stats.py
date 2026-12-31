"""Generated FP32 losses for one two-source training endpoint."""

import json
from math import ldexp
import unittest
from unittest.mock import patch

import numpy as np

import source_262_stats as stats


def blank():
    # Noncontiguous views also exercise the ordering of the final target.
    return {
        name: np.zeros((4, 2, 3, n, 2, 512), dtype=np.float32)[..., ::2]
        for name, n in (("F1", 1), ("F2", 2))
    }


def fixture():
    data = blank()
    histories = {
        "F1": (((8, 5, 5), (8, 7, 6)), ((7, 8, 10), (5, 7, 8))),
        "F2": (((6, 3, 7), (9, 8, 7)), ((5, 6, 6), (8, 6, 9))),
        "F2_first": (((7, 6, 8), (9, 10, 8)), ((6, 5, 7), (7, 5, 9))),
    }
    for name, pointers in histories.items():
        x = data[name[:2]]
        for j, offset in enumerate((0, 2, 5, 8)):
            for i, views in enumerate(pointers):
                x[j, :, :, int(name == "F2_first"), i, :] = (
                    np.array(views)[..., None] + offset / 8 + np.arange(256) / 256
                )
    for x in data.values():
        x.flags.writeable = False
    return data, histories


class SourceStats(unittest.TestCase):
    def test_pointer_reader_and_parent_order(self):
        data, histories = fixture()
        out = stats.summarize(data)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["parents"], out["windows_per_parent"], out["targets"]), (2, 4, 2048))
        self.assertTrue(out["cross_domain"])
        self.assertFalse(out["eligible_for_selection"])
        self.assertEqual(set(out["scores"]), {"on", "off"})
        shift = 15 / 32 + 255 / 512
        for i, pointer in enumerate(("on", "off")):
            scores = out["scores"][pointer]
            self.assertEqual(set(scores), {"F1", "F2", "F2_first", "F2_vs_first", "F2_vs_F1"})
            for name, views in histories.items():
                for k, h in enumerate(("short", "full", "exchanged")):
                    a, b = views[i][0][k] + shift, views[i][1][k] + shift
                    self.assertEqual(scores[name][h], dict(A=a, B=b, mean=(a + b) / 2))
            for name, row in scores.items():
                self.assertEqual(set(row), {"short", "full", "exchanged", "length", "exchange"})
                for cell in row.values():
                    self.assertEqual(set(cell), {"A", "B", "mean"})
                    self.assertEqual(cell["mean"], (cell["A"] + cell["B"]) / 2)
                for source in ("A", "B", "mean"):
                    full = row["full"][source]
                    sign = -1 if "_vs_" in name else 1
                    self.assertEqual(row["length"][source], sign * (row["short"][source] - full))
                    self.assertEqual(
                        row["exchange"][source], sign * (row["exchanged"][source] - full)
                    )

    def test_primary_signs_require_each_parent(self):
        out = stats.summarize(fixture()[0])
        on = out["scores"]["on"]
        self.assertEqual(on["F2"]["length"], dict(A=3, B=1, mean=2))
        self.assertEqual(on["F2"]["exchange"], dict(A=4, B=-1, mean=1.5))
        self.assertEqual(on["F2_vs_first"]["full"], dict(A=3, B=2, mean=2.5))
        self.assertEqual(on["F2_vs_first"]["length"], dict(A=2, B=2, mean=2))
        self.assertEqual(on["F2_vs_first"]["exchange"], dict(A=2, B=1, mean=1.5))
        self.assertEqual(on["F2_vs_F1"]["full"], dict(A=2, B=-1, mean=0.5))
        self.assertEqual(on["F2_vs_F1"]["length"], dict(A=0, B=0, mean=0))
        self.assertEqual(on["F2_vs_F1"]["exchange"], dict(A=4, B=0, mean=2))
        signs = out["signs"]["on"]
        self.assertEqual(signs["F2"]["exchange"], dict(A=1, B=-1, mean=1))
        self.assertEqual(signs["F2"]["both_positive"], dict(A=True, B=False))
        self.assertFalse(signs["F2"]["both_on_each"])
        self.assertTrue(signs["F2_vs_first"]["both_on_each"])
        self.assertFalse(signs["F2_vs_F1"]["both_on_each"])
        self.assertEqual(signs["F2_vs_F1"]["full"], dict(A=1, B=-1, mean=1))
        off = out["scores"]["off"]
        self.assertEqual(off["F2_vs_first"]["length"], dict(A=-2, B=0, mean=-1))
        self.assertEqual(off["F2_vs_first"]["exchange"], dict(A=-2, B=-1, mean=-1.5))
        self.assertEqual(out["signs"]["off"]["F2"]["exchange"], dict(A=0, B=1, mean=1))

    def test_strict_signs_survive_cancellation(self):
        data = blank()
        x = data["F2"]
        tiny = ldexp(1.0, -149)
        for parent in (0, 1):
            x[0, parent, 0, 0, 0, 0] = np.finfo(np.float32).max
            x[1, parent, 1, 0, 0, 1] = np.finfo(np.float32).max
            x[3, parent, parent, 0, 0, 255] = tiny
        out = stats.summarize(data)
        on = out["scores"]["on"]["F2"]
        self.assertEqual(on["short"], on["full"])
        self.assertEqual(on["length"], dict(A=tiny / 1024, B=-tiny / 1024, mean=0.0))
        self.assertEqual(out["signs"]["on"]["F2"]["length"], dict(A=1, B=-1, mean=0))
        self.assertFalse(out["signs"]["off"]["F2"]["both_on_each"])

    def test_recheck_rejects_changed_interaction_or_average(self):
        data, _ = fixture()
        original = stats._row
        for field, key in (("length", "B"), ("short", "mean"), ("exchange", "A")):

            def damaged(native, other=None):
                row = original(native, other)
                if other is not None:
                    row[field][key] += 0.125
                return row

            with (
                patch.object(stats, "_row", damaged),
                self.assertRaisesRegex(ValueError, "disagree"),
            ):
                stats.summarize(data)

    def test_reject_malformed_inputs(self):
        data = blank()
        for bad in (None, {}, dict(F1=data["F1"]), dict(data, H2=data["F2"])):
            with self.assertRaises(ValueError):
                stats.summarize(bad)
        for arm, x in data.items():
            for bad in (
                x[:3],
                x[..., 1:],
                x.swapaxes(1, 2),
                x.astype(np.float64),
                np.ma.array(x),
                data["F1" if arm == "F2" else "F2"],
            ):
                with self.assertRaises(ValueError):
                    stats.summarize(dict(data, **{arm: bad}))
            for bad in (np.inf, np.nan, -0.125):
                broken = x.copy()
                broken.flat[-1] = bad
                with self.assertRaises(ValueError):
                    stats.summarize(dict(data, **{arm: broken}))
