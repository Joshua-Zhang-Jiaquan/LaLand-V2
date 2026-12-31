import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from distant_sums.custody import emit, consume
from remote_cues import summary as s
from remote_cues.__main__ import TOTAL, FILES, reconcile, snapshot


def example(group=0, extra=0.0):
    a = torch.ones((1, 8, 3, 32, 2), dtype=torch.float64)
    a[:, :, 0, :, 0] = 5.0 + extra
    a[:, :, 1:, :, 0] = 4.0
    a[:, :, 1, 0, 0] += 0.5
    a[:, :, 2, 0, 0] += 0.5
    if group:
        a[:, 0, 2, :, 0] += 1.5
        a[:, 0, 2, :, 1] += 0.75
    return s.packed(
        torch.tensor([[group] + [0] * 7]),
        torch.tensor([[bool(group)] + [False] * 7]),
        a,
    )


class SummaryTest(unittest.TestCase):
    def test_stratification(self):
        rows = [example(1 if i < 9 else 2, float(i // 59)) for i in range(TOTAL)]
        out = s.describe(rows)
        self.assertEqual(out["cue"]["blocks"], 9)
        self.assertIsNone(out["cue"]["mean"]["address"]["interval"])
        self.assertIsNone(out["cue"]["mean"]["address"]["domains"]["math"])
        self.assertEqual(out["local"]["blocks"], 7 * TOTAL)
        self.assertEqual(out["local"]["replacements"], 0)
        self.assertEqual(out["other_remote"]["documents"], TOTAL - 9)
        self.assertEqual(
            out["other_remote"]["first"]["address"]["interval"], [1.5, 1.5]
        )
        all_ = out["all"]
        self.assertEqual(all_["first"]["context"]["estimate"], 2.0)
        self.assertEqual(all_["first"]["context"]["interval"], [2.0, 2.0])
        self.assertEqual(all_["mean"]["address"]["estimate"], 1.5 / 8)
        self.assertEqual(all_["mean"]["pointer_difference"]["estimate"], 0.75 / 8)
        self.assertEqual(
            all_["mean"]["context"]["estimate"],
            all_["mean"]["address"]["estimate"] + all_["mean"]["remaining"]["estimate"],
        )
        self.assertEqual(all_["mean"]["context"]["domains"]["math"], 3.0 - 0.5 / 32)
        native = reconcile(rows, [[6.5, 4.0]] * TOTAL)
        self.assertEqual(native["short"]["mean_difference"], 0.0)
        self.assertEqual(native["short"]["mean_absolute"], 1.0)
        self.assertEqual(native["full"]["max_absolute"], 0.5 / 32)

    def test_integrity(self):
        row = example()
        s.checked(row)
        for path, wrong in (
            (["group", 0], 1),
            (["changed", 0], 1),
            (["first", 1, 1, 0], 7.0),
            (["mean", 3, 0, 0], np.nan),
            (["mean", 0, 1, 1], -1.0),
        ):
            clone = copy.deepcopy(row)
            dest = clone
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = wrong
            with self.assertRaises(ValueError):
                s.checked(clone)
        with self.assertRaises(ValueError):
            s.describe([row] * (TOTAL - 1))

    def test_resume(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            h = hashlib.sha256()
            for i in range(2):
                p = folder / FILES[i]
                emit(p, {"i": i})
                consume(h, p)
            receipt = h.hexdigest()
            self.assertEqual(snapshot(folder, receipt, False)[0][-1], {"i": 1})
            for pin, replay in ((None, False), ("0" * 64, False), (receipt, True)):
                with self.assertRaises(ValueError):
                    snapshot(folder, pin, replay)
            emit(folder / FILES[3], {})
            with self.assertRaises(ValueError):
                snapshot(folder, receipt, False)
            (folder / FILES[3]).unlink()
            (folder / FILES[1]).write_text("{}\n")
            with self.assertRaises(ValueError):
                snapshot(folder, receipt, False)
