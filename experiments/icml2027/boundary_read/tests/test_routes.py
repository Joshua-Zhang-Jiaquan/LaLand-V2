"""Generated data only. Test bounded search, labels, archive scope and interrupted receipts."""

import tempfile
import unittest
from pathlib import Path

import torch

from architecture import archive
from boundary_read import routes, measure, worker
from ops.controller import save
from query_multiprobe import lookup
from data import sha


class Decisions(unittest.TestCase):
    @torch.inference_mode()
    def test_refresh_uses_the_same_legal_pages(self):
        gen = torch.Generator().manual_seed(1212)
        table = torch.randn(384, 32, generator=gen)
        planes = archive.projections(32, 2026, "cpu")
        prompt = torch.randint(384, (16352,), generator=gen)
        before, _, keys, _ = lookup._first(table, planes, prompt[:-32])
        original = before["exact"].ranked[:2]
        for chosen in (0, 520, 1018):
            prompt[-16:] = prompt[chosen * 16 : chosen * 16 + 16]
            pairs = routes.rank(table, planes, prompt, original)
            self.assertEqual(pairs["native"], original)
            self.assertEqual(pairs["full"][0], chosen)
            self.assertTrue(all(max(pair) < len(keys) - 1 for pair in pairs.values()))
            self.assertEqual(tuple(pairs), routes.LIVE)
        with self.assertRaises(ValueError):
            routes.rank(table, planes, prompt, original[::-1])
        with self.assertRaises(ValueError):
            routes.rank(table, planes, prompt[:-1], original)

    def test_oracle_companion_and_wrap(self):
        self.assertEqual(routes.oracles((77, 10), 77), dict(evidence=(77, 10), wrong=(94, 10)))
        self.assertEqual(
            routes.oracles((16, 1018), 1018), dict(evidence=(1018, 1017), wrong=(16, 1017))
        )
        self.assertEqual(
            routes.oracles((997, 998), 1010), dict(evidence=(1010, 997), wrong=(8, 997))
        )
        for bad in ((0, 0), (0, 1019), (True, 2), (-1, 4)):
            with self.assertRaises(ValueError):
                routes.oracles(bad, 7)
        with self.assertRaises(ValueError):
            routes.oracles((11, 12), True)

    def test_labels_cannot_change_predictions(self):
        key = dict(language="english", target=10)
        choices = {name: (0, 1) for name in routes.LIVE}
        choices.update(routes.oracles((0, 1), 10))
        ids = torch.tensor([2, 1, 0, 3])
        logits = torch.tensor([0.0, 0.0, 2.0, 0.0])
        raw = {name: (pair, ids, logits) for name, pair in choices.items()}
        a = measure.grade(raw, ids)
        b = measure.grade(raw, ids.flip(0))
        self.assertEqual(a["full"]["ids"], b["full"]["ids"])
        self.assertLess(a["native"]["nll"], b["native"]["nll"])
        row = dict(key=key, intact=a, removed=measure.grade(raw, ids))
        info = measure.unpack(row, key, ids, 4)
        self.assertEqual(info["intact"]["full"]["exact"], 1)
        self.assertEqual(info["removed"]["wrong"]["hit"], 0)
        row["removed"]["cube"]["nll"] += 0.01
        with self.assertRaises(ValueError):
            measure.unpack(row, key, ids, 4)

    def test_private_receipt_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "private"
            with worker.exclusive(folder, True):
                with self.assertRaises(BlockingIOError):
                    with worker.exclusive(folder, False):
                        self.fail("Duplicate writer")
                source = dict(slot=37)
                path = folder / "progress.json"
                save(path, dict(rows=[{}], seconds=1.0, source=source))
                pin = sha(path)
                self.assertEqual(worker.proof(folder, source, pin)["rows"], [{}])
                with self.assertRaises(ValueError):
                    worker.proof(folder, dict(slot=38), pin)
                stamp = folder / "complete.json"
                save(stamp, dict(source=source, progress=pin))
                with self.assertRaises(ValueError):
                    worker.terminal(folder, source, sha(stamp))
                save(path, dict(rows=[{}] * 40, seconds=2.0, source=source))
                with self.assertRaises(ValueError):
                    worker.proof(folder, source, pin)
                save(stamp, dict(source=source, progress=sha(path)))
                self.assertEqual(len(worker.terminal(folder, source, sha(stamp))["rows"]), 40)
            with self.assertRaises(FileExistsError):
                with worker.exclusive(folder, True):
                    self.fail("Reused output")
