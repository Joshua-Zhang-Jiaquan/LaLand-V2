from pathlib import Path
import tempfile
import unittest
import torch
from adaptive_postings.unigram import reader
from cycle_four import model
from distant_sums import custody
from one_index.tests.test_reader import tokens
from relay_transfer import run


class TestNeural(unittest.TestCase):
    def test_blind_call(self):
        for arm in ("F1", "F2"):
            torch.manual_seed(42)
            native = model.make(arm, "tiny").eval()
            variant = reader.view(native)
            x = tokens()[:, :192]
            record = run.respond(native, variant, x)
            self.assertEqual(set(record), {"address", "eligible", "predictions"})
            self.assertTrue(record["eligible"])
            self.assertEqual(record["address"], [2, 6])
            for p in record["predictions"].values():
                self.assertTrue(0.0 <= p["confidence"] <= 1.0)
                self.assertEqual(len(p["ids"]), 4)
            self.assertEqual(record, run.respond(native, variant, x))
            other = run.respond(native, variant, tokens()[:, :224])
            self.assertFalse(other["eligible"])
            self.assertEqual(
                other["predictions"]["actual"], other["predictions"]["intermediate"]
            )
            self.assertEqual(
                other["predictions"]["actual"], other["predictions"]["reversed"]
            )
            with self.assertRaises(ValueError):
                run.respond(native, variant, x.repeat(2, 1))

    def test_incomplete_or_gapped(self):
        self.assertEqual(len(run.FILES), 241)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            custody.emit(p / run.FILES[0], {})
            _, receipt = run.snapshot(p, None, True)
            with self.assertRaises(ValueError):
                run.snapshot(p, receipt.hexdigest(), False)
            custody.emit(p / run.FILES[2], {})
            with self.assertRaises(ValueError):
                run.snapshot(p, receipt.hexdigest(), True)
