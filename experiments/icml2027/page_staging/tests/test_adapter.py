"""Exactness on prefix splits, diagnostics, forks and native generation."""

import unittest

import torch
from controls import Control, preset
from evaluation import inference
from page_staging.reader import Staged
from resident_cache.tests.test_oracle import TestResidentOracle as _Parity


class StageTest(unittest.TestCase):
    # Reuse the independent field comparator, including logical rather than
    # physical page equality. Do not enumerate its other tests in this suite.
    same = _Parity.same

    def model(self, fam):
        cfg = preset("tiny", fam, layers=2, d_model=16, n_heads=2, kv_heads=2, ffn=32)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(9903)
            base = Control(cfg).eval()
            ids = torch.randint(cfg.text_vocab, (2, 256))
        return base, ids

    @torch.no_grad()
    def test_history(self):
        for f in ["sparse", "hybrid"]:
            for precision in (False, True):
                for k in (1, 2):
                    with (
                        self.subTest(family=f, bf16=precision, k=k),
                        torch.autocast(
                            "cpu", dtype=torch.bfloat16, enabled=precision, cache_enabled=False
                        ),
                    ):
                        ref, x = self.model(f)
                        m = Staged(ref, capacity=256, external=k)
                        a = b = None
                        start = 0
                        for end in (3, 29, 32, 80, 81, 97, 99, 183, 205):
                            d, e = {}, {}
                            y, a = ref.hidden_causal(x[:, start:end], a, diagnostics=d)
                            z, b = m.hidden_causal(x[:, start:end], b, diagnostics=e)
                            self.same(y, z)
                            self.same(a, m.export(b))
                            self.same(d, e)
                            if end == 81:
                                left, right = a, b
                            start = end
                        # Reopen a partial block from an old state, changing suffix and lengths.
                        y, a = ref.hidden_causal(x[:, 81:210].flip(1), left)
                        z, b = m.hidden_causal(x[:, 81:210].flip(1), right)
                        self.same(y, z)
                        self.same(a, m.export(b))
                        self.same(left, m.export(right))
                        self.assertEqual(m.counts["forks"], 4)
                        self.assertTrue(m.meter["reused_slots"] > 0)
                        self.assertTrue(m.meter["new_slots"] > 0)

    @torch.inference_mode()
    def test_served_tails(self):
        for family in ("sparse", "hybrid"):
            with torch.inference_mode(False):
                ref, x = self.model(family)
                child = Staged(ref, capacity=256, external=2)
            with (
                self.subTest(family=family),
                torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            ):
                a = inference.prefill(ref, x[:, :97], (42, 43))
                b = inference.prefill(child, x[:, :97], (42, 43))
                self.same(inference.generate(ref, a, 80), inference.generate(child, b, 80))
                self.same(a.state, child.export(b.state))
                self.assertGreater(child.meter["reused_bytes"], 0)
                self.assertGreater(child.meter["history_write_bytes"], 0)

    def test_scope(self):
        m, _ = self.model("sparse")
        for bad in (-1, 0, 3, True, 1.0):
            with self.assertRaises(ValueError):
                Staged(m, capacity=256, external=bad)
        with self.assertRaises(ValueError):
            Staged(m, capacity=256, external=1, reuse=1)
        dense, _ = self.model("dense")
        with self.assertRaises(ValueError):
            Staged(dense, capacity=256, external=1)


del _Parity
