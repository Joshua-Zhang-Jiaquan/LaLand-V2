"""Exercise the integration boundary and check the exact address-cost formula."""

import unittest
import torch

from positive_online import Prefix
from positive_online.stream import sample, traces
from positive_online.accounting import inventory
from positive_tile import TiledPrefix
from positive_tile.benchmark import compare, cuts
from positive_tile.accounting import ROUTES


class Runtime(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def test_original_trace(self):
        for base, new in zip(traces(256, 64), cuts(256, 64, "uniform"), strict=True):
            self.assertEqual(base[:2], new[:2])
            for a, b in zip(base[2:], new[2:], strict=True):
                self.assertTrue(torch.equal(a, b))

    def test_comparison(self):
        for kind in ROUTES:
            outcome = compare(16, 8, kind, True, dim=4, chunk=4, tile=3, repeats=4)
            self.assertEqual(outcome["checks"]["online"]["gradient_max_l2"], 0)
            for k, record in outcome["checks"].items():
                self.assertEqual(len(record["total_samples_ms"]), 4)
                self.assertGreater(record["live_saved_views"], 0)

    def test_summary_identity(self):
        k, v, f, w = sample(19, 4, True)
        reference = Prefix(chunk=4).append(k, v, forget=f, write=w)
        for name in ("batch", "factor"):
            trial = TiledPrefix(chunk=4, mode=name).append(k, v, forget=f, write=w)
            self.assertEqual(inventory(reference), inventory(trial))
            for r, t in zip(reference.roots, trial.roots, strict=True):
                self.assertTrue(torch.equal(r.summary.state, t.summary.state))
                self.assertTrue(torch.equal(r.summary.decay, t.summary.decay))

    def test_immutable_saved_views(self):
        k, v = sample(7, 4, False)
        out = TiledPrefix().append(k, v).read(torch.tensor([6])).state.sum()
        with torch.no_grad():
            v.add_(1)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(out, k)

    def test_empty_queries_and_exact_only(self):
        for name in ("batch", "factor"):
            data = sample(9, 4, True)
            k, v, f, w = data
            prefix = TiledPrefix(chunk=4, mode=name).append(k, v, forget=f, write=w)
            bank = prefix.partition(torch.tensor([0, 0]))
            self.assertEqual(bank.work["unique_locals"], 0)
            for loss in (bank.state.sum(), bank.keys.sum() + bank.values.sum()):
                for g in torch.autograd.grad(loss, data, retain_graph=True):
                    self.assertEqual(int(g.count_nonzero()), 0)

    def test_bf16_and_reordered_ids(self):
        for mode in ("batch", "factor"):
            k, v, f, w = sample(19, 4, True)
            k, v = k.detach().bfloat16().requires_grad_(), v.detach().bfloat16().requires_grad_()
            p = TiledPrefix(chunk=8, tile=3, mode=mode).append(k, v, forget=f, write=w)
            chosen = torch.tensor([[[3, 0], [0, 3], [3, 0], [3, 0]]])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = p.partition(torch.tensor([7, 7, 7, 7]), chosen)
            self.assertEqual(out.state.dtype, torch.float32)
            self.assertEqual(out.keys.dtype, torch.bfloat16)
            self.assertEqual(out.work["partials"], 4)
            self.assertEqual(out.work["unique_locals"], 2)
            self.assertTrue(torch.equal(out.ids[:, :, 1:], chosen))
            self.assertTrue(torch.equal(out.state[:, 0], out.state[:, 1]))
            for t, g in zip(
                (k, v, f, w), torch.autograd.grad(out.state.sum(), (k, v, f, w)), strict=True
            ):
                self.assertTrue(torch.isfinite(g).all())
                self.assertEqual(g.dtype, t.dtype)
                self.assertEqual(int(g[:, 7:].count_nonzero()), 0)

    def test_wrong_config(self):
        for kwargs in (dict(mode="bad"), dict(tile=0), dict(chunk=0)):
            with self.assertRaises(ValueError):
                TiledPrefix(**kwargs)
        with self.assertRaises(ValueError):
            TiledPrefix().read(torch.tensor([0]))
        k, v = sample(6, 2, False)
        p = TiledPrefix().append(k, v)
        for ids in ([2, 2], [4, 3], [5, 3], [-2, 0]):
            with self.assertRaises(ValueError):
                p.read(torch.tensor([5]), torch.tensor([[ids]]))
