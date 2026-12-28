"""CPU tests of byte storage, rounding, gradients and the exposed work dtype."""

import math
import unittest

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

import low_precision as lp
from check_low_precision import case, oracle, packed


class DtypeAudit(TorchDispatchMode):
    """Check the visible operator outputs. Backend registers are outside this audit."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for x in tree_leaves(out):
            if (
                isinstance(x, torch.Tensor)
                and x.is_floating_point()
                and x.dtype != torch.bfloat16
            ):
                raise AssertionError(f"{func} returned {x.dtype}")
        return out


class TestLowPrecision(unittest.TestCase):
    def test_plan_and_read(self):
        data = case(257, 32, 42, 0.001)
        with DtypeAudit():
            plan, out = packed(data)
            self.assertTrue(
                all(x.dtype == torch.int8 for x in tree_leaves((plan, out)))
            )
            self.assertEqual(plan.nbytes(), 5408)
            torch.testing.assert_close(
                out.unpack(), lp.training_read(*data), rtol=0, atol=0
            )
        golden = oracle([a.double() if a.is_floating_point() else a for a in data])
        self.assertLess((out.unpack() - golden).norm() / golden.norm(), 0.05)

    def test_checkpoints(self):
        data = case(129, 8, 43, 0.02)
        with DtypeAudit(), lp.byte_checkpoints():
            for a in data:
                a.requires_grad_(a.is_floating_point())
            out = lp.training_read(*data)
            out.square().sum().backward()
            for a in data:
                if a.is_floating_point():
                    self.assertEqual(a.grad.dtype, torch.bfloat16)
                    self.assertTrue(a.grad.isfinite().all())

    def test_surviving_mass(self):
        k = torch.zeros(64, 2, dtype=lp.WORK)
        v = torch.ones(64, 3, dtype=lp.WORK)
        d = torch.full((64, 4), -math.log(2), dtype=lp.WORK)
        w = torch.ones(64, 1, dtype=lp.WORK)
        plan = lp.prepare_packed(
            lp.pack(k), lp.pack(v), lp.pack_decay(d), lp.pack(w), torch.arange(16, 64)
        )
        expected = (1 - 2**-16) * 2**-48
        error = (plan.mass.unpack().double() / expected - 1).abs().max()
        self.assertLess(error, 0.01)

    def test_empty_prefix_and_all_exact(self):
        for n in [0, 1, 17, 48]:
            data = case(n, 8, 42, 0.1)
            plan, out = packed(data)
            self.assertFalse(plan.mass.data.any())
            self.assertTrue(out.unpack().isfinite().all())

    def test_packing_and_rejections(self):
        for x in [torch.ones(2), torch.tensor([float("nan")], dtype=lp.WORK)]:
            with self.assertRaises(ValueError):
                lp.pack(x)
        d = list(case(64, 8, 3, 0.01))
        for ids in [[0, 0], [64], [-1]]:
            d[4] = torch.tensor(ids)
            with self.assertRaises(ValueError):
                packed(d)

    def test_router(self):
        scores = torch.tensor([[1.0, 0.5, 2.0, 3.0]], dtype=lp.WORK)
        valid = torch.tensor([[True, True, True, False]])
        with DtypeAudit():
            pair, p = lp.route(lp.pack(scores), valid)
            self.assertEqual(pair.tolist(), [[0, 2]])
            self.assertEqual(p.data.dtype, torch.int8)
            self.assertTrue((p.data[:, [2, 4, 5]] == 0).all())
            self.assertLess(abs(p.unpack().sum().item() - 1), 0.02)


if __name__ == "__main__":
    unittest.main()
