"""Compare the recurrence to an explicit token-by-token definition."""

import math
import unittest

import torch
from reference import pair_policy, paired_surrogate, prepare, read


def direct(k, v, log_decay, w, ids, q, active, values, log_c):
    """Use products of future decays and exclude selected rows before summing."""

    def phi(x):
        return torch.cat((x.softmax(-1), (-x).softmax(-1)), -1) * math.sqrt(
            x.size(-1) / 2
        )

    exact = (q @ active.T / math.sqrt(k.size(1))).exp()
    num, den = exact @ values, exact.sum(-1, keepdim=True)
    for i in range(len(k)):
        if i in ids:
            weight = (q @ k[i] / math.sqrt(k.size(1))).exp()
        else:
            survival = log_decay[i + 1 :].exp().prod(dim=0)
            weight = log_c.exp() * w[i] * (phi(q) @ (phi(k[i]) * survival))
        num = num + weight[:, None] * v[i]
        den = den + weight[:, None]
    return num / den


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def compare(self, n, keep, dtype, unit=False):
        def rand(*dims):
            return torch.randn(*dims, dtype=dtype)

        d = 5
        args = (
            rand(n, d),
            rand(n, 3),
            torch.zeros(n, 2 * d, dtype=dtype) if unit else -rand(n, 2 * d).abs() / 16,
            torch.ones(n, dtype=dtype) if unit else rand(n).sigmoid(),
            rand(4, d),
            rand(6, d),
            rand(6, 3),
            rand(4),
        )
        k, v, decay, w, q, ak, av, scale = (a.requires_grad_() for a in args)
        ids = torch.tensor(keep, dtype=torch.long)
        plan = prepare(k, v, decay, w, ids)
        result = read(plan, q, ak, av, scale)
        target = direct(k, v, decay, w, keep, q, ak, av, scale)
        tol = 1e-10 if dtype == torch.double else 3e-5
        torch.testing.assert_close(result, target, atol=tol, rtol=tol)
        if 0 < len(keep) < n:
            probe = rand(*result.shape)
            actual = torch.autograd.grad(result, args, probe)
            expect = torch.autograd.grad(target, args, probe)
            for a, b in zip(actual, expect):
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        # Plan is immutable. Use it for another query without a new prefix pass.
        torch.testing.assert_close(
            read(plan, -q, ak, av, scale),
            direct(k, v, decay, w, keep, -q, ak, av, scale),
            atol=tol,
            rtol=tol,
        )

    def test_correction_and_gradients(self):
        for dtype in (torch.float64, torch.float32):
            self.compare(64, list(range(48, 64)) + list(range(16)), dtype)

    def test_additive_limit(self):
        self.compare(12, [8, 2], torch.float64, True)

    def test_empty_and_full(self):
        for n, keep in [(0, []), (5, []), (5, list(range(5)))]:
            self.compare(n, keep, torch.float64)

    def test_invalid_and_future_ids(self):
        for ids in ([1, 1], [3], [-1]):
            with self.assertRaises(ValueError):
                prepare(
                    torch.ones(3, 2),
                    torch.ones(3, 1),
                    torch.zeros(3, 4),
                    torch.ones(3),
                    torch.tensor(ids),
                )

    def test_cancellation_and_replay(self):
        k = torch.zeros(64, 2)
        v = torch.ones(64, 3)
        d = torch.full((64, 4), -math.log(2.0))
        w = torch.ones(64)
        selected = torch.arange(16, 64)
        # 48 half-life steps erase the residual in FP32 subtraction.
        with self.assertRaises(ArithmeticError):
            prepare(k, v, d, w, selected)
        replay = prepare(k, v, d, w, selected, exclude_on_write=True)
        expected = (1.0 - 2.0**-16) * 2.0**-48
        torch.testing.assert_close(
            replay.remaining,
            torch.full_like(replay.remaining, expected),
            atol=0.0,
            rtol=1e-5,
        )

    def test_policy(self):
        z = torch.randn(1, 5, dtype=torch.float64, requires_grad=True)
        pairs, lp = pair_policy(z, torch.tensor([[True, True, False, True, True]]))
        self.assertEqual(len(pairs), 10)
        self.assertEqual(int(lp.isfinite().sum()), 6)
        torch.testing.assert_close(lp.exp().sum(), z.new_tensor(1.0))
        cost = torch.rand(10, 4, dtype=z.dtype)
        ref = cost[:1]
        expected = (lp.exp() * cost.mean(-1)).sum()
        sampled = sum(
            lp[0, i].exp().detach()
            * paired_surrogate(lp, torch.tensor([i]), cost[i : i + 1], ref)
            for i in range(10)
            if lp[0, i].isfinite()
        )
        torch.testing.assert_close(
            torch.autograd.grad(expected, z, retain_graph=True)[0],
            torch.autograd.grad(sampled, z)[0],
        )
        with self.assertRaises(ValueError):
            pair_policy(z, torch.tensor([[False, True, False, False, False]]))


if __name__ == "__main__":
    unittest.main()
