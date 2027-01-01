"""Generated scores and logical ranks only. No process groups or model data."""

from itertools import permutations
import math
from unittest import TestCase

import torch

from paired_objective.loss import distributed_loss, quartet_loss


def reference(x):
    """Enumerate absolute assignment scores and subtract the true score at the end."""
    scores = torch.stack(
        [sum(x[..., i, j] for i, j in enumerate(p)) for p in permutations(range(4))], -1
    )
    return torch.logsumexp(scores, dim=-1) - x.diagonal(dim1=-2, dim2=-1).sum(-1)


class Quartet(TestCase):
    def test_noncontiguous_batch_and_derivative(self):
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(2, 3, 4, 4, generator=gen, dtype=torch.float64)
        x = x.transpose(-2, -1).requires_grad_()
        self.assertFalse(x.is_contiguous())
        trial = quartet_loss(x)
        expected = reference(x)
        self.assertEqual(trial.shape, (2, 3))
        self.assertEqual(trial.dtype, torch.float64)
        weights = torch.randn(2, 3, generator=gen, dtype=x.dtype)
        grad = torch.autograd.grad(trial, x, weights)[0]
        direct = torch.autograd.grad(expected, x, weights)[0]
        torch.testing.assert_close(trial, expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(grad, direct, rtol=1e-12, atol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(quartet_loss, (x[0, 0],)))

    def test_uniform_and_additive_bias_invariance(self):
        uniform = torch.zeros(4, 4, dtype=torch.float64, requires_grad=True)
        loss = quartet_loss(uniform)
        self.assertEqual(loss.shape, ())
        self.assertAlmostEqual(loss.detach().item(), math.log(24), places=14)
        (grad,) = torch.autograd.grad(loss, uniform)
        torch.testing.assert_close(
            grad, 0.25 - torch.eye(4, dtype=uniform.dtype), rtol=1e-13, atol=1e-13
        )
        x = torch.arange(16, dtype=torch.float64).reshape(4, 4).sin().requires_grad_()
        bias = x.new_tensor([125, -782, 2500, 63])
        original = quartet_loss(x)
        shifted = quartet_loss(x + bias[:, None] - 2.5 * bias[None, :])
        torch.testing.assert_close(original, shifted, rtol=0, atol=2e-12)
        a, b = (torch.autograd.grad(v, x)[0] for v in (original, shifted))
        torch.testing.assert_close(a, b, rtol=0, atol=2e-12)
        for axis in (0, 1):
            torch.testing.assert_close(
                a.sum(axis), torch.zeros_like(bias), rtol=0, atol=1e-14
            )

    def test_promote_before_subtraction_and_sum(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.zeros((4, 4), dtype=dtype)
                x.diagonal().fill_(-40000)
                x.requires_grad_()
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    value = quartet_loss(x)
                self.assertEqual(
                    value.dtype,
                    torch.float64 if dtype == torch.float64 else torch.float32,
                )
                self.assertAlmostEqual(
                    value.detach().item(),
                    reference(x.detach().double()).item(),
                    delta=0.01,
                )
                self.assertTrue(torch.isfinite(torch.autograd.grad(value, x)[0]).all())
        # Identity is the sole maximum. In FP32, adding the other masses to 1 first
        # would round their sum away.
        x = torch.full((4, 4), -20.0)
        x.diagonal().zero_()
        expected = math.log1p(6 * math.exp(-40) + 8 * math.exp(-60) + 9 * math.exp(-80))
        self.assertTrue(
            math.isclose(quartet_loss(x).detach().item(), expected, rel_tol=1e-6)
        )

    def test_invalid_scores(self):
        for x in (
            None,
            torch.zeros(4),
            torch.zeros(4, 5),
            torch.zeros(4, 4, dtype=torch.int64),
            torch.zeros(4, 4).to_sparse(),
            torch.full((4, 4), -torch.inf),
            torch.full((4, 4), torch.nan),
        ):
            with self.assertRaises(ValueError):
                quartet_loss(x)


class Distributed(TestCase):
    def test_full_world_average_matches_one_shared_parameter(self):
        for world, owners in ((4, (2, 0, 3, 1)), (8, (7, 3, 0, 5))):
            with self.subTest(world=world):
                gen = torch.Generator().manual_seed(42)
                x = torch.randn(world, 6, generator=gen, dtype=torch.float64)
                shared = torch.randn(
                    6, 4, generator=gen, dtype=x.dtype, requires_grad=True
                )

                def score(i, w):
                    return (x[i] @ w).log_softmax(-1)

                rows = torch.stack([score(i, shared) for i in range(world)])
                expected = reference(rows[list(owners)])
                row_grad, full = torch.autograd.grad(expected, (rows, shared))
                table = rows.detach().clone()
                huge = torch.finfo(table.dtype).max
                for i in range(world):
                    if i not in owners:
                        table[i].fill_(huge)
                before = table.clone()
                updates = []
                for rank in range(world):
                    replica = shared.detach().clone().requires_grad_()
                    local = score(rank, replica)
                    if rank not in owners:
                        local = local - huge
                    live, report = distributed_loss(table, owners, rank, local)
                    self.assertTrue(live.requires_grad)
                    self.assertFalse(report.requires_grad)
                    torch.testing.assert_close(
                        report, expected.detach(), rtol=0, atol=1e-12
                    )
                    torch.testing.assert_close(
                        live.detach(), report * world, rtol=0, atol=0
                    )
                    local_derivative, update = torch.autograd.grad(
                        live, (local, replica)
                    )
                    torch.testing.assert_close(
                        local_derivative / world, row_grad[rank], rtol=0, atol=1e-12
                    )
                    if rank not in owners:
                        self.assertEqual(update.count_nonzero().item(), 0)
                    updates.append(update)
                torch.testing.assert_close(
                    torch.stack(updates).mean(0), full, rtol=0, atol=1e-12
                )
                self.assertTrue(torch.equal(before, table))

    def test_mixed_precision_table(self):
        x = torch.zeros(4, dtype=torch.bfloat16, requires_grad=True)
        live, report = distributed_loss(torch.zeros(4, 4), (0, 1, 2, 3), 1, x)
        self.assertEqual((live.dtype, report.dtype), (torch.float32, torch.float32))
        torch.testing.assert_close(
            torch.autograd.grad(live, x)[0], x.new_tensor([1, -3, 1, 1]), rtol=0, atol=0
        )

    def test_reject_bad_membership_stale_or_nonfinite_rows(self):
        table = torch.zeros(8, 4)
        owners = (0, 1, 2, 3)
        x = torch.zeros(4, requires_grad=True)
        bad = table.clone()
        bad[7, 3] = torch.nan
        for args in (
            (table[:6], owners, 0, x),
            (table[:, :3], owners, 0, x),
            (table.clone().requires_grad_(), owners, 0, x),
            (table, list(owners), 0, x),
            (table, (0, 0, 1, 2), 0, x),
            (table, (0, 1, 2, 8), 0, x),
            (table, (0, True, 2, 3), 0, x),
            (table, owners, -1, x),
            (table, owners, True, x),
            (table, owners, 8, x),
            (table, owners, 1, x + 1),
            (table, owners, 0, x[None]),
            (table, owners, 7, x.detach()),
            (table, owners, 0, x.double()),
            (bad, owners, 0, x),
            (table, owners, 7, x + torch.inf),
        ):
            with self.assertRaises(ValueError):
                distributed_loss(*args)
        with torch.no_grad(), self.assertRaises(ValueError):
            distributed_loss(table, owners, 0, x)
