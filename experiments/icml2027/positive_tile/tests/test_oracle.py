"""Small generated tests against a direct FP64 sum over visible non-exact writes."""

import math
import unittest

import torch

from positive_tile import TiledPrefix

MODES = ("batch", "factor")


def pages(batch, heads):
    rng = torch.Generator().manual_seed(29107)
    kv = (batch, 13, heads, 16, 4)
    gates = (batch, 13, heads, 8, 1)
    k, v = (torch.randn(kv, generator=rng) for _ in range(2))
    f = 0.75 + 0.25 * torch.rand(gates, generator=rng)
    w = torch.rand(gates, generator=rng)
    f[:, (1, 9), :, ::2] = 0
    w[:, (6, 8), :, 1::2] = 0
    return k, v, f, w


def leaves(raw, dtype):
    return tuple(None if t is None else t.to(dtype).detach().requires_grad_() for t in raw)


def extend(tree, data, start, stop):
    k, v, f, w = (None if t is None else t[:, start:stop] for t in data)
    return tree.append(k, v, forget=f, write=w)


def reference(data, stops, exact):
    """Expand each retained write with its own suffix product, including skipped decays."""
    k, v, forget, write = data
    pos, neg = k.exp(), (-k).exp()
    phi = torch.cat([z / z.sum(-1, keepdim=True) for z in (pos, neg)], -1)
    phi = phi * math.sqrt(k.size(-1) / 2)
    value = torch.cat((v, torch.ones_like(v[..., :1])), -1)
    projected = torch.einsum("bphtf,bphtd->bphfd", phi, value)
    states, keys, values = [], [], []
    for b, row in enumerate(stops.tolist()):
        for q, end in enumerate(row):
            omitted = exact[b, q].tolist()
            for raw, dest in ((k, keys), (v, values)):
                blank = torch.zeros_like(raw[b, 0])
                dest.append(torch.cat([blank if i == -1 else raw[b, i] for i in omitted], 1))
            result = torch.zeros_like(projected[b, 0])
            for i in range(end):
                if i in omitted:
                    continue
                term = projected[b, i]
                if write is not None:
                    term = term * write[b, i]
                if forget is not None:
                    for j in range(i + 1, end):
                        term = term * forget[b, j]
                result = result + term
            states.append(result)
    return tuple(torch.stack(x).unflatten(0, stops.shape) for x in (states, keys, values))


def compare(actual, expected, data, fp64):
    """One joint random cotangent catches repeated reads and raw lane accumulation."""
    rng = torch.Generator().manual_seed(32691)
    probes = tuple(torch.randn(y.shape, generator=rng) * 0.125 for y in actual)
    for i, (y, ref) in enumerate(zip(actual, expected, strict=True)):
        if i:
            torch.testing.assert_close(y.double(), ref, rtol=0, atol=0)
        else:
            torch.testing.assert_close(y.double(), ref, rtol=1e-5, atol=7e-6)
    grad = torch.autograd.grad(actual, [t for t in data if t is not None], probes)
    truth = torch.autograd.grad(
        expected, [t for t in fp64 if t is not None], tuple(p.double() for p in probes)
    )
    for got, want in zip(grad, truth, strict=True):
        torch.testing.assert_close(got.double(), want, rtol=2e-5, atol=1e-5)


class TestOracle(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def test_overlapping_last_chunks_and_repeated_queries(self):
        # Five queries in each row touch the same chunk with different visible ends.
        # The short final tile includes an empty prefix and an all-exact prefix.
        stops = torch.tensor([[11, 9, 12, 11, 10, 13, 0], [12, 10, 12, 9, 11, 3, 8]])
        older = torch.tensor(
            [
                [[1, 8], [-1, 2], [8, 9], [1, 8], [1, -1], [2, 5], [-1, -1]],
                [[9, 5], [8, -1], [2, 7], [-1, -1], [1, 4], [1, 0], [5, 6]],
            ]
        )
        exact = torch.cat((stops[..., None] - 1, older), -1)
        raw = pages(2, 2)
        for mode in MODES:
            with self.subTest(mode=mode):
                data, fp64 = leaves(raw, torch.float32), leaves(raw, torch.float64)
                tree = TiledPrefix(chunk=4, tile=5, mode=mode)
                for a, b in ((0, 3), (3, 9), (9, 10), (10, 13)):
                    tree = extend(tree, data, a, b)
                    self.assertIsInstance(tree, TiledPrefix)
                bank = tree.partition(stops, older + 1, one_based=True)
                torch.testing.assert_close(bank.ids, exact)
                torch.testing.assert_close(bank.valid, (exact >= 0).repeat_interleave(16, -1))
                torch.testing.assert_close(bank.tokens, 16 * (stops - (exact >= 0).sum(-1)))
                compare(
                    (bank.state, bank.keys, bank.values), reference(fp64, stops, exact), data, fp64
                )

    def test_zero_gate_derivatives_and_isolation_inside_one_tile(self):
        # At width two and K=0 each page contributes exactly eight units per feature.
        # Query 1 retains pages 0, 2, 3 and 5. Other queries can read its excluded writes.
        k = torch.zeros(1, 8, 1, 16, 2)
        f = torch.ones(1, 8, 1, 4, 1)
        w = torch.ones_like(f)
        f[:, 6, :, (0, 2)] = 0
        f[:, 4, :, (1, 2)] = 0
        w[:, (2, 5), :, 3] = 0
        raw = k, torch.zeros_like(k), f, w
        stops = torch.tensor([8, 7, 5, 6])
        older = torch.tensor([[[0, 2], [1, 4], [1, 3], [0, 1]]])
        hidden = [1, 4, 6, 7]
        changed = [x.clone() for x in raw]
        changed[0][:, hidden, :, :, 0] = 9
        changed[1][:, hidden] = 2**26
        changed[2][:, 7] = 0
        changed[3][:, hidden] = 0.5

        def read(data, mode):
            tree = extend(TiledPrefix(chunk=4, tile=4, mode=mode), data, 0, 8)
            return tree.read(stops, older).state[0, 1, 0]

        for mode in MODES:
            with self.subTest(mode=mode):
                data = leaves(raw, torch.float32)
                state = read(data, mode)
                self.assertEqual(state[:, -1].tolist(), [0, 8, 0, 16])
                self.assertTrue(torch.equal(state, read(changed, mode)))
                dk, dv, df, dw = torch.autograd.grad(state.sum(), data)
                for grad in (dk, dv, dw):
                    self.assertFalse(grad[:, hidden].count_nonzero())
                self.assertFalse(df[:, 7].count_nonzero())
                self.assertEqual(df[0, 6, 0, :, 0].tolist(), [32, 8, 8, 16])
                self.assertEqual(df[0, 4, 0, :, 0].tolist(), [0, 24, 0, 16])
                self.assertEqual(dw[0, 5, 0, :, 0].tolist(), [0, 8, 0, 8])

    def test_forked_tails_accumulate_into_the_same_parent(self):
        # The children have matching address ranges but different pages after the fork.
        stops = torch.tensor([[8, 5, 7, 9, 6]])
        exact = torch.tensor([[[-1, 2, 5], [-1, 4, -1], [-1, -1, 6], [-1, 1, 8], [-1, -1, -1]]])
        k, v, f, w = pages(1, 1)
        for mode in MODES:
            for forget, write in ((None, None), (f, None), (None, w)):
                with self.subTest(mode=mode, forget=forget is not None, write=write is not None):
                    raw = k, v, forget, write
                    data, fp64 = leaves(raw, torch.float32), leaves(raw, torch.float64)
                    root = extend(TiledPrefix(chunk=4, tile=3, mode=mode), data, 0, 5)
                    children = [extend(root, data, start, start + 4) for start in (5, 9)]
                    actual, expected = [], []
                    for start, child in zip((5, 9), children, strict=True):
                        out = child.read(stops[0], exact[:, :, 1:], recent=False)
                        torch.testing.assert_close(out.ids, exact)
                        actual.append(out.state)
                        branch = tuple(
                            None if x is None else torch.cat((x[:, :5], x[:, start : start + 4]), 1)
                            for x in fp64
                        )
                        expected.append(reference(branch, stops, exact)[0])
                    end = torch.tensor([[5]])
                    padding = torch.full((1, 1, 3), -1)
                    actual.append(root.read(end, recent=False).state)
                    expected.append(reference(fp64, end, padding)[0])
                    compare((torch.cat(actual, 1),), (torch.cat(expected, 1),), data, fp64)
