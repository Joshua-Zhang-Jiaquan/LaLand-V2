"""Independent chronological FP64 reference, including repeated cuts and VJPs."""

from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from architecture.memory import PageGates
from numerics.exclusion import feature
from positive_online import Prefix
from positive_online.accounting import nodes


def inputs(b=2, p=19, h=2, d=4):
    k, v = (torch.randn(b, p, h, 16, d) for _ in range(2))
    f = 0.72 + 0.28 * torch.rand(b, p, h, 2 * d, 1)
    w = torch.rand_like(f)
    return k, v, f, w


def build(k, v, f, w, *, chunk=4, cuts=()):
    tree = Prefix(chunk=chunk)
    start = 0
    for end in (*cuts, k.shape[1]):
        cut = lambda t: None if t is None else t[:, start:end]
        tree = tree.append(cut(k), cut(v), forget=cut(f), write=cut(w))
        start = end
    return tree


def serial(k, v, f, w, at, ids):
    """Ignore every write named in ids and execute all forget operations."""
    pages = feature(k.double()).transpose(-1, -2) @ F.pad(v.double(), (0, 1), value=1.0)
    values = []
    for b, row in enumerate(at.tolist()):
        for j, stop in enumerate(row):
            exact = set(ids[b, j].tolist())
            state = pages.new_zeros(pages.shape[2:])
            for p in range(stop):
                if f is not None:
                    state = state * f[b, p].double()
                if p not in exact:
                    write = pages[b, p]
                    state = state + (write if w is None else write * w[b, p].double())
            values.append(state)
    return torch.stack(values).reshape(*at.shape, *pages.shape[2:])


def compare(y, ref, args):
    grad = torch.randn_like(y)
    actual = torch.autograd.grad((y * grad).sum(), args)
    expected = torch.autograd.grad((ref * grad).sum(), args)
    torch.testing.assert_close(y.double(), ref, rtol=1.0e-5, atol=7.0e-6)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=2.0e-5, atol=1.0e-5)


class TestPrefix(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)
        torch.manual_seed(16011)

    def test_irregular_chunks_repeated_reads_and_gradients(self):
        at = torch.tensor([[0, 1, 2, 11, 8, 17, 19, 19], [1, 3, 5, 18, 9, 12, 19, 6]])
        selected = torch.tensor(
            [
                [[-1, -1], [-1, -1], [0, -1], [0, 2], [4, 6], [14, 0], [1, 12], [1, 12]],
                [[-1, -1], [1, 0], [0, 3], [8, 2], [6, 2], [0, -1], [9, 1], [4, 3]],
            ]
        )
        ids = torch.cat((at[..., None] - 1, selected), -1)
        counts = (at - (ids >= 0).sum(-1)) * 16
        for forget, write in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(forget=forget, write=write):
                k, v, f, w = (t.requires_grad_() for t in inputs())
                f = f if forget else None
                w = w if write else None
                args = [x for x in (k, v, f, w) if x is not None]
                tree = build(k, v, f, w, chunk=4, cuts=(1, 3, 4, 6, 9, 12, 13, 18))
                out = tree.read(at, selected)
                self.assertTrue(torch.equal(out.ids, ids))
                self.assertTrue(torch.equal(out.tokens, counts))
                other = tree.read(at, selected + 1, one_based=True)
                self.assertTrue(torch.equal(other.state, out.state))
                compare(out.state, serial(k, v, f, w, at, ids), args)

    def test_no_recent_and_learned_gates(self):
        gates = PageGates(SimpleNamespace(memory="gated", kv_heads=2, dh=4, d_model=11))
        h = torch.randn(2, 19, 11, requires_grad=True)
        k, v, *_ = inputs()
        k.requires_grad_()
        v.requires_grad_()
        x = tuple([k, v, h, *gates.parameters()])
        at = torch.tensor([1, 3, 6, 17, 18, 19])
        selected = (at - 1)[None, :, None].expand(2, -1, 1)
        ids = torch.full((2, 6, 3), -1)
        ids[:, :, 1] = at - 1
        with torch.autocast("cpu", dtype=torch.bfloat16):
            f, w = gates(h)
            out = build(k, v, f, w, chunk=5, cuts=(1, 2, 5, 16)).read(at, selected, recent=False)
        self.assertEqual(out.state.dtype, torch.float32)
        # Separate evaluation graph, retaining the target gradients of the same
        # rounded gate operations rather than silently switching to FP64 logits.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            f, w = gates(h)
        compare(out.state, serial(k, v, f, w, at.expand(2, -1), ids), x)

    def test_omitted_forget_survives_future_gradients_zero(self):
        k, v, f, w = [x.requires_grad_() for x in inputs(b=1, p=30, h=1)]
        stop = torch.tensor([23])
        ids = torch.tensor([[[3, 13]]])
        exact = [3, 13, 22]
        state = build(k, v, f, w, chunk=6, cuts=(1, 8, 17, 21, 22)).read(stop, ids).state
        grads = torch.autograd.grad(state[..., -1].sum(), (k, v, f, w))
        for index, grad in enumerate(grads):
            self.assertFalse(grad[:, 23:].count_nonzero())
            if index == 2:
                self.assertTrue((grad[:, exact] > 0).all())
            else:
                self.assertFalse(grad[:, exact].count_nonzero())
        alt = [t.detach().clone() for t in (k, v, f, w)]
        for t in alt:
            t[:, 23:] = 0.24
        for i in (0, 1, 3):
            alt[i][:, exact] = 0.45
        for end in (23, 24, 30):
            changed = build(*(t[:, :end] for t in alt), chunk=6, cuts=(2, 7, 18))
            self.assertTrue(torch.equal(state, changed.read(stop, ids).state))

    def test_zero_factors_and_empty_summaries(self):
        at = torch.tensor([[0, 4, 9, 13, 16]])
        ids = torch.tensor([[[-1, -1], [0, 1], [4, 7], [11, 2], [8, 12]]])
        full = torch.cat((at[..., None] - 1, ids), -1)
        for chunk in (1, 2, 5, 24):
            k, v, f, w = inputs(b=1, p=16, h=1)
            f[:, [2, 3, 9]] = 0.0
            w[:, [4, 5, 6]] = 0.0
            args = [t.requires_grad_() for t in (k, v, f, w)]
            result = build(*args, chunk=chunk, cuts=(1, 4, 7, 10, 13)).read(at, ids)
            compare(result.state, serial(*args, at, full), args)

    def test_empty_prefix_or_every_write_exact(self):
        for p in range(4):
            args = [t.requires_grad_() for t in inputs(b=1, p=p, h=1)]
            tree = build(*args, chunk=1)
            ids = torch.arange(max(0, p - 1), dtype=torch.long).view(1, 1, -1)
            out = tree.read(torch.tensor([p]), ids)
            self.assertFalse(out.state.count_nonzero())
            self.assertEqual(int(out.tokens), 0)
            self.assertTrue(
                all(not t.count_nonzero() for t in torch.autograd.grad(out.state.sum(), args))
            )

    def test_branch_reuse_and_raw_aliases(self):
        k, v, f, w = inputs(b=1, p=25, h=1)

        def extend(tree, a, b):
            return tree.append(k[:, a:b], v[:, a:b], forget=f[:, a:b], write=w[:, a:b])

        tree = extend(Prefix(chunk=4), 0, 11)
        old = {id(n) for n in nodes(tree)}
        answer = tree.read(torch.tensor([11])).state.clone()
        prior = tree.tail
        left = extend(tree, 11, 25)
        right = extend(tree, 12, 22)
        for new in (left, right):
            self.assertTrue(old <= {id(n) for n in nodes(new)})
            pieces = [part for node in nodes(new) for part in node.parts] + list(new.tail)
            self.assertEqual(sum(p[0].shape[1] for p in pieces), new.size)
            for part in pieces:
                for raw, view in zip((k, v, f, w), part, strict=True):
                    self.assertEqual(
                        raw.untyped_storage().data_ptr(), view.untyped_storage().data_ptr()
                    )
        self.assertEqual(tree.size, 11)
        self.assertIs(tree.tail, prior)
        self.assertTrue(torch.equal(answer, tree.read(torch.tensor([11])).state))
        self.assertTrue(torch.equal(answer, left.read(torch.tensor([11])).state))
        expected = build(*(torch.cat((t[:, :11], t[:, 12:22]), 1) for t in (k, v, f, w)), chunk=4)
        self.assertTrue(
            torch.equal(
                right.read(torch.tensor([21])).state, expected.read(torch.tensor([21])).state
            )
        )

    def test_exact_lane_values_and_gradient_order(self):
        k, v, f, w = [t.requires_grad_() for t in inputs()]
        tree = build(k, v, f, w, chunk=5, cuts=(3, 5, 6, 8, 16, 17, 18))
        at = torch.tensor([[0, 9, 17, 19, 19], [1, 10, 18, 6, 6]])
        selected = torch.tensor(
            [
                [[-1, -1], [0, 1], [4, 8], [17, 2], [17, 2]],
                [[-1, -1], [6, 8], [1, 0], [0, 2], [0, 2]],
            ]
        )
        out = tree.partition(at, selected)
        ids = torch.cat((at[..., None] - 1, selected), -1)
        mask = ids >= 0
        self.assertTrue(torch.equal(out.valid, mask.repeat_interleave(16, -1)))
        self.assertEqual(out.work["exact_pages"], int(mask.sum()))
        for raw, observed in ((k, out.keys), (v, out.values)):
            order = torch.arange(2)[:, None, None]
            gathered = raw[order, ids.clamp_min(0)]
            reference = (gathered * mask[..., None, None, None]).transpose(2, 3).flatten(3, 4)
            self.assertTrue(torch.equal(observed, reference))
            compare(observed, reference.double(), (raw,))

    def test_lane_only_loss_returns_zeros_to_unused_cuts(self):
        for n in (0, 1):
            tree = Prefix(chunk=2)
            cuts = []
            for pages in (2, 3):
                kv = [x.bfloat16().requires_grad_() for x in inputs(b=1, p=pages)[:2]]
                cuts.extend(kv)
                tree = tree.append(*kv)
            out = tree.partition(torch.tensor([n]))
            self.assertEqual(out.keys.dtype, torch.bfloat16)
            grads = torch.autograd.grad(out.keys.sum() + out.values.sum(), cuts)
            for index, dx in enumerate(grads):
                expected = torch.zeros_like(dx)
                if n and index < 2:
                    expected[:, 0] = 1
                self.assertTrue(torch.equal(dx, expected))

    def test_shape_addresses_and_distance_checks(self):
        k, v, f, w = inputs(b=1)
        tree = build(k, v, f, w)

        def invalid(*args, **kw):
            with self.assertRaises(ValueError):
                tree.read(*args, **kw)

        pos = torch.tensor([8])
        for j in ([-2, 2], [0, 0], [8, 2], [7, 1]):
            invalid(pos, torch.tensor([[j]]))
        invalid(pos, torch.tensor([[[0, -1]]]), one_based=True)
        invalid(pos, torch.tensor([[[0, 2, 3]]]))
        invalid(pos, torch.zeros(1, 1, 1))
        invalid(torch.tensor([20]))
        invalid(torch.tensor([-1]))
        invalid(torch.tensor([]))
        invalid(torch.tensor([[1], [2]]))
        invalid(pos, recent=1)
        for size in (True, 0, -3):
            with self.assertRaises(ValueError):
                Prefix(chunk=size)
        with self.assertRaises(ValueError):
            Prefix().read(pos)
        for changes in (dict(), dict(forget=f * 2, write=w), dict(forget=f, write=w[:, :-1])):
            with self.assertRaises(ValueError):
                tree.append(k, v, **changes)
        k[0, 0, 0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            Prefix().append(k, v)


if __name__ == "__main__":
    unittest.main()
