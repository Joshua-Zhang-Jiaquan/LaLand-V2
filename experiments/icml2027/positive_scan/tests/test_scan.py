"""Synthetic-only checks of the map, tiled adjoint and numerical failure cases."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from architecture.memory import PageGates
from positive_scan import scan
from positive_scan.audit import compare
from positive_scan.plan import cover, layout, make_plan


def sequential(x, f, w, p, ids):
    """FP64 scalar-loop reference. It never subtracts a write or uses a tree."""
    outputs = []
    for row in range(len(x)):
        for j, stop in enumerate(p[row].tolist()):
            omit = set(ids[row, j].tolist())
            h = x.new_zeros(x.shape[2:], dtype=torch.float64)
            for t in range(stop):
                if f is not None:
                    h = h * f[row, t].double()
                if t not in omit:
                    a = x[row, t].double()
                    h = h + (a if w is None else a * w[row, t].double())
            outputs.append(h)
    return torch.stack(outputs).reshape(*p.shape, *x.shape[2:])


def compare_grads(y, ref, inputs, *, rtol=8e-6, atol=3e-6):
    probe = torch.randn_like(y)
    expected = torch.autograd.grad((ref * probe).sum(), inputs)
    actual = torch.autograd.grad((y * probe).sum(), inputs)
    torch.testing.assert_close(y.double(), ref, rtol=rtol, atol=atol)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)


class Positive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1453)
        self.assertEqual(torch.get_num_threads(), 1)

    def test_disjoint_cover_and_capacity(self):
        for n in range(64):
            for a in range(n + 1):
                cursor = a
                for depth, index in cover(a, n):
                    self.assertEqual(index << depth, cursor)
                    cursor += 1 << depth
                self.assertEqual(cursor, n)
        for n in (0, 1, 2, 3, 5, 31, 257, 32768):
            self.assertEqual(layout(4, n).nodes, 1 + 4 * (2 * n - n.bit_count()))

    def test_forward_and_backward_all_policies_multiple_rows(self):
        # Unsorted and repeated boundaries. Rows have different tree paths.
        p = torch.tensor([[0, 2, 5, 12, 11, 13, 13], [1, 2, 3, 9, 13, 7, 11]])
        ids = torch.tensor(
            [
                [[-1, -1], [0, -1], [0, 3], [9, 2], [1, 5], [0, 10], [0, 10]],
                [[-1, -1], [-1, -1], [0, -1], [4, 2], [11, 3], [0, 2], [8, 9]],
            ]
        )
        raw_ids = torch.cat((p[..., None] - 1, ids), -1)
        expected = 16 * (p - (raw_ids >= 0).sum(-1))
        for gated, written in ((False, False), (False, True), (True, False), (True, True)):
            for tile in (1, 3, 17):
                x = torch.rand(2, 13, 2, 8, 3)[..., ::2, :]
                x[..., :-1] -= 0.5
                x.requires_grad_()
                f = torch.rand_like(x[..., :1], requires_grad=True) if gated else None
                w = torch.rand_like(x[..., :1], requires_grad=True) if written else None
                inputs = [t for t in (x, f, w) if t is not None]
                saved = [t.detach().clone() for t in inputs]
                result = scan(x, p, ids, forget=f, write=w, tile=tile)
                self.assertTrue(torch.equal(result.ids, raw_ids))
                self.assertTrue(torch.equal(result.tokens, expected))
                self.assertTrue((result.state[..., -1] >= 0).all())
                ref = sequential(x, f, w, p, raw_ids)
                compare_grads(result.state, ref, inputs)
                self.assertTrue(
                    all(torch.equal(a, b) for a, b in zip(inputs, saved, strict=True))
                )

    def test_optional_recent_and_both_padding_conventions(self):
        p = torch.tensor([0, 1, 2, 3, 5])
        x = torch.arange(1.0, 6.0).view(1, 5, 1, 1, 1).requires_grad_()
        no_ids = torch.empty(1, 5, 0, dtype=torch.long)
        result = scan(x, p, no_ids, recent=False)
        self.assertEqual(result.state.flatten().tolist(), [0.0, 1.0, 3.0, 6.0, 15.0])
        self.assertEqual(result.tokens.flatten().tolist(), [0, 16, 32, 48, 80])
        self.assertEqual(scan(x, p).state.flatten().tolist(), [0.0, 0.0, 1.0, 3.0, 10.0])
        standard = torch.tensor([[[-1, -1], [-1, -1], [0, -1], [0, 1], [2, 0]]])
        a = scan(x, p, standard)
        b = scan(x, p, standard + 1, one_based=True)
        self.assertTrue(all(torch.equal(u, v) for u, v in zip(a, b, strict=True)))
        self.assertEqual(a.state.flatten().tolist(), [0.0, 0.0, 0.0, 0.0, 6.0])
        self.assertEqual(a.tokens.flatten().tolist(), [0, 0, 0, 0, 32])
        self.assertEqual(a.ids[0, -1].tolist(), [4, 2, 0])
        gx = torch.autograd.grad(a.state.sum(), x)[0]
        self.assertEqual(gx.flatten().tolist(), [0.0, 1.0, 0.0, 1.0, 0.0])
        forced_latest = scan(x, p, (p - 1)[None, :, None], recent=False)
        self.assertTrue(torch.equal(forced_latest.state, scan(x, p).state))

    def test_no_pages_empty_background_and_zero_probe(self):
        for n in (0, 1, 3):
            x = torch.ones(1, n, 1, 2, 3, requires_grad=True)
            f = torch.full_like(x[..., :1], 0.9, requires_grad=True)
            w = torch.ones_like(f, requires_grad=True)
            y = scan(
                x,
                torch.tensor([n]),
                torch.tensor([[[0, 1]]]) if n == 3 else None,
                forget=f,
                write=w,
            )
            self.assertFalse(y.state.count_nonzero())
            self.assertEqual(int(y.tokens), 0)
            self.assertTrue(
                all(not g.count_nonzero() for g in torch.autograd.grad(y.state.sum(), (x, f, w)))
            )
        x = torch.ones(1, 21, 1, 2, 3, requires_grad=True)
        f = torch.rand_like(x[..., :1], requires_grad=True)
        output = scan(x, torch.tensor([19, 20, 21]), forget=f).state
        self.assertTrue(
            all(not g.count_nonzero() for g in torch.autograd.grad(output.sum() * 0.0, (x, f)))
        )

    def test_selected_decay_survives_and_future_has_zero_influence(self):
        x = torch.rand(1, 16, 1, 2, 3, requires_grad=True)
        f = torch.full_like(x[..., :1], 0.9, requires_grad=True)
        w = torch.full_like(f, 0.6, requires_grad=True)
        p = torch.tensor([11])
        pair = torch.tensor([[[2, 8]]])
        state = scan(x, p, pair, forget=f, write=w).state
        alt = [z.detach().clone() for z in (x, f, w)]
        for z in alt:
            z[:, 11:] = 0.23
        alt[0][:, [2, 8, 10]] = 9e6
        alt[2][:, [2, 8, 10]] = 0.0
        for n in (11, 13, 16):
            other = scan(
                alt[0][:, :n], p, pair.flip(-1), forget=alt[1][:, :n], write=alt[2][:, :n]
            )
            self.assertTrue(torch.equal(state, other.state))
        dx, df, dw = torch.autograd.grad(state.sum(), (x, f, w))
        self.assertTrue(all(not g[:, 11:].count_nonzero() for g in (dx, df, dw)))
        for i in (2, 8, 10):
            self.assertFalse(dx[:, i].count_nonzero() or dw[:, i].count_nonzero())
            self.assertTrue((df[:, i] > 0.0).all())

    def test_actual_learned_gate_parameter_gradients(self):
        model = PageGates(SimpleNamespace(kv_heads=2, dh=3, d_model=8, memory="gated"))
        for param in model.parameters():
            torch.nn.init.uniform_(param, -1.0, 1.0)
        features = torch.randn(1, 13, 8, requires_grad=True)
        x = torch.rand(1, 13, 2, 6, 4, requires_grad=True)
        f, w = model(features)

        def double(layer, floor):
            v = F.linear(features.double(), layer.weight.double(), layer.bias.double())
            return floor + (1 - floor) * v.unflatten(-1, model.dim).sigmoid()

        p = torch.tensor([[5, 11, 13]])
        chosen = torch.tensor([[[2, 1], [0, 3], [4, 6]]])
        y = scan(x, p, chosen, forget=f, write=w)
        ref = sequential(x, double(model.forget, 0.8), double(model.write, 1e-4), p, y.ids)
        compare_grads(y.state, ref, [x, features, *model.parameters()], rtol=1e-5, atol=5e-6)

    def test_zero_factors_without_division(self):
        x = torch.rand(1, 10, 1, 3, 4, requires_grad=True)
        f = (
            torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
            .view(1, -1, 1, 1, 1)
            .expand(1, 10, 1, 3, 1)
            .requires_grad_()
        )
        w = torch.rand_like(f, requires_grad=True)
        p = torch.tensor([[5, 7, 8, 10]])
        y = scan(x, p, forget=f, write=w)
        compare_grads(y.state, sequential(x, f, w, p, y.ids), [x, f, w])

    def test_reject_noncausal_duplicate_or_malformed(self):
        x = torch.ones(1, 9, 1, 2, 3)
        pos = torch.tensor([8])
        for bad in ([4, 4], [7, -1], [8, 1], [-2, 0], [9, 0], [1, 2, 3]):
            with self.assertRaises(ValueError):
                scan(x, pos, torch.tensor([[bad]]))
        for kw in (
            dict(one_based=True, chosen=torch.tensor([[[-1, 0]]])),
            dict(write=x),
            dict(forget=torch.full_like(x[..., :1], -0.1)),
            dict(tile=0),
        ):
            with self.assertRaises(ValueError):
                scan(x, pos, **kw)
        for pos in (torch.tensor([-1]), torch.tensor([10]), torch.tensor([1.0])):
            with self.assertRaises(ValueError):
                scan(x, pos)

    def test_grouped_storage_shape(self):
        n = 129
        p = torch.arange(0, n, 2)
        ids = torch.stack(((p - 2).clamp_min(-1), (p - 3).clamp_min(-1)), dim=-1)[None]
        x = torch.rand(1, n, 1, 4, 3, requires_grad=True)
        f = torch.rand_like(x[..., :1], requires_grad=True)
        for gate in (None, f):
            saved = []
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: saved.append(t.shape) or t, lambda t: t
            ):
                y = scan(x, p, ids, forget=gate, tile=4)
                torch.autograd.grad(y.state.sum(), x)
            shape = layout(1, n)
            budget = [] if gate is None else [(shape.nodes, 1, 4, 3), (shape.nodes, 1, 4, 1)]
            self.assertEqual([tuple(t) for t in saved], budget)
            plan, _, _ = make_plan(
                shape, p, ids, recent=True, one_based=False, gated=gate is not None, tile=4
            )
            self.assertEqual(plan.padded, sum(q.numel() // 2 for q in plan.tiles))
            self.assertLessEqual(plan.padded, (5 * n.bit_length() + 3) * len(p))

    def test_remote_and_local_exclusion(self):
        for case in ("adversarial", "contrast", "remote"):
            both = compare(case, "gated", 341)
            self.assertGreater(both["native"]["mass_max_rel"], 1e-4)
            fixed = both["tree"]
            self.assertEqual(fixed["nonpositive_queries"], 0)
            self.assertEqual(fixed["nonpositive_features"], 0)
            for key in (
                "mixed_max_abs",
                "mixed_grad_l2",
                "mass_max_rel",
                "kv_grad_l2",
                "state_l2",
            ):
                self.assertLess(fixed[key], 1e-5)
            self.assertLess(max(fixed["state_grad_l2"].values()), 1e-5)


if __name__ == "__main__":
    unittest.main()
