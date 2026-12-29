"""Generated, CPU-only checks of adaptive reads against independent FP64 write sums."""

import math
import unittest

import torch

from mass_replay import Adaptive


def fixture():
    rng = torch.Generator().manual_seed(9221)
    # Strided K/V views. A distant write dominates just one feature of the second head.
    shape = (1, 36, 2, 16, 4)
    k = (torch.rand(shape, generator=rng) - 0.5)[..., ::2]
    v = torch.randn(shape, generator=rng)[..., ::2]
    gates = (1, 36, 2, 4, 1)
    f = 0.98 + 0.02 * torch.rand(gates, generator=rng)
    w = 0.4 + 0.4 * torch.rand(gates, generator=rng)
    w[:, :, 1, 2] = 0.0002
    w[:, 0, 1, 2] = 1.0
    selected = [[-1, -1], [0, -1]]
    for end in range(4, 36, 2):
        selected.append([end - 2, 0 if end in (4, 10, 22, 32, 34) else 1])
    selected[4] = [-1, -1]
    selected[5] = [0, -1]
    return (k, v, f, w), torch.tensor([selected])


def reference(data, chosen):
    """Expand writes in reverse with a running suffix product. Never subtract exact pages."""
    k, v, f, w = (x[0] for x in data)
    phi = torch.cat([x / x.sum(-1, keepdim=True) for x in (k.exp(), (-k).exp())], -1)
    values = torch.cat((v, torch.ones_like(v[..., :1])), -1)
    writes = math.sqrt(k.size(-1) / 2) * torch.einsum("phti,phtj->phij", phi, values) * w
    states, keys, vals, valid, tokens, repairs = [], [], [], [], [], []
    for q, pair in enumerate(chosen[0].tolist()):
        end = 2 * q
        ids = [end - 1, *pair]
        for dest, raw in ((keys, k), (vals, v)):
            blank = torch.zeros_like(raw[0])
            dest.append(torch.cat([blank if i < 0 else raw[i] for i in ids], 1))
        valid.append([i >= 0 for i in ids for _ in range(16)])
        tokens.append(16 * (end - sum(i >= 0 for i in ids)))
        state = torch.zeros_like(writes[0])
        old_mass = torch.zeros_like(state[..., -1])
        survival = torch.ones_like(f[0])
        for i in reversed(range(end)):
            if i < end - 1:
                contribution = writes[i] * survival
                old_mass = old_mass + contribution[..., -1].detach()
                if i not in pair:
                    state = state + contribution
            survival = survival * f[i]
        states.append(state)
        if tokens[-1] and (16 * state[..., -1].detach() <= old_mass).any():
            repairs.append(end)
    bank = tuple(torch.stack(x)[None] for x in (states, keys, vals))
    return (*bank, torch.tensor([valid]), torch.tensor([tokens])), repairs


class TestAdaptiveOracle(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def stream(self, data, chosen, repairs):
        engine = Adaptive()
        rows = []
        # Empty-only, mixed, no alerts, a distant alert, then two consecutive repairs.
        for start, stop in ((0, 4), (4, 12), (12, 20), (20, 32), (32, 36)):
            k, v, f, w = (x[:, start:stop] for x in data)
            ids = chosen[:, start // 2 : stop // 2]
            rows.append(engine.step(k, v, ids, forget=f, write=w))
            self.assertEqual(engine.calls, stop // 2)
            self.assertEqual(engine.repairs, sum(p < stop for p in repairs))
        return tuple(torch.cat(parts, 1) for parts in zip(*rows, strict=True))

    def test_mixed_cuts_and_branch_gradients(self):
        raw, chosen = fixture()
        data = tuple(x.detach().requires_grad_() for x in raw)
        fp64 = tuple(x.double().requires_grad_() for x in raw)
        truth, repairs = reference(fp64, chosen)
        self.assertEqual(repairs, [4, 10, 22, 32, 34])
        actual = self.stream(data, chosen, repairs)
        state = actual[0]
        self.assertFalse(state[:, :2].count_nonzero())
        torch.testing.assert_close(state.double(), truth[0], rtol=1e-5, atol=1e-5)
        # The tiny residual mass should survive with small *relative* error.
        repaired = [p // 2 for p in repairs]
        torch.testing.assert_close(
            state[0, repaired, 1, 2, -1].double(),
            truth[0][0, repaired, 1, 2, -1],
            rtol=4e-6,
            atol=0,
        )
        for got, expected in zip(actual[1:], truth[1:], strict=True):
            torch.testing.assert_close(got.to(expected.dtype), expected, rtol=0, atol=0)

        rng = torch.Generator().manual_seed(393)
        for end in (20, 22):  # Native and repaired reads in the same cut.
            q = end // 2
            probe = 0.125 * torch.randn(state[0, q].shape, generator=rng)
            grads = torch.autograd.grad(state[0, q], data, probe, retain_graph=end == 20)
            ref = torch.autograd.grad(truth[0][0, q], fp64, probe.double(), retain_graph=end == 20)
            for dx, want in zip(grads, ref, strict=True):
                self.assertFalse(dx[:, end:].count_nonzero())
                torch.testing.assert_close(dx.double(), want, rtol=3e-5, atol=2e-5)
            if end == 22:
                # Omitted writes have zero gradients. Their forget factors remain in force.
                for dx in (grads[0], grads[1], grads[3]):
                    self.assertFalse(dx[:, [0, 20, 21]].count_nonzero())
                self.assertTrue(grads[2][:, 21].abs().sum() > 0)

        # Altering an omitted write or a later page must not reach the repaired background.
        k, v, f, w = raw
        changed = v.clone()
        changed[:, 0] = 2**24
        changed[:, 20:] = -(2**24)
        other = self.stream((k, changed, f, w), chosen, repairs)
        self.assertTrue(torch.equal(other[0][:, 11], state[:, 11]))

    def test_opposed_keys_trigger_repair_without_write_gate(self):
        k = torch.zeros(1, 6, 1, 16, 2)
        k[:, 0, ..., 0] = 20
        k[:, 1:3, ..., 0] = -20
        chosen = torch.tensor([[[-1, -1], [0, -1], [0, -1]]])
        for decay in (1.0, 0.875):
            with self.subTest(decay=decay):
                f = None if decay == 1 else torch.full((1, 6, 1, 4, 1), decay)
                engine = Adaptive()
                state = engine.step(k, torch.zeros_like(k), chosen, forget=f)[0]
                self.assertEqual((engine.calls, engine.repairs), (3, 1))
                mass = 16 * (decay**2 + decay) / (1 + math.exp(20))
                self.assertTrue(math.isclose(state[0, 2, 0, 0, -1].item(), mass, rel_tol=3e-6))

    def test_inclusive_threshold_uses_old_mass_without_latest_write(self):
        # Uniform K at width two gives exactly eight units per page per feature.
        # At p=4, pages 1 and 2 survive. Page 3 is recent and must not set the threshold.
        k = torch.zeros(1, 6, 1, 16, 2, dtype=torch.bfloat16)
        chosen = torch.tensor([[[-1, -1], [0, -1], [0, -1]]])
        for extra, expected in ((0.0, 1), (1 / 1024, 0)):
            with self.subTest(extra=extra):
                w = torch.ones(1, 6, 1, 4, 1)
                w[:, 0] = 15 / 16
                w[:, 1:3] = 1 / 32
                w[:, 2] += extra
                engine = Adaptive()
                state, keys, _, _, tokens = engine.step(k, k, chosen, write=w)
                self.assertEqual((engine.calls, engine.repairs), (3, expected))
                self.assertEqual(tokens.tolist(), [[0, 0, 32]])
                self.assertEqual(keys.dtype, torch.bfloat16)
                self.assertFalse(state[:, :2].count_nonzero())
                self.assertTrue((state[:, 2, ..., -1] == 8 * (1 / 16 + extra)).all())
