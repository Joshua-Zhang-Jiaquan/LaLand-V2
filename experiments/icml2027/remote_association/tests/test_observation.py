"""Tiny synthetic CPU checks. No panel, model or checkpoint files."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import model as block
from cycle_four.model import make
from donor_65.score import read
from matched_remote.observation import _paired
from remote_association import observation as obs
from window_gain import digest


class Factor(TestCase):
    def test_mean_and_fixed_query_mass(self):
        rng = torch.Generator().manual_seed(23)
        keys = torch.randn(1, 1, 2, 32, 4, generator=rng)
        values = keys * 2
        original = block.state_of(keys, values)
        delta, mean = obs.factor(original, 32)
        v, z = original[..., :-1].double(), original[..., -1:].double()
        flat = v + delta
        torch.testing.assert_close(
            mean, values.double().mean(-2, keepdim=True), atol=1e-6, rtol=1e-6
        )
        torch.testing.assert_close(flat.sum(-2), v.sum(-2))
        q = block.phi(keys).double()
        torch.testing.assert_close((q @ flat) / (q @ z), mean.expand_as(values))
        self.assertGreater(float(((q @ v) / (q @ z) - mean).abs().max()), 0.01)
        # Uniform feature weights already have exactly the stipulated dependence.
        constant = block.state_of(
            torch.zeros(1, 1, 1, 16, 2), torch.ones(1, 1, 1, 16, 2)
        )
        self.assertFalse(obs.factor(constant, 16)[0].count_nonzero())

    def test_mass_checks_include_both_softmax_halves(self):
        x = torch.full((1, 1, 1, 4, 3), 8.0)
        bad = x.clone()
        bad[..., 0, -1] -= 1
        bad[..., 2, -1] += 1
        for t, n in (
            (x.double(), 16),
            (x, 32),
            (x, 16.0),
            (x[..., :-1], 16),
            (x * 0, 16),
            (x * float("nan"), 16),
            (bad, 16),
        ):
            with self.assertRaises(ValueError):
                obs.factor(t, n)


class Capture(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.default_generator.manual_seed(42)
        cls.net = make("F2", "tiny").eval()
        pages = torch.randint(32, (2, 768, 16))
        for j, earlier in enumerate((100, 256, 512)):
            key = torch.arange(40 + 16 * j, 56 + 16 * j)
            pages[0, 751 + 2 * j] = key
            pages[0, earlier] = key
        cls.x = pages.flatten(1)
        cls.prior, _, cls.routes = _paired(cls.net, cls.x, tail=4096, audit=False)
        cls.pin = digest(cls.routes)

    @torch.inference_mode()
    def test_independent_baseline_and_direct_audits(self):
        x, net = self.x, self.net
        before, original = x.clone(), self.prior.copy()
        with (
            patch.object(net, "commit", wraps=net.commit) as commit,
            patch.object(
                net.copy_head, "combine", side_effect=AssertionError("pointer active")
            ),
        ):
            scores, audits = obs._measure(
                net, x, self.prior, self.pin, tail=4096, audit=True
            )
            self.assertEqual(
                [c.args[0].size(1) for c in commit.call_args_list],
                [4096, 7936, 12032, 7936, 12032] * 2,
            )
        self.assertEqual(
            audits, [dict(direct=True, mutation=True, zero=True, mass=True)] * 4
        )
        self.assertEqual(scores.shape, (2, 2, 256))
        self.assertEqual(scores.dtype, np.float32)
        self.assertTrue((scores != self.prior[:, [9, 16]]).any())
        ordinary, checks = obs._measure(
            net, x, self.prior, self.pin, tail=4096, audit=False
        )
        self.assertEqual(checks, [])
        np.testing.assert_array_equal(ordinary, scores)
        self.assertTrue(torch.equal(x, before))
        np.testing.assert_array_equal(self.prior, original)

        # Compare one independent arithmetic reconstruction to the original
        # reader's pointer-off channel. Also replay the writer with a changed
        # initial accumulator to check that subsequent KV writes don't depend on it.
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            view = torch.cat((x[1:, :4096], x[:1, 4096:]), 1)
            opening = net.commit(view[:, :4096])
            old = opening.full.double()
            flat = old[..., -1:] * (
                old.sum(-2, keepdim=True) / old[..., -1:].sum(-2, keepdim=True)
            )
            delta = flat - old
            state = net.commit(view[:, 4096:-256], state=opening)
            projected = state._replace(
                full=(state.full.double() + delta).float(),
                prior=(state.prior.double() + delta).float(),
            )
            _, direct, _ = read(net, view, projected, torch.tensor([self.routes[0][0]]))
            np.testing.assert_array_equal(direct[1].numpy(), scores[0, 1])
            earlier = opening._replace(full=flat.float())
            other = net.commit(view[:, 4096:-256], state=earlier)
            for name in ("keys", "values"):
                self.assertTrue(
                    torch.equal(
                        getattr(other, name).dense(), getattr(state, name).dense()
                    )
                )
            for a, b in ((other.full, projected.full), (other.prior, projected.prior)):
                self.assertTrue(torch.equal(a[..., -1], b[..., -1]))
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-4)

    @torch.inference_mode()
    def test_invalid_inputs_and_bindings(self):
        x, prior = self.x, self.prior
        with self.assertRaises(ValueError):
            obs.measure(self.net, x, prior, self.pin)
        wrong = prior.copy()
        wrong[0, 9, 0] += 1
        for ids, ref, ordered, audit in (
            (x.float(), prior, self.pin, False),
            (x - 100, prior, self.pin, False),
            (x[:1], prior, self.pin, False),
            (x, prior.astype(float), self.pin, False),
            (x, prior[:, :-1], self.pin, False),
            (x, prior, self.pin, 1),
            (x, prior * np.nan, self.pin, False),
            (x, prior, None, False),
            (x, wrong, self.pin, False),
            (x, prior, digest(self.routes[::-1]), False),
        ):
            with self.assertRaises(ValueError):
                obs._measure(self.net, ids, ref, ordered, tail=4096, audit=audit)

    @torch.inference_mode()
    def test_current_logit_mutation_detected(self):
        net, view = self.net, self.x[:1]
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            start = net.commit(view[:, :4096])
            past = net.commit(view[:, 4096:-256], state=start)
            projected = obs._patch(past, obs.factor(start.full, 4096)[0])
            routes = obs._routes(net, view, projected, 8192)
            loss, proof = obs._off(net, view, projected, 8192, routes, audit=True)
            original = net.logits
            calls = 0

            def leak(h):
                nonlocal calls
                y = original(h)
                calls += 1
                if calls == 2:
                    y[obs._EDIT - 64, 0] += 1
                return y

            with (
                patch.object(net, "logits", leak),
                self.assertRaisesRegex(ValueError, "before observing"),
            ):
                obs._mutation(net, view, projected, 8192, routes, loss, proof)
