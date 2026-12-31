"""Generated CPU tests of the sparse, shared-decoder alternative."""

from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from compact_pointer import rebuild
from cycle_four.model import make
from pointer_posterior import network as reference


def generated(arm, batch, n=8):
    torch.default_generator.manual_seed(721)
    net = make(arm, "tiny").eval()
    # Give reliability and alignment observable effects with synthetic parameters.
    net.copy_head.reliability.weight.normal_(std=0.03)
    net.copy_head.shift.weight.normal_(std=0.02)
    x = torch.randint(64, (batch, 1536 + 32 * n))
    past = net.commit(x[:, :1024])
    past = net.commit(x[:, 1024:1536], state=past)
    labels = x[:, 1536:].reshape(batch, n, 32)
    rot = net.rotation(labels, 1536)
    with reference.trace(net.refiner) as streams:
        plan, bank, pairs, _, carry = net.prepare(labels, rot, False, False, past, diagnostics={})
    hidden, _, _ = net.denoise(labels, labels.new_ones(labels.shape[:2]), rot, plan, bank)
    pos = 96 + 2 * torch.arange(n)
    return net, carry, pairs, bank[5], streams, pos, labels, hidden


class Reads(TorchDispatchMode):
    """Observe actual row and page addresses in each archive tensor index."""

    def __init__(self, carry):
        super().__init__()
        self.seen = {"values": [], "ids": []}
        self.sources = {}
        for key, bank in (("values", carry.values), ("ids", carry.copy_ids)):
            start = 0
            for chunk in bank.chunks:
                self.sources[chunk.data_ptr()] = key, start
                start += chunk.size(1)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.index.Tensor and args[0].data_ptr() in self.sources:
            key, start = self.sources[args[0].data_ptr()]
            i, j = args[1]
            self.seen[key].extend(zip(i.tolist(), (j + start).tolist(), strict=True))
        return func(*args, **(kwargs or {}))


def terms(net, labels, hidden, address):
    body = hidden[..., : net.cfg.d_model]
    shift = net.copy_head.adjustment(body, address.recent, labels, address)
    return net.copy_head.terms(torch.cat([body, shift], -1), address)


class Check(TestCase):
    def compare(self, inputs, redirects):
        net, carry, pairs, primary, streams, pos, labels, hidden = inputs
        alternate = pairs.clone()
        for row, t in redirects:
            # Reach the earlier chunks and the latest legal page of this query.
            alternate[row, t] = torch.tensor([row, pos[t] - 2])
            if torch.equal(alternate[row, t], pairs[row, t]):
                alternate[row, t] = pairs[row, t].flip(-1)
        if len(redirects) > 1:
            alternate[redirects[-1]] = pairs[redirects[-1]].flip(-1)
        if len(pairs) > 1:
            pos = pos.expand(len(pairs), -1)
        # Use a noncontiguous input even when the requested set is contiguous.
        alternate = torch.stack([alternate, alternate], -1)[..., 0]
        changed = (pairs != alternate).any(-1)
        actual = [tuple(p) for p in changed.nonzero().tolist()]
        self.assertEqual(actual, sorted(redirects))
        frozen = [x.clone() for x in (*primary, *streams[0], *streams[1])]
        expected = reference.rebuild(net, carry, alternate, primary.recent, streams)
        sizes = []
        with ExitStack() as stack:
            for fn in ("commit", "prepare", "denoise", "logits"):
                stack.enter_context(patch.object(net, fn, side_effect=AssertionError(fn)))
            for name, layer in (
                ("reader", net.refiner.key),
                ("copy", net.copy_head.k),
                ("query", net.refiner.query),
                ("gates", net.refiner.gates),
                ("copy gate", net.copy_head.gate),
            ):
                hook = layer.register_forward_pre_hook(
                    lambda _, x, name=name: sizes.append((name, x[0].numel() // x[0].size(-1)))
                )
                stack.callback(hook.remove)
            reads = stack.enter_context(Reads(carry))
            result = rebuild(net, carry, pairs, alternate, primary, streams, positions=pos)
        fetches = sorted((r, p) for r, t in redirects for p in alternate[r, t].tolist())
        for rows in reads.seen.values():
            self.assertEqual(sorted(rows), fetches)
        k = len(redirects) * 32
        self.assertEqual(sorted(sizes), [("copy", k), ("reader", k)] if k else [])
        self.assertIs(result.valid, primary.valid)
        self.assertIs(result.recent, primary.recent)
        self.assertEqual(result is primary, not redirects)
        for x, y in zip(frozen, (*primary, *streams[0], *streams[1]), strict=True):
            self.assertTrue(torch.equal(x, y))
        for x, y, z in zip(primary, expected, result, strict=True):
            self.assertTrue(torch.equal(x[~changed], z[~changed]))
            if y.is_floating_point():
                torch.testing.assert_close(z, y, rtol=1e-5, atol=2e-6)
            else:
                self.assertTrue(torch.equal(z, y))
        baseline = net.copy_head.terms(hidden, primary)
        for x, y, z in zip(
            baseline,
            terms(net, labels, hidden, expected),
            terms(net, labels, hidden, result),
            strict=True,
        ):
            self.assertTrue(torch.equal(x[~changed], z[~changed]))
            torch.testing.assert_close(z, y, rtol=1e-5, atol=2e-6)

    @torch.inference_mode()
    def test_sequences(self):
        for arm in ("F1", "F2"):
            for bf16 in (False, True):
                with (
                    self.subTest(arm=arm, bf16=bf16),
                    torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False),
                ):
                    inputs = generated(arm, 1)
                    for redirects in (
                        [],
                        [(0, 0)],
                        [(0, 3)],
                        [(0, 7)],
                        [(0, 0), (0, 4), (0, 6)],
                        [(0, i) for i in range(8)],
                    ):
                        self.compare(inputs, redirects)
                    self.compare(generated(arm, 1, n=1), [(0, 0)])
                    self.compare(generated(arm, 3), [(2, 0), (0, 3), (2, 4), (2, 7)])

    @torch.inference_mode()
    def test_future_redirects_do_not_move_earlier_prediction(self):
        # Changing the number of later redirects changes GEMM geometry. The
        # existing causal audit still requires exact earlier terms.
        for bf16 in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                net, carry, pairs, bank, trace, pos, labels, h = generated("F2", 1)
                alternate = pairs.clone()
                alternate[:, 2] = pairs[:, 2].flip(-1)
                one = rebuild(net, carry, pairs, alternate, bank, trace, positions=pos)
                alternate[:, 3:] = pairs[:, 3:].flip(-1)
                more = rebuild(net, carry, pairs, alternate, bank, trace, positions=pos)
                for x, y in zip(
                    terms(net, labels, h, one), terms(net, labels, h, more), strict=True
                ):
                    self.assertTrue(torch.equal(x[:, :3], y[:, :3]))

    @torch.inference_mode()
    def test_fail_closed(self):
        net, carry, pairs, primary, streams, pos, _, _ = generated("F2", 1)

        def call(target=pairs, address=primary, positions=pos, evidence=streams):
            return rebuild(net, carry, pairs, target, address, evidence, positions=positions)

        for at in (pos[0] - 1, pos[0], -1, pairs[0, 0, 1]):
            bad = pairs.clone()
            bad[0, 0, 0] = at
            with self.assertRaisesRegex(ValueError, "historical"):
                call(target=bad)
        with self.assertRaisesRegex(ValueError, "absolute"):
            call(positions=pos + 2)
        with self.assertRaisesRegex(ValueError, "valid mask"):
            call(address=primary._replace(valid=~primary.valid))
        with self.assertRaisesRegex(ValueError, "trace"):
            call(evidence=(streams[0][:1], streams[1]))
        net.train()
        with self.assertRaisesRegex(ValueError, "inference"):
            call()
        net.eval()
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            self.assertRaisesRegex(ValueError, "inference"),
        ):
            call()
