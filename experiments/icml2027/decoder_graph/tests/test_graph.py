"""CPU-only generated tests. No CUDA graph, device query, document or checkpoint."""

from copy import deepcopy
from unittest import TestCase

import torch

from architecture.decoder import causal_layer
from decoder_graph.body import Body, Replay, fixture
from decoder_graph.measure import run
from stream_cast.replay import exact


def independent(net, cut, case):
    """Use the original two-mask implementation and backward() on independent leaves."""
    x, state, keys, values = inputs = [v.clone().requires_grad_(True) for v in cut[:4]]
    seen = [0, 2] if case == 0 else [3, 3]
    ok = (torch.arange(48)[None] < torch.tensor(seen)[:, None] * 16)[None]
    offset = 0 if case == 0 else min(131072, net.cfg.max_seq) - 64
    bg = torch.tensor([[offset, offset + 32]]) - ok.sum(-1)
    net.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for layer in net.body:
            x, _, mass = causal_layer(
                layer, x, (cut.cos, cut.sin), (state, keys, values, ok, bg)
            )
        y = net.final(x)
    y.backward(cut.upstream)
    return (y.detach(), mass.detach(), *(p.grad for p in (*inputs, *net.parameters())))


class Decoder(TestCase):
    def test_buffer_orchestration_adamw_and_restore(self):
        report = run()
        self.assertEqual(report["mode"], "cpu_buffer_simulation")
        self.assertEqual((report["layers"], report["width"]), (4, 64))
        self.assertNotIn("paired", report)
        self.assertTrue(report["checks"]["restored_second"])
        self.assertEqual(len(report["checks"]["preclip_norms"]), 2)
        self.assertTrue(all(n > 1 for n in report["checks"]["preclip_norms"]))

    def test_two_mask_reference_and_retained_results(self):
        net = Body("tiny")
        reference = deepcopy(net)
        a, b = fixture(net, 0), fixture(net, 1)
        replay = Replay(net, a)
        left = replay(a)
        right = replay(b)
        exact(left, independent(reference, a, 0), "no background")
        exact(right, independent(reference, b, 1), "distant background")
        self.assertEqual(len(right), 6 + len(list(net.parameters())))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertEqual(left[3].count_nonzero().item(), 0)
        self.assertGreater(right[3].count_nonzero().item(), 0)
        right[0].zero_()
        self.assertFalse(torch.equal(right[0], replay(b)[0]))

    def test_refuse_input_drift_and_parameter_replacement(self):
        net = Body("tiny")
        cut = fixture(net, 0)
        replay = Replay(net, cut)
        for invalid in (
            cut._replace(sin=cut.sin[..., :-1]),
            cut._replace(keys=cut.keys.float()),
            cut._replace(upstream=cut.upstream.detach().requires_grad_()),
            cut._replace(x=cut.x.transpose(-2, -1)),
        ):
            with self.assertRaisesRegex(ValueError, "changed cut"):
                replay(invalid)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "changed cut"):
            replay(cut)
        old = net.final.weight
        net.final.weight = torch.nn.Parameter(old.detach().clone())
        with self.assertRaisesRegex(ValueError, "parameter storage"):
            replay(cut)

    def test_hardware_is_never_the_default(self):
        for args in (
            dict(size="200m"),
            dict(pairs=3),
            dict(repeats=0),
            dict(cuda_index=-1),
        ):
            with self.assertRaises(ValueError):
                run(**args)
