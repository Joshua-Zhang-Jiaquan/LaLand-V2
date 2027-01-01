"""Only tiny generated CPU tensors and no hardware queries."""

from copy import deepcopy
import json
import unittest

import torch

from architecture.decoder import causal_layer
from decoder_graph.body import Body
from decoder_unit import run
from decoder_unit.unit import Replay, eager, sample
from decoder_unit.validate import verify
from stream_cast.replay import exact


def independent(body, cut, distant):
    """Use native two-mask attention, ordinary backward and no checkpoint."""
    leaves = tuple(t.detach().requires_grad_(True) for t in cut[:4])
    x, state, k, v = leaves
    offset = min(131072, body.cfg.max_seq) - 64 if distant else 0
    seen = torch.tensor([3, 3] if distant else [0, 2])
    valid = (torch.arange(48)[None, :] < seen[:, None] * 16)[None]
    counts = torch.tensor([[offset, offset + 32]]) - valid.sum(-1)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        for layer in body.body:
            x, _, mass = causal_layer(layer, x, (cut.cos, cut.sin),
                                      (state, k, v, valid, counts))
        y = body.final(x)
    y.backward(cut.upstream)
    return (y.detach(), mass.detach(), *(t.grad for t in (*leaves, *body.parameters())))


class Decoder(unittest.TestCase):
    def test_repeat_invocation(self):
        cpu = torch.device("cpu")
        rng = torch.get_rng_state().clone()
        report = json.loads(json.dumps(run(cpu), allow_nan=False))
        self.assertEqual(report, verify(report, expected_mode="cpu_mirror"))
        self.assertEqual(report, run(cpu))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_two_masks_and_strided_input(self):
        body = Body("tiny")
        graph = Replay(body, sample(body, 0))
        for i in (0, 1):
            cut = sample(body, i)
            self.assertFalse(cut.upstream.is_contiguous())
            self.assertEqual(cut.upstream.stride(), graph.static.upstream.stride())
            reference = independent(deepcopy(body), cut, bool(i))
            exact(eager(body, cut), reference, "real checkpoint")
            output = graph(cut, audit=True)
            exact(output, reference, "buffer mirror")
            output[0].zero_()
            exact(graph(cut), reference, "caller mutation")
        self.assertTrue(all(t.grad is None for t in body.parameters()))

    def test_fixed_storage_and_modes(self):
        body = Body("tiny")
        cut = sample(body, 0)
        graph = Replay(body, cut)
        with self.assertRaises(ValueError):
            graph(cut._replace(upstream=cut.upstream.contiguous()))
        with self.assertRaises(ValueError):
            graph(cut._replace(keys=cut.keys.float()))
        with torch.no_grad(), self.assertRaises(ValueError):
            graph(cut)
        body.final.weight = torch.nn.Parameter(body.final.weight.detach().clone())
        with self.assertRaises(ValueError):
            graph(cut)
