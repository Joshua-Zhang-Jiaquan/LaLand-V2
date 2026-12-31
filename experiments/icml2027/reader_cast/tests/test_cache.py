"""Only tiny random CPU weights and generated IDs."""

import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from cycle_four import model
from dual_greedy import Session
from reader_cast.cache import request
from reader_cast.probe import Probe
from reader_cast.run import counters, summarize, trial, validate
import reader_cost as ref


def tiny():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return model.make("F2", "tiny").eval()


PREFIX = (list(range(8)) * 8)[:61]
IDS = [5, 6, 7, 0, 1]


def raw(net, key, continuation):
    values = []
    with request(net, key) as r:
        r.prefill(PREFIX)
        for token in continuation:
            e = r.emit()
            values.append(
                (e.logits.tobytes(), e.ids, e.valid, e.pointer, e.log_keep, e.log_copy)
            )
            r.append(token)
    return values


class Cache(unittest.TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertFalse(torch.cuda.is_initialized())
        self.net = tiny()

    def test_exact_outputs_and_prefix_isolation(self):
        before = [p._version for p in self.net.parameters()]
        reference = raw(self.net, "U", IDS)
        self.assertEqual(raw(self.net, "R", IDS), reference)
        alternate = IDS[:3] + [34, 35]
        changed = raw(self.net, "R", alternate)
        self.assertEqual(changed, raw(self.net, "U", alternate))
        self.assertEqual(changed[:4], reference[:4])
        self.assertNotEqual(changed[4], reference[4])
        self.assertEqual(before, [p._version for p in self.net.parameters()])

    def test_scope_and_exception(self):
        with self.assertRaisesRegex(RuntimeError, "test unwind"):
            with request(self.net, "R") as r:
                r.prefill(PREFIX)
                r.emit()
                self.assertTrue(r.cache.copies)
                raise RuntimeError("test unwind")
        self.assertFalse(r.cache.copies)
        self.assertFalse(torch.is_autocast_enabled("cpu"))
        self.assertFalse(torch.is_inference_mode_enabled())
        with request(self.net, "R") as other:
            self.assertFalse(other.cache.copies)
            with self.assertRaisesRegex(ValueError, "fresh eval"):
                r.emit()

    def test_ordinary_master_guard(self):
        with self.assertRaisesRegex(ValueError, "changed model"):
            with request(self.net, "R") as r:
                r.prefill(PREFIX)
                r.emit()
                self.net.projection.weight.add_(1)
                r.emit()
        self.assertFalse(r.cache.copies)
        with self.assertRaisesRegex(ValueError, "fresh eval"):
            with request(self.net.train(), "R"):
                self.fail("accepted training mode")

    def test_mixed_dtypes_and_views(self):
        w = self.net.projection.weight
        with request(self.net, "R") as r:
            with r.cache:
                for view in (w, w.T, w[1:], w[:-1]):
                    x = torch.ones(2, view.shape[1])
                    for activation in (x, x.bfloat16()):
                        y = F.linear(activation, view)
                        self.assertEqual(y.dtype, torch.bfloat16)
                        self.assertTrue(
                            torch.equal(y, F.linear(activation, view.bfloat16()))
                        )
                self.assertEqual(len(r.cache.copies), 4)
                with torch.autocast("cpu", enabled=False):
                    out = F.linear(x, w)
                    self.assertEqual(out.dtype, torch.float32)
                    self.assertTrue(torch.equal(out, x @ w.T))
                    self.assertEqual(len(r.cache.copies), 4)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, "nested"):
                with request(self.net, "R"):
                    self.fail("accepted nested autocast")

    def test_probe_agreement_and_rejection(self):
        with request(self.net, "U") as r:
            truth = list(Session(r, PREFIX).teacher_forced(IDS))

        def replay(key, mode):
            p = Probe(self.net, mode)
            with request(self.net, key, p) as r:
                iterator = Session(r, PREFIX).teacher_forced(IDS)
                self.assertEqual([p.step(iterator) for _ in IDS], truth)
                return counters(p, r.cache)

        phase = {key: replay(key, "phase") for key in "UR"}
        cast = {key: replay(key, "cast") for key in "UTR"}
        validate(phase, cast, len(IDS))
        for key in ("U", "R"):
            self.assertGreater(cast[key]["totals"]["denoiser"]["copies"], 0)
        bad = copy.deepcopy(cast)
        bad["R"]["steps"]["vocabulary"]["tied"][1] = 1
        bad["R"]["totals"]["vocabulary"]["tied"] += 1
        with self.assertRaisesRegex(ValueError, "reduced"):
            validate(phase, bad, len(IDS))

    def test_two_block_reader_cost_binding(self):
        # Tiny, cyclic stand-in for full-width D. Only relax the length
        # checks in this isolated test. Preserve the actual refiner hooks.
        class TinyLocal(ref.Local):
            def __init__(self, base, window):
                self.base = base
                self.vocab = base.vocab
                self.window = window
                self.before = 0

        x = list(range(8)) * 8
        y = x[:33]
        with (
            patch.object(ref, "Local", TinyLocal),
            patch.object(ref, "PREFIX", len(x)),
            patch.object(ref, "ACCEPT", len(y)),
            patch.dict(ref.CONFIG, {"D": (len(x), 2)}),
        ):
            with (
                torch.inference_mode(),
                torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            ):
                expected, _ = ref.trial(self.net, "D", x, y)
            result = trial(self.net, "R", x, y, expected)
            self.assertEqual(result["signature"], expected["signature"])
            probe = trial(self.net, "R", x, y, expected, "cast")
            self.assertEqual(probe["totals"]["vocabulary"]["tied"], 1)
            self.assertEqual(probe["steps"]["vocabulary"]["copies"][32], 0)

    def test_pairs(self):
        u = dict(cpu=[3, 4, 5], wall=[4, 5, 6], key="U", signature="same")
        r = dict(cpu=[3, 1, 2], wall=[5, 2, 3], key="R", signature="same")
        out = summarize([[u, r], [r, u]], "same")
        self.assertEqual(out["cpu"]["total"]["U_over_R"], [2.0, 2.0])
        self.assertEqual(out["wall"]["total"]["median"], 1.5)
        with self.assertRaises(ValueError):
            summarize([[u, r], [u, r]], "same")
        with self.assertRaises(ValueError):
            summarize([[u, r], [r, u]], "other")
