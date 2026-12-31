"""Tiny CPU rows only. Exercise the original forward and both private variants."""

import gc
from contextlib import nullcontext
from types import SimpleNamespace
import unittest

import torch

import stream_c4
from architecture import corruption, network
from cycle_four import model
from stream_cast.replay import exact, gradients
from stream_outer.model import make, observe, row_scope


def generated(sparse=False):
    width = 288 if sparse else 256
    ids = torch.randint(96, (1, width), generator=torch.Generator().manual_seed(42))
    # A repeated phrase straddles a group boundary.
    ids[:, 124:132] = ids[:, 16:24]
    answers = torch.zeros_like(ids)
    if sparse:
        answers[:, 124:132] = 1
        answers[:, -3:] = 1
    return ids, *corruption(ids, answers, 42, decoder="ar")


def run(net, row, trace):
    net.train()
    monitor = observe(net) if trace else nullcontext()
    with monitor as events, row_scope(net) as lease:
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            out = net(*row, segment=64, group=2, seeds=[42])
            loss = out[0].sum() / row[-1].sum()
        loss.backward()
    if net._lease is not None or getattr(net, "_trace", None) is not None:
        raise AssertionError("row context escaped")
    if lease.casts != 1 or lease.backward != 1 or not lease.replay:
        raise AssertionError("changed vocabulary lease")
    return tuple(x.detach().clone() for x in (*out, loss)), gradients(net), events


class Parity(unittest.TestCase):
    def compare(self, arm, mode, *, sparse=False):
        row = generated(sparse)
        chunk = 13 if sparse else None
        width = row[0].size(1)
        segments = list(range(0, width, 64))
        groups = list(range(0, width, 128))
        original = network.stream_checkpoint
        reference = stream_c4.make(arm, mode, ce_chunk=chunk)
        outputs, grads, _ = run(reference, row, False)
        self.assertGreater(len(grads), 0)
        for bypass in (False, True):
            net = make(arm, mode, bypass=bypass, ce_chunk=chunk)
            net.load_state_dict(reference.state_dict(), strict=True)
            self.assertIs(type(net.refiner), type(reference.refiner))
            self.assertIs(type(net.copy_head), type(reference.copy_head))
            self.assertIs(type(net)._segment, type(reference)._segment)
            self.assertIs(type(net).prepare, type(reference).prepare)
            self.assertIs(type(net)._ce, type(reference)._ce)
            result, observed, events = run(net, row, True)
            self.assertIs(network.stream_checkpoint, original)
            exact(outputs, result, "stats and normalized CE")
            exact(grads, observed, "all named gradients")
            self.assertEqual(events.groups, groups)
            self.assertEqual(events.registered, segments)
            self.assertEqual(events.forward, segments)
            self.assertCountEqual(events.backward, segments)
            self.assertFalse(events._inside)
            if bypass:
                self.assertEqual(events.group_replay, [])
                self.assertEqual(events.rebuilt, [])
                self.assertEqual(events.nested, [])
            else:
                self.assertCountEqual(events.group_replay, groups)
                # Backward can interrupt the final segment registration of
                # each group. Count actual body entries separately.
                nonfinal = {i for i in segments if i + 64 < width and (i + 64) % 128}
                self.assertTrue(nonfinal <= set(events.nested))
                self.assertEqual(len(set(events.nested)), len(events.nested))
                self.assertTrue(set(groups) <= set(events.rebuilt) <= set(segments))
                self.assertTrue(set(events.nested) <= set(events.rebuilt))
                self.assertEqual(len(set(events.rebuilt)), len(events.rebuilt))
            del net
            gc.collect()

    def test_ordinary(self):
        with torch.random.fork_rng(devices=[]):
            for arm in model.ARMS:
                for mode in ("cast", "both"):
                    with self.subTest(arm=arm, mode=mode):
                        torch.default_generator.manual_seed(42)
                        self.compare(arm, mode)

    def test_sparse_tail_and_uneven_ce(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(43)
            self.compare("H2", "both", sparse=True)

    def test_no_observer(self):
        row = generated()
        reference = stream_c4.make("F1", "cast")
        net = make("F1", "cast", bypass=True)
        net.load_state_dict(reference.state_dict(), strict=True)
        exact(run(reference, row, False), run(net, row, False), "unobserved bypass")

    def test_reject_misuse(self):
        for arm, mode, bypass in (
            ("HF", "cast", True),
            ("H1", "retain", True),
            ("F1", "native", False),
            ("F2", "both", 1),
        ):
            with self.assertRaises(ValueError):
                make(arm, mode, bypass=bypass)
        net = make("H2", "both", bypass=True)
        row = generated()
        with self.assertRaises(ValueError):
            net(*row, segment=64, group=2)
        for options in (dict(group=4), dict(group=2, ck=False), dict(group=2, policy=(0, 13, 0))):
            with self.assertRaises(ValueError), observe(net), row_scope(net):
                net(*row, segment=64, **options)
            self.assertIsNone(net._lease)
            self.assertIsNone(net._trace)
        net.refiner = torch.nn.Identity()
        with self.assertRaisesRegex(ValueError, "aligned cycle-four"), row_scope(net):
            net(*row, segment=64, group=2)


class Rounding(unittest.TestCase):
    def test_regrouping_changes_native_fp32_forward(self):
        # Run the real reduction over controlled segment statistics. Every
        # segment is positive. The large term is exactly at an FP32 boundary.
        terms = (2**24, 1, 1, 1)

        def segment(ids, mask, t, weight, past, offset, *rest):
            self.assertEqual(past, offset or None)
            z = torch.zeros(7, 1, dtype=torch.float32)
            z[0] = terms[offset // 32]
            return z, offset + 32

        fake = SimpleNamespace(
            cfg=SimpleNamespace(max_seq=128, refinement="deterministic"),
            training=True,
            _segment=segment,
        )
        ids = torch.zeros(1, 128, dtype=torch.long)
        row = (ids, *corruption(ids, ids, 42, decoder="ar"))

        def loss(group):
            return network.Model.forward(fake, *row, segment=32, group=group, ck=False)[0].item()

        self.assertEqual(loss(2), 2**24 + 2)
        self.assertEqual(loss(4), 2**24)
