"""Independent checks of checkpoint placement and CE reentry on generated rows."""

from types import SimpleNamespace
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from architecture import network, preset
from confirmation_training.binding import bind
from selective_replay.policy import Policy, SCHEDULES
from stream_cast.candidate import Research


def config(size, ar):
    return preset(
        size,
        retrieval="lexical",
        supervision="none",
        copy_dim=64,
        hierarchy=not ar,
        decoder="ar" if ar else "diffusion",
        refinement="deterministic",
        rounds=2,
        ce_chunk=13 if size == "tiny" else 256,
    )


class Capture:
    """Observe the arguments received by the next class in the method resolution order."""

    def prepare(self, blocks, rot, ck, labels, past, **kwargs):
        return ck, labels, kwargs["streamed"], kwargs["keep_encoder"]

    def denoise(self, noisy, t, rot, plan, bank, ck, keep_body, streamed):
        return ck, streamed, keep_body

    def _ce(self, features, targets, cache):
        return ("kept", targets)


FLAGS = dict(use_reentrant=False, preserve_rng_state=False)


def segment(self, ids, mask, t, weight, past, offset, ck, evidence, teacher, seeds, policy):
    # An empty call still occupies ordinal zero. Vary the lengths to expose order.
    outputs = []
    for length in (0, 13, 13, 3):
        outputs.append(checkpoint(self._ce, None, length, None, **self.flags))
    return ck, policy, outputs


def deferred(fn, features, targets, cache, **flags):
    return ("deferred", targets, flags)


class Probe(Policy, Capture):
    training = True
    flags = FLAGS

    def __init__(self, ar):
        self.cfg = config("1b", ar)
        self.encoder = range(0 if ar else 20)
        self.body = range(36 if ar else 16)

    def invoke(self, ck=True, policy=None):
        private = SimpleNamespace(Model=SimpleNamespace(_segment=segment), checkpoint=deferred)
        call = bind(Policy._segment, network=private)
        ids = torch.zeros((1, 32), dtype=torch.long)
        return call(self, ids, None, None, None, None, 0, ck, None, None, None, policy)


class Observe(Policy, Research):
    """Use the real segment and checkpoint functions with a private call recorder."""

    def _segment(self, *args):
        targets = []
        self.calls.append((args[5], targets))

        def record(fn, features, y, cache, **flags):
            targets.append((tuple(y.tolist()), flags))
            return checkpoint(fn, features, y, cache, **flags)

        private = SimpleNamespace(Model=network.Model, checkpoint=record)
        return bind(Policy._segment, network=private)(self, *args)


class PolicyTest(unittest.TestCase):
    def test_full_schedule_table(self):
        # Expected encoder and body lengths for H/L, flat body length and kept CE calls.
        expected = {
            "native": (0, 0, 0, 0),
            "cast": (0, 0, 0, 0),
            "ce2": (0, 0, 0, 2),
            "layer1": (1, 0, 1, 0),
            "local": (1, 0, 1, 2),
            "head": (0, 0, 0, 4),
            "body": (20, 16, 36, 0),
            "both": (20, 16, 36, 4),
        }
        self.assertEqual(SCHEDULES, tuple(expected))
        for ar in (False, True):
            probe = Probe(ar)
            for schedule, (enc, dec, flat, kept) in expected.items():
                probe.schedule = schedule
                self.assertEqual(
                    probe.prepare(None, None, True, True, None, streamed=True),
                    (True, True, True, 0 if ar else enc),
                )
                self.assertEqual(
                    probe.denoise(None, None, None, None, None, True, 0, True),
                    (True, True, flat if ar else dec),
                )
                calls = [
                    ("kept", n) if i < kept else ("deferred", n, FLAGS)
                    for i, n in enumerate((0, 13, 13, 3))
                ]
                for _ in range(2):
                    self.assertEqual(probe.invoke(), (True, None, calls))

    def test_flags_and_boundaries(self):
        probe = Probe(False)
        for invalid in (None, "allocator", 1, []):
            probe.schedule = invalid
            with self.assertRaises(ValueError):
                probe.invoke()
        probe.schedule = "both"
        with self.assertRaises(ValueError):
            probe.invoke(ck=False)
        with self.assertRaises(ValueError):
            probe.invoke(policy=(0, 13, 0))
        with self.assertRaises(ValueError):
            probe.prepare(None, None, True, streamed=True, keep_encoder=1)
        with self.assertRaises(ValueError):
            probe.denoise(None, None, None, None, None, True, 0, False)
        for flag in FLAGS:
            probe.flags = {**FLAGS, flag: True}
            with self.assertRaises(ValueError):
                probe.invoke()

    def test_reentry_resets_each_segment(self):
        original = network.stream_checkpoint, network.Model._segment, network.Model.forward
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(25076)
            model = Observe(config("tiny", True)).train()
        model.schedule = "local"
        ids = torch.arange(128).view(1, -1) % model.cfg.text_vocab
        mask = torch.zeros((1, 4, 32), dtype=torch.bool)
        t = torch.ones((1, 4), dtype=torch.long)
        expected = {
            start: [
                (tuple(chunk.tolist()), FLAGS) for chunk in ids[0, start : start + 64].split(13)[2:]
            ]
            for start in (0, 64)
        }
        for group in (2, 1):
            model.calls = []
            model.zero_grad(set_to_none=True)
            with model.one_row():
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    result = model(
                        ids,
                        mask,
                        t,
                        torch.ones_like(mask, dtype=torch.float32),
                        segment=64,
                        group=group,
                        ck=True,
                        policy=None,
                        seeds=[109],
                    )
                self.assertEqual(model.calls, list(expected.items()))
                result[0].sum().backward()
            # Non-reentrant checkpointing can stop an outer replay early.
            replays = model.calls[2:]
            for start, seen in replays:
                self.assertEqual(seen, expected[start][: len(seen)])
            for item in expected.items():
                self.assertIn(item, replays)
            self.assertIsNone(model._lease)
            self.assertIs(network.checkpoint, checkpoint)
            self.assertEqual(
                original, (network.stream_checkpoint, network.Model._segment, network.Model.forward)
            )
