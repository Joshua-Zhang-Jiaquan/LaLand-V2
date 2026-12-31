"""Only generated tiny tensors are executed. Long rows use configuration metadata."""

from dataclasses import replace
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from confirmation_training.binding import bind
import state_joint
from state_joint import audit
from state_loop import model, recipe
import state_scale as scale
from stream_cast.replay import exact


class Guards(TestCase):
    def test_shapes_without_models(self):
        with patch.object(state_joint, "_speed", side_effect=AssertionError("no weights")):
            for arm in model.ARMS:
                c = recipe.Recipe(**recipe.design(arm))
                for width in (131072, 262144, 524288):
                    d = scale.describe(arm, width)
                    self.assertEqual(d["teacher"], (1, width, 640))
                    self.assertEqual(d["table"], (248320, 256))
                    self.assertEqual(d["max_logits"], (256, 248070))
                    self.assertEqual(d["segments"], width // 4096)
                    self.assertEqual(d["groups"], width // 65536)
                    self.assertEqual(d["ordinary_tiles"], width // 256)
                    steps = [i for i, s in enumerate(scale.STEPS, 1) if s[1] == width]
                    for step in (steps[0], steps[-1]):
                        self.assertEqual(scale._recipe(c, step, width), ("200m", 4096))
                    for step in (steps[0] - 1, steps[-1] + 1):
                        with self.assertRaises(ValueError):
                            scale._recipe(c, step, width)

    def test_reject_unsupported(self):
        for width in (0, 256, 16384, 65536, 131072.0, 524320):
            with self.assertRaises(ValueError):
                scale.describe("P2", width)
        for kw in (
            dict(size="tiny"),
            dict(size="1b"),
            dict(group=8),
            dict(segment=8192),
            dict(ce_tile=512),
            dict(ce_tile=13),
            dict(ce_tile=True),
        ):
            with self.assertRaises(ValueError):
                scale.describe("P1", 131072, **kw)
        with self.assertRaises(ValueError):
            scale.make("H1", "200m")
        with self.assertRaises(ValueError):
            scale.make("D2", "1b")
        c = recipe.Recipe(**recipe.design("D2"))
        c.stream["524288"] = [4096, 8]
        with self.assertRaises(ValueError):
            scale._recipe(c, len(scale.STEPS), 524288)
        with self.assertRaises(ValueError):
            scale._recipe(recipe.Recipe(**recipe.design("P1", 120)), len(scale.STEPS), 524288)

    def test_fail_before_loading_and_reject_mismatched_width(self):
        c = recipe.Recipe(**recipe.design("P1"))
        for step, member in ((1, 0), (len(scale.STEPS), 16)):
            with self.assertRaises(ValueError):
                scale.inputs(object(), 0, [member], step, "cpu", c)
        sample, _ = audit.fixture(2)
        with self.assertRaisesRegex(ValueError, "wrong width"):
            scale.inputs(sample, 0, [0], len(scale.STEPS), "cpu", c)

    def test_mismatched_plan_and_teacher(self):
        net = scale.make("D1")
        data, target = audit.fixture(2)

        def sample(arm):
            return scale.inputs(data, 0, [0], 2, torch.device("cpu"), audit.settings(arm))

        row, _, seeds = sample("D1")

        def attempt(row, teacher, seeds):
            with scale.row_scope(net):
                net(*row, segment=64, group=2, teacher=teacher, seeds=seeds)

        for bad, target_row, seed in (
            (sample("P1")[0], target[:1], seeds),
            (row, target[:1], [0]),
            (row, target[:1, :, :-1], seeds),
            (row, target[:1].clone().requires_grad_(), seeds),
        ):
            with self.assertRaisesRegex(ValueError, "mismatched"):
                attempt(bad, target_row, seed)
            self.assertIsNone(net._lease)
        net.cfg = replace(net.cfg, ce_chunk=512)
        with self.assertRaisesRegex(ValueError, "changed student"):
            attempt(row, target[:1], seeds)


class Tiny(TestCase):
    def test_exact_joint_replay(self):
        self.assertEqual(torch.get_num_threads(), 1)
        recorded = json.loads(Path(audit.__file__).with_name("work.json").read_text())
        factories = (audit.machine, bind(audit.machine, make=scale.make))
        steps = (audit._step, bind(audit._step, _row=bind(audit._row, inputs=scale.inputs)))
        samples = [audit.fixture(i) for i in (1, 2)]
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                cfg = audit.settings(arm)
                pairs = [factory(arm, True) for factory in factories]
                meters = [audit.CounterMode(net.cfg) for net, _ in pairs]
                for step, sample in enumerate(samples, 1):
                    if step == 2:
                        pairs = [
                            bind(audit.reference.restore, machine=factory)(*pair, arm, True)
                            for factory, pair in zip(factories, pairs, strict=True)
                        ]
                    exact(*map(audit._registration, pairs), "registration")
                    exact(*(net.state_dict() for net, _ in pairs), "weights")
                    exact(*(dict(net.named_buffers()) for net, _ in pairs), "teacher basis")
                    original = sample[1].clone()
                    a, b = [
                        run(pair, True, meter, cfg, sample, step)
                        for run, pair, meter in zip(steps, pairs, meters, strict=True)
                    ]
                    exact(a, b, "inputs, row losses, replay, gradients, clipping and AdamW")
                    exact(original, sample[1], "teacher mutation")
                for meter in meters:
                    self.assertEqual(meter.calls, recorded[arm]["state_joint"])
