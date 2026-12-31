"""Generated, CPU-only comparisons of state_empty and the combined student."""

from unittest import TestCase
from unittest.mock import patch

import torch

from decoder_layout import model as layout
import state_joint as joint
from state_joint import audit
from state_loop import model
from stream_cast.replay import exact, gradients
from training import objective


class Joint(TestCase):
    def setUp(self):
        self.assertEqual(torch.get_num_threads(), 1)

    def test_updates_and_restarts(self):
        for arm in model.ARMS:
            with self.subTest(arm=arm):
                audit.compare(arm)

    def test_uninstrumented_sparse_row(self):
        data, target = audit.fixture(2)
        cfg = audit.settings("D2")
        batch = objective.Batch.from_rows(data.rows, 288)
        events = []
        for enabled in (False, True):
            net, _ = audit.machine("D2", enabled)
            adapter = joint.inputs if enabled else objective.inputs
            row, flag, seeds = adapter(data, 0, [0], 2, torch.device("cpu"), cfg)
            with joint.row_scope(net):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*row, segment=64, group=2, teacher=target[:1], seeds=seeds)
                    loss, stats = objective.combine(out, flag, batch, cfg, 1)
                loss.backward()
            self.assertEqual(net.witness, dict(empty=2, empty_replay=2, backward=3))
            events.append(([v.detach() for v in out], loss.detach(), stats, gradients(net)))
        exact(*events, "uninstrumented D2")

    def test_bound_inputs(self):
        data, target = audit.fixture(2)
        net = joint.make("P1")

        def sample(i=0, adapter=joint.inputs):
            return adapter(data, 0, [i], 2, torch.device("cpu"), audit.settings("P1"))[0]

        def attempt(row):
            with (
                joint.row_scope(net),
                torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False),
            ):
                net(*row, segment=64, group=2, teacher=target[:1], seeds=[170])

        raw = sample(adapter=objective.inputs)
        linked, plain = sample(), sample(1)
        self.assertEqual(linked[-1].row.index.numel(), 11)
        self.assertEqual(plain[-1].row.index.numel(), 64)
        self.assertEqual(plain[-1].row.bounds, ())
        for bad in (raw, (*plain[:3], linked[-1]), (*linked[:3], plain[-1])):
            with self.assertRaisesRegex(ValueError, "unchanged"):
                attempt(bad)
        for name in ("index", "weight"):
            row = sample()
            getattr(row[-1].row, name).add_(1)
            with self.assertRaisesRegex(ValueError, "changed weights"):
                attempt(row)
        linked[0].zero_()
        with self.assertRaisesRegex(ValueError, "unchanged"):
            attempt(linked)
        with self.assertRaisesRegex(ValueError, "generated tiny"):
            joint.make("D2", "200m")
        self.assertIsNone(net._lease)
        self.assertIsNone(layout._active.get())

    def test_interrupted_replay_cleanup(self):
        data, target = audit.fixture(2)
        net = joint.make("D1")

        def run(interrupt):
            row, _, seeds = joint.inputs(data, 0, [0], 2, torch.device("cpu"), audit.settings("D1"))
            with joint.row_scope(net):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*row, segment=64, group=2, teacher=target[:1], seeds=seeds)
                    loss = out[0].sum() + 0.01 * out[-1].sum()
                if interrupt:
                    with patch.object(
                        net, "_layout", side_effect=RuntimeError("interrupted layout")
                    ):
                        loss.backward()
                else:
                    loss.backward()

        with self.assertRaisesRegex(RuntimeError, "interrupted layout"):
            run(True)
        self.assertIsNone(layout._active.get())
        self.assertIsNone(net._lease)
        net.zero_grad(set_to_none=True)
        run(False)
        self.assertIsNone(layout._active.get())
        self.assertIsNone(net._lease)
