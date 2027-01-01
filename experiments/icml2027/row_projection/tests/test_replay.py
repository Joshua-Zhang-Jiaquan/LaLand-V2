"""Adversarial lifetime tests of the synthetic D2 training path."""

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident
from unittest import TestCase
from unittest.mock import patch

import torch

import row_projection as rp
from state_joint import audit
from stream_cast.replay import exact, gradients
from training import objective


def create():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return rp.state_device.Candidate(
            arm="D2",
            size="tiny",
            width=256,
            device=torch.device("cpu"),
            mode="cpu_mirror",
        ).make()


def forward(net):
    bundle, teacher = audit.fixture(1)
    cfg = audit.settings("D2")
    batch = objective.Batch.from_rows(bundle.rows, 256)
    row, flag, seeds = net._candidate.inputs(
        bundle, 0, [0], 1, torch.device("cpu"), cfg
    )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        out = net(*row, segment=64, group=2, seeds=seeds, teacher=teacher[:1])
        loss, _ = objective.combine(out, flag, batch, cfg, 1)
    return loss


def thread_backward(loss):
    owner = get_ident()

    def run():
        assert get_ident() != owner
        loss.backward()

    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(run).result(timeout=60)


class Replay(TestCase):
    def clean(self, net):
        self.assertFalse(net._in_row)
        self.assertIsNone(net._lease)
        for block in net.body:
            for key in rp.PROJECTIONS:
                self.assertNotIn("forward", vars(getattr(block, key)))

    def test_worker_backward_matches_owner(self):
        left, right = create(), create()
        with rp.state_device.row_scope(left):
            a = forward(left)
            a.backward()
        with rp.row_scope(right):
            b = forward(right)
            thread_backward(b)
        self.clean(left)
        self.clean(right)
        exact(a.detach(), b.detach(), "loss")
        exact(gradients(left), gradients(right), "all gradients")

    def test_worker_cannot_start_forward(self):
        net = create()
        with (
            self.assertRaisesRegex(ValueError, "training projection"),
            rp.row_scope(net),
        ):
            net._lease.entered = True
            layer = net.body[0].out

            def run():
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    layer(torch.ones(2, layer.in_features))

            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(run).result(timeout=60)
        self.clean(net)

    def test_late_layer_hook_rejected(self):
        net = create()
        with (
            self.assertRaisesRegex(ValueError, "changed or expired"),
            rp.row_scope(net),
        ):
            layer = net.body[0].out
            with layer.register_forward_hook(lambda m, x, y: y * 2):
                forward(net)
        self.clean(net)

    def test_replay_interruption_releases_values(self):
        net = create()
        original = rp._Slot.__call__
        seen = []

        def interrupted(slot, x):
            if slot.lease.forward_done:
                seen.append(slot)
                raise RuntimeError("deliberate interruption on replay")
            return original(slot, x)

        with (
            self.assertRaisesRegex(RuntimeError, "deliberate interruption"),
            patch.object(rp._Slot, "__call__", interrupted),
            rp.row_scope(net),
        ):
            loss = forward(net)
            thread_backward(loss)
        self.assertTrue(seen)
        self.clean(net)
        self.assertTrue(
            all(x.value is None and x.lease is None and not x.active for x in seen)
        )
