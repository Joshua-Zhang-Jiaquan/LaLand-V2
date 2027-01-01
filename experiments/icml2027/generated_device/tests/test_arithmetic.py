"""Generated checks for planner, numeric report and geometry restrictions."""

from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

from generated_device import audit, build, capture, trajectory
from generated_step.rows import Generated, FIRST
from training import train


def sample():
    return dict(
        denoise=1.0,
        answers=2.0,
        router=0.0,
        state_loss=3.0,
        background=0.1,
        grad=1.0,
        objective=1.08,
        answer_count=256,
        width=131072,
        batch=16,
        packed=None,
        lr=1e-5,
    )


class Geometry(TestCase):
    def test_labels_and_bounds(self):
        for tiny in (False, True):
            data = Generated(FIRST, tiny=tiny)
            segment = 64 if tiny else 4096
            for i in (0, 1):
                labels = torch.from_numpy(data.get(i)[1])
                ids = (
                    torch.nonzero(labels).view(-1) % segment
                    if i == 0
                    else torch.arange(segment)
                )
                bounds = (0,) * (data.width // segment) + (len(ids),) if i == 0 else ()
                capture.verify_selection(ids, ids._version, bounds, segment, labels)
                with self.assertRaises(ValueError):
                    capture.verify_selection(ids.flip((0,)), 0, bounds, segment, labels)
                with self.assertRaises(ValueError):
                    capture.verify_selection(
                        ids, ids._version, (1,) + bounds, segment, labels
                    )
                with self.assertRaises(ValueError):
                    capture.verify_selection(
                        ids, ids._version + 1, bounds, segment, labels
                    )

    def test_scalar_and_layout(self):
        original = sample()
        self.assertTrue(audit.error(original, original)["exact"])
        self.assertTrue(
            audit.error(original, dict(original, objective=1.081))["passed"]
        )
        self.assertFalse(
            audit.error(original, dict(original, objective=1.09))["passed"]
        )
        self.assertFalse(audit.error(original, dict(original, router=1.1e-5))["passed"])
        for bad in (dict(original, lr=1.0), dict(original, answers=float("inf"))):
            with self.assertRaises(ValueError):
                audit.error(original, bad)
        with patch.object(train, "consensus", lambda x: x):
            self.assertEqual(trajectory._metrics(original, 1e-5, False), original)
            for bad in (
                dict(original, objective=1.09),
                dict(original, answer_count=16),
                dict(original, grad=0.0),
            ):
                with self.assertRaises(ValueError):
                    trajectory._metrics(bad, 1e-5, False)
        with self.assertRaises(ValueError):
            trajectory.run(torch.device("cpu"))


class Numbers(TestCase):
    def test_lossless_and_perturbed_moments(self):
        teacher, net = build._models(torch.device("cpu"), False)
        self.assertFalse(teacher.training)
        opt = train.optimizer(net, False)
        _, weights, moments = audit.inventory(net, opt, 0)
        self.assertFalse(moments)
        self.assertTrue(any(k.endswith("target_basis") for k in weights))
        for param in net.parameters():
            if param.requires_grad:
                param.grad = torch.ones_like(param)
        opt.step()
        snapshots = [audit.gradients(net, copy=True), audit.gradients(net, copy=True)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(train, "consensus", lambda x: x),
            patch.object(train, "gather", lambda x: [x]),
        ):
            w = audit.Witnesses(Path(tmp), 0)
            state, _, prior = w.observe(net, opt, 1, snapshots, store="n1", prior=())
            self.assertFalse(prior)
            self.assertEqual(state["count"], 1)
            _, _, actual = w.observe(net, opt, 1, snapshots, store=None, prior=("n1",))
            self.assertTrue(actual["n1"]["exact"])
            next(iter(opt.state.values()))["exp_avg"].flatten()[-1] += 0.3
            _, _, actual = w.observe(net, opt, 1, snapshots, store=None, prior=("n1",))
            self.assertFalse(actual["n1"]["passed"])
            w.pins["n1", "moments"][0].unlink()
            with self.assertRaisesRegex(ValueError, "witness failures"):
                w.observe(net, opt, 1, snapshots, store=None, prior=("n1",))
        with self.assertRaises(ValueError):
            audit.inventory(net, opt, 2)
