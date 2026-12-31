"""Synthetic single-thread controls."""

from unittest import TestCase

import torch

from row_replay.study import WORLD, _reduce, groups
from stream_pair.study import ARMS, WIDTH, LINKED, generated, inputs, identities, machine
from training import objective


class Pair(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = generated()

    def test_pairing_and_coefficients(self):
        case = self.case
        for arm in ARMS:
            _, cfg = machine(arm)
            for paired in (False, True):
                grads = []
                for rank in range(WORLD):
                    ce = torch.ones(16, requires_grad=True)
                    aux = torch.ones_like(ce, requires_grad=True)
                    for slots in groups(case.view.rows, rank, paired):
                        linked = torch.tensor([i in LINKED for i in slots])
                        loss, _ = objective.combine(
                            (ce[slots], ce[slots] * 0, ce.new_zeros(()), aux[slots]),
                            linked,
                            case.batch,
                            cfg,
                            WORLD,
                        )
                        loss.backward()
                    grads.append(dict(ce=ce.grad, aux=aux.grad))
                avg = _reduce(grads)
                expected = torch.tensor(
                    [0.05 / 28 if j in LINKED else 0.95 / (12 * WIDTH) for j in range(16)]
                )
                self.assertTrue(torch.equal(avg["ce"], expected))
                self.assertTrue(torch.equal(avg["aux"], torch.full((16,), cfg.state_weight / 16)))

    def test_slot_witness(self):
        _, cfg = machine("D2")
        original = inputs(self.case, cfg, [1, 9])
        joint = identities(original)
        self.assertEqual(joint, [identities(inputs(self.case, cfg, [j]))[0] for j in (1, 9)])
        rows, linked, seeds, target = original
        self.assertNotEqual(joint, identities((rows, linked, seeds, target.flip(0))))
        self.assertNotEqual(joint, identities((rows, linked, seeds[::-1], target)))

    def test_local_isolation_and_routes(self):
        from stream_pair.study import isolation

        self.assertEqual(isolation(self.case, "D2"), 6)

    def test_reject_mixed_teacher_and_replayed_positions(self):
        from stream_pair.study import Observe

        net, cfg = machine("P2")
        values = inputs(self.case, cfg, [0, 8])
        observer = Observe(net, values)
        rows, _, seeds, target = values
        x, m, t, w = rows
        args = (x[:, :256], m[:, :8], t[:, :8], w[:, :8])
        for phase in ("forward", "backward"):
            observer.phase = phase
            with self.assertRaisesRegex(ValueError, "teacher mix"):
                observer.visit(*args, None, 0, True, None, target.flip(0)[:, :256], seeds, None)
            with self.assertRaisesRegex(ValueError, "slot mix"):
                observer.visit(*args, None, 256, True, None, target[:, :256], seeds, None)
            with self.assertRaisesRegex(ValueError, "seed"):
                observer.visit(*args, None, 0, True, None, target[:, :256], seeds[::-1], None)
            with self.assertRaisesRegex(ValueError, "streaming"):
                observer.visit(*args, None, 0, True, None, target[:, :256], seeds, (1, 256, 0))

    def test_signed_and_unmatched(self):
        from types import SimpleNamespace
        from stream_pair.__main__ import signed, verify

        delta = signed(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 1.0, 3.0]))
        self.assertEqual(delta, dict(positive=1, negative=1, mean=2 / 3, max_absolute=3.0))
        baseline = dict(slots={0: 1, 1: 2}, initial="a", lr=0.1)
        for field, mutant in dict(slots={0: 2, 1: 1}, initial="b", lr=0.2).items():
            with self.assertRaisesRegex(ValueError, "different inputs"):
                verify(SimpleNamespace(**baseline), SimpleNamespace(**{**baseline, field: mutant}))

    def test_recorded_failure_and_work(self):
        import json
        from pathlib import Path

        data = json.loads((Path(__file__).resolve().parents[1] / "cpu.json").read_text())
        self.assertEqual(set(data["arms"]), set(ARMS))
        self.assertFalse(data["hardware_eligible"])
        for arm in ARMS:
            run = data["arms"][arm]
            self.assertTrue(run["serial_control_exact"])
            self.assertEqual(run["partner_controls"], 6)
            serial = run["serial"]["work"]
            paired = run["paired"]
            self.assertFalse(paired["identical"])
            self.assertGreater(min(run["serial"]["norm"], paired["norm"]), 1)
            self.assertTrue(paired["row_statistics"]["exact"])
            self.assertTrue(paired["global_statistics"]["exact"])
            self.assertEqual(paired["changed_route_pairs"], 0)
            for name in ("gradient", "clipped", "weights", "exp_avg", "exp_avg_sq"):
                self.assertGreater(paired[name]["different_elements"], 0)
            for phase in ("forward_", "backward_"):
                joint = paired["work"]
                self.assertEqual(serial[phase + "segments"], 2 * joint[phase + "segments"])
                self.assertEqual(serial[phase + "targets"], joint[phase + "targets"])
                self.assertEqual(
                    serial[phase + "ce"] - serial[phase + "empty"], joint[phase + "ce"]
                )
                self.assertEqual(joint[phase + "empty"], 0)
            self.assertEqual(serial["forward_targets"], 12 * WIDTH + 28)
            local = run["split"]["local_gradient"]
            self.assertTrue(local["plain_plain"]["exact"])
            self.assertTrue(local["plain_linked"]["exact"])
            self.assertFalse(local["linked_plain"]["exact"])
            self.assertTrue(run["tail_control"]["split_except_vocabulary"]["exact"])
            self.assertTrue(run["tail_control"]["split"]["exact"])
            self.assertFalse(run["tail_control"]["paired"]["exact"])
