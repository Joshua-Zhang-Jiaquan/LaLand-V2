"""Mutation tests for synthetic replay counts and optimizer inventory."""

from copy import deepcopy
import unittest

import torch

from stream_outer.audit import _same, _visits
from stream_outer.model import Trace


class ReplayCounts(unittest.TestCase):
    def test_interrupted_and_complete_group_replay(self):
        starts = [0, 64, 128, 192]
        groups = [0, 128]
        trace = Trace(
            groups=groups,
            registered=starts,
            forward=starts,
            backward=starts[::-1],
        )
        direct = _visits([starts, starts[::-1]], trace, True)
        self.assertEqual(direct["group_replay"], 0)
        trace.group_replay = groups[::-1]
        trace.rebuilt = [128, 192, 0, 64]
        for nested in ([128, 0], trace.rebuilt):
            trace.nested = nested
            original = [starts, nested + starts[::-1]]
            result = _visits(original, trace, False)
            self.assertEqual(result["nested"], len(nested))
            self.assertEqual(result["rebuilt"], 4)
            with self.assertRaises(ValueError):
                _visits(original, trace, True)
            with self.assertRaises(ValueError):
                _visits([starts, original[1][:-1]], trace, False)
        trace.group_replay = [128, 128]
        with self.assertRaises(ValueError):
            _visits(original, trace, False)


class Optimizer(unittest.TestCase):
    def test_corruption(self):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.AdamW(model.parameters(), fused=False)
        model(torch.ones(1, 2)).sum().backward()
        opt.step()
        source = model, opt
        _same(source, deepcopy(source), 1)
        for field in ("step", "exp_avg", "exp_avg_sq", "lr"):
            with self.subTest(field=field):
                candidate = deepcopy(source)
                other = candidate[1]
                if field == "lr":
                    other.param_groups[0]["lr"] *= 2
                else:
                    other.state[candidate[0].weight][field].add_(1)
                with self.assertRaises(ValueError):
                    _same(source, candidate, 1)
