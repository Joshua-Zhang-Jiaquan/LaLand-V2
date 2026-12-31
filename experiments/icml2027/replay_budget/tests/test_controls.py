"""Small failure-path and archived count checks. The full trajectory runs in audit."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch

from architecture import network
from cycle_four import campaign
from decoder_layout import model as layout
from replay_budget import inputs, make, observe, row_scope
from replay_budget.audit import CELLS, _Rows, expected
from stream_outer import model as outer


class Checks(TestCase):
    def setUp(self):
        self.net = make("H2", bypass=True, retain=True)
        recipe = campaign.Recipe(**campaign.design("H2"))
        self.cfg = SimpleNamespace(**dict(vars(recipe), stream={"256": [64, 2]}))

    def test_switches(self):
        for bad in (None, 0, 1, "yes"):
            with self.assertRaises(ValueError):
                make("H2", bypass=bad, retain=True)
            with self.assertRaises(ValueError):
                make("H2", bypass=True, retain=bad)
        with self.assertRaises(ValueError):
            make("other", bypass=True, retain=True)

    def test_guards_and_exception_cleanup(self):
        row, _, seeds = inputs(_Rows(1), 0, [0], 1, torch.device("cpu"), self.cfg)
        net = self.net
        bad = (row[-1].weight, replace(row[-1], segment=32))
        for weights in bad:
            with self.assertRaisesRegex(ValueError, "indexed row"), observe(net), row_scope(net):
                net(*row[:3], weights, segment=64, group=2, seeds=seeds)
        with self.assertRaisesRegex(ValueError, "fixture"), observe(net), row_scope(net):
            net(*row, segment=64, group=4, seeds=seeds)
        with self.assertRaisesRegex(ValueError, "changed weights"), observe(net), row_scope(net):
            row[-1].index.add_(1)
            net(*row, segment=64, group=2, seeds=seeds)
        self.assertIsNone(net._trace)
        self.assertIsNone(net._lease)
        self.assertIsNone(layout._active.get())
        self.assertIs(network.stream_checkpoint, outer._CHECKPOINT)
        self.assertIs(network.Model.forward, outer._FORWARD)

    def test_lease_expires_after_interrupted_forward(self):
        row, _, seeds = inputs(_Rows(1), 0, [3], 1, torch.device("cpu"), self.cfg)
        with (
            self.assertRaisesRegex(RuntimeError, "interrupt"),
            observe(self.net),
            row_scope(self.net),
        ):
            lease = self.net._lease
            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                self.net(*row, segment=64, group=2, seeds=seeds)
            self.assertIsNotNone(lease.payload)
            raise RuntimeError("interrupt")
        self.assertIsNone(lease.payload)
        self.assertIsNone(self.net._trace)
        self.assertIsNone(self.net._lease)
        self.assertIsNone(layout._active.get())
        with self.assertRaisesRegex(RuntimeError, "interrupt"), row_scope(self.net):
            self.assertIsNot(self.net._lease, lease)
            self.assertIsNone(self.net._lease.payload)
            raise RuntimeError("interrupt")

    def test_registered_fixture_counts(self):
        stored = json.loads((Path(__file__).parents[1] / "cpu.json").read_text())["cpu_bfloat16"]
        self.assertEqual(set(stored), set(campaign.ROSTER))
        for arm, row in stored.items():
            self.assertEqual(row["work"], {cell: expected(arm, cell) for cell in CELLS})
            self.assertEqual(len(row["steps"]), 2)
            self.assertNotEqual(row["steps"][0]["weights"], row["steps"][1]["weights"])
            for step in row["steps"]:
                self.assertGreater(step["norm"], 1)
                self.assertNotEqual(step["pre_clip"], step["clipped"])
