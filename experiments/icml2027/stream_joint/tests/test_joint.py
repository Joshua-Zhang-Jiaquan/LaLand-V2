"""One-process CPU testing with generated rows only."""

from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

import torch

from architecture.network import Model
from decoder_layout import model as layout
import stream_c4
from stream_cast.replay import exact, gradients
from training import objective

from stream_joint import audit, inputs
from stream_joint.model import make


def counts():
    return json.loads((Path(audit.__file__).parent / "calls.json").read_text())


class Joint(TestCase):
    def test_recorded_counts_and_mutations(self):
        rows = counts()["results"]
        self.assertEqual(set(rows), {"F1", "F2", "H1", "H2"})
        for arm, pair in rows.items():
            self.assertEqual(set(pair), {"native", "both"})
            for entry in pair.values():
                audit.validate(entry, 4 if arm[0] == "F" else 2)
        for phase, key in (
            ("forward", "nonzero"),
            ("backward", "score_fill"),
            ("backward", "views"),
            ("forward", "layouts"),
            ("backward", "gradient_fill"),
        ):
            altered = deepcopy(rows["H2"]["both"])
            altered["joint"][phase][key] += 1
            with self.subTest(phase=phase, key=key), self.assertRaises(ValueError):
                audit.validate(altered, 2)

    def test_factory_and_order(self):
        for mode in stream_c4.MODES:
            control = audit.machine("F2", mode, False)
            combined = audit.machine("F2", mode, True)
            self.assertEqual(audit._registration(control), audit._registration(combined))
            self.assertIs(type(control[0]).forward, type(combined[0]).forward)
            self.assertIn(Model, type(combined[0]).__mro__)
            exact(control[0].state_dict(), combined[0].state_dict(), "matched initialization")
        for args in [("FF",), ("F1", "direct"), ("H2", "cast", "1b")]:
            with self.assertRaises(ValueError):
                make(*args)

    def test_wrong_pair_and_out_of_scope(self):
        data, recipe, _ = audit.generated(1)
        net = make("F1", ce_chunk=13)
        args = (data, 0, [0], 1, torch.device("cpu"), recipe)
        native, _, seeds = objective.inputs(*args)
        planned = inputs(*args)[0]
        with self.assertRaisesRegex(ValueError, "stream_joint.inputs"):
            net(*native, segment=64, group=2, seeds=seeds)
        with self.assertRaisesRegex(ValueError, "stream_joint.inputs"):
            net(*planned, segment=64, group=2, seeds=seeds, ck=False)
        planned[3].index.add_(1)
        with self.assertRaisesRegex(ValueError, "changed weights, index or segment geometry"):
            net(*planned, segment=64, group=2, seeds=seeds)
        self.assertIsNone(layout._active.get())
        original = stream_c4.make("F1", "native", ce_chunk=13)
        original.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            exact(
                original(*native, seeds=seeds), net(*native, seeds=seeds), "ordinary no-grad inputs"
            )

    def test_uninstrumented_sparse_rows(self):
        data, recipe, batch = audit.generated(2)

        def run(mode, joint):
            net, _ = audit.machine("F2", mode, joint)
            adapter = inputs if joint else objective.inputs
            row, flag, seeds = adapter(data, 0, [0], 2, torch.device("cpu"), recipe)
            with stream_c4.row_scope(net):
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                    out = net(*row, segment=64, group=2, seeds=seeds)
                    loss, stats = objective.combine(out, flag, batch, recipe, 1)
                loss.backward()
            return [x.detach() for x in out], loss.detach(), stats, gradients(net)

        for mode in stream_c4.MODES:
            with self.subTest(mode=mode):
                exact(run(mode, False), run(mode, True), "without call counters")
