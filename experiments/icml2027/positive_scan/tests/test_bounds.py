"""Structural accounting, depth checks and a deliberate signed-numerator failure."""

import unittest
from random import Random

import torch
from positive_scan.cost import exact_pages, project, schedule
from positive_scan.depth import narrow, signed_counterexample
from positive_scan.plan import make_plan, layout


class Bounds(unittest.TestCase):
    def test_executed_indices_and_accounting(self):
        pages = 57
        for local in (True, False):
            for gated in (True, False):
                shape = layout(1, pages)
                trace = schedule(pages, local, gated)
                p = torch.arange(0, pages, 2)
                rng = Random(44117)
                selected = torch.tensor([[exact_pages(v, local, rng)[1:] for v in p.tolist()]])
                plan, _, _ = make_plan(
                    shape, p, selected, recent=True, one_based=False, gated=gated, tile=8
                )
                self.assertEqual(trace["nodes"], shape.nodes)
                self.assertEqual(trace["padded"], plan.padded)
                self.assertEqual(trace["valid"], plan.visits)
                self.assertEqual(trace["longest"], max(edge.size(0) for edge in plan.tiles))
                profile = project(pages, 2, 64, "gated" if gated else "additive", trace)
                self.assertEqual(
                    profile["tiled_ids_bytes"],
                    sum(x.numel() * x.element_size() for x in plan.tiles),
                )

    def test_narrow_long_range_and_limit(self):
        data = narrow()
        self.assertEqual(data["pages"], 4096)
        self.assertLess(max(data["gradients_l2"].values()), 1e-5)
        self.assertLess(data["mass_max_rel"], 1e-5)
        self.assertLess(data["state_l2"], 1e-5)
        example = signed_counterexample()
        self.assertEqual(example, dict(tree=[0.0, 4.0], fp64=[2.0, 4.0]))


if __name__ == "__main__":
    unittest.main()
