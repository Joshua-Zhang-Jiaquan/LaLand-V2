"""Generated CPU fixtures only. Numerical differences are reported, not gated."""

import json
import math
import unittest
from unittest.mock import patch

import torch

from wide_scan import stress


class Stress(unittest.TestCase):
    def test_pinned_input_and_damage(self):
        rows = stress._inputs()
        self.assertEqual(sum(len(row["seeds"]) for row in rows), 47)
        with patch.object(stress.Path, "read_bytes", return_value=b"{}"):
            with self.assertRaisesRegex(ValueError, "changed reference"):
                stress._inputs()

    def test_padded_cuts_only_select_at_final_read(self):
        for p in (4, 64):
            for paired in (False, True):
                chosen = [p - 3, p - 2]
                cuts = list(stress._cuts(p, chosen, paired))
                width = 2 if paired else p + 2
                self.assertEqual(
                    [(a, b) for a, b, *_ in cuts],
                    [(a, a + width) for a in range(0, p + 2, width)],
                )
                pos = torch.cat([c[2] for c in cuts])
                ids = torch.cat([c[3] for c in cuts], 1)
                self.assertEqual(pos.tolist(), list(range(0, p + 2, 2)))
                self.assertEqual(ids.tolist(), [[[-1, -1]] * (p // 2) + [chosen]])

    def test_checks_earlier_padded_and_real_lanes(self):
        p, chosen, key, value, *_ = stress.prior._sample("adversarial", 341)
        k, v = (x.float().requires_grad_() for x in (key, value))
        bank = stress.readout((k, v, None, None), list(stress._cuts(p, chosen, True)))
        stress._check(bank, k, v, p, chosen)
        for item, index in (
            (0, (0, 0, 0, 0, 0)),  # empty prefix
            (1, (0, 1, 0, 16, 0)),  # padding
            (2, (0, 1, 0, 0, 0)),  # recent
            (1, (0, 2, 0, 32, 0)),  # selected
            (3, (0, 1, 0)),  # validity
            (4, (0, 1)),  # background tokens
        ):
            damaged = list(bank)
            x = damaged[item] = bank[item].detach().clone()
            x[index] = not bool(x[index]) if item == 3 else x[index] + 1
            with self.assertRaises(ValueError):
                stress._check(damaged, k, v, p, chosen)

    def test_preclamp_metrics_and_mixed_splits(self):
        truth = stress.prior._run("adversarial", "gated", 131155, "fp64")
        candidate = {**truth, "mixed_grad": truth["mixed_grad"].clone()}
        start = 0
        for offset, grad in enumerate(truth["state_grad"].values(), 1):
            candidate["mixed_grad"][start] += offset
            start += grad.numel()
        candidate["mixed_grad"][start] += 5
        candidate["mass"] = -truth["mass"]
        stats = stress._metrics(candidate, truth, [3, 2, 1])
        self.assertEqual(stats["nonpositive_queries"], 160)
        self.assertEqual(stats["mass_max_rel"], 2.0)
        for offset, name in enumerate(("k", "v", "forget", "write", "q"), 1):
            self.assertAlmostEqual(stats["mixed_grad_max_abs"][name], offset)
        self.assertEqual(stats["omitted_state_grad_max_abs"], {"k": 0, "v": 0, "write": 0})

    def test_all_active_operand_signatures(self):
        rows = [r for r in stress._inputs() if r["case"] == "adversarial"]
        self.assertEqual({r["policy"] for r in rows}, set(stress.prior.GATES))
        for row in rows:
            spec = row["case"], row["policy"], row["seeds"][0]
            truth = stress.prior._run(*spec, "fp64")
            ratio = stress._condition(spec, truth)
            self.assertGreater(ratio["feature"], 1)
            self.assertGreater(ratio["query"], 1)
            active = {"k", "v", *stress.prior.GATES[spec[1]]}
            for paired in (False, True):
                for exact in (False, True):
                    stats = stress._measure(spec, truth, paired=paired, exact=exact)
                    self.assertEqual(set(stats["kv_grad_max_abs"]), {"k", "v"})
                    self.assertEqual(set(stats["state_grad_max_abs"]), active)
                    self.assertEqual(set(stats["omitted_state_grad_max_abs"]), active - {"forget"})
                    self.assertEqual(set(stats["mixed_grad_l2_by_input"]), active | {"q"})
                    json.dumps(stats, allow_nan=False)

    def test_reduction_is_fail_closed_and_respects_active_inputs(self):
        rows = [
            dict(query_min=3.0, nonpositive_queries=0, state_grad_l2=dict(k=4, write=8)),
            dict(query_min=-1.0, nonpositive_queries=3, state_grad_l2=dict(k=7, forget=2)),
            dict(query_min=0.0, nonpositive_queries=2, state_grad_l2=dict(k=1)),
        ]
        self.assertEqual(
            stress._reduce(rows),
            dict(query_min=-1.0, nonpositive_queries=5, state_grad_l2=dict(k=7, write=8, forget=2)),
        )
        for x in (math.nan, math.inf, -math.inf):
            rows[-1]["state_grad_l2"]["k"] = x
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                stress._reduce(rows)
        del rows[-1]["state_grad_l2"]["k"]
        with self.assertRaisesRegex(ValueError, "missing metric"):
            stress._reduce(rows)
