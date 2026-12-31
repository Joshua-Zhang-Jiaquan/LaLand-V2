"""No Torch, benchmark or clock access in this suite."""

from collections import Counter
import json
import unittest

import numpy as np

from bridge_probe.control import lexical
from gate_cost import plan


class TestPlan(unittest.TestCase):
    def test_only_registered_sizes_and_orders(self):
        for n, d, r in ((524288, 4, 6), (16384, 1, 6), (65536, 3, 7), (16384, 3, 0)):
            with self.assertRaises(ValueError):
                plan.validate(n, d, r)
        for i in range(5):
            for w in plan.WORKLOADS:
                rounds = plan.orders(i, w, 12)
                self.assertEqual(rounds, plan.orders(i, w, 12))
                for block in rounds[:6], rounds[6:]:
                    self.assertEqual(set(block), set(plan.ORDERINGS))
                    for slot in zip(*block):
                        self.assertEqual(Counter(slot), {m: 2 for m in plan.MODES})

    def test_prefix_oracle_supports_every_injected_cut(self):
        for n in plan.LENGTHS:
            original, expected = plan.generated(n, 0)
            self.assertEqual(len(original), n)
            self.assertEqual(plan.generated(n, 0), (original, expected))
            self.assertNotEqual(original, plan.generated(n, 1)[0])
            for d in (0, 1, 7):
                x = np.asarray(plan.generated(n, d)[0])
                for j in range(8):
                    t = n - 256 + 32 * j
                    floor = 16 * (t // 256) - 240
                    pair = lexical(x[:t])
                    local = tuple(p + floor for p in lexical(x[16 * floor : t]))
                    q = x[t - 16 : t].tolist()
                    far = [x[16 * p : 16 * p + 16].tolist() for p in pair if p < floor]
                    short = any(p[i : i + 4] == q[-4:] for p in far for i in range(12))
                    long = any(
                        p[i : i + 8] == q[k : k + 8]
                        for p in far
                        for i in range(8)
                        for k in range(9)
                    )
                    self.assertEqual(expected["lexical"][j], pair)
                    self.assertEqual(
                        expected["contiguous"][j], local if far and not short else pair
                    )
                    self.assertEqual(
                        expected["cued"][j], local if far and not (short or long) else pair
                    )

    def test_static_work_and_memory(self):
        for n, chunks in ((16384, [3, 4, 4, 5, 4, 5, 5, 6]), (65536, [5, 6, 6, 7, 6, 7, 7, 8])):
            self.assertEqual(plan.archive_counts(n), chunks)
            for mode in plan.MODES:
                f = plan.static_cost(n, "train_chunk", mode)
                r = plan.static_cost(n, "read_256", mode)
                self.assertEqual(f["meter"]["sorted_events"], 31 * n // 16)
                self.assertEqual(f["meter"]["index_snapshot_bytes"], 6 * 1024**2)
                self.assertEqual(r["meter"]["archive_gather_bytes"], sum(chunks) * 4032)
                self.assertEqual(r["meter"]["prior_posting_reads"], 8 * 62)
                self.assertEqual(r["meter"]["index_snapshot_bytes"], 0)
                self.assertEqual(r["logical_tensor_bytes"]["prebuilt_indices"], 48 * 1024**2)
                unit = dict(lexical=0, contiguous=96, cued=480)[mode]
                self.assertEqual(f["meter"]["gate_token_comparisons"], (n // 32 - 128) * unit)
                self.assertEqual(r["meter"]["gate_token_comparisons"], 8 * unit)
                expected = dict(lexical=0, contiguous=0, cued=144)[mode]
                self.assertEqual(r["meter"]["gate_eight_checks"], 8 * expected)

    def test_paired_intervals_are_reproducible_and_use_document_units(self):
        def draw(a, b):
            return {
                mode: dict(wall_ns=t, process_ns=t // 2)
                for mode, t in zip(plan.MODES, (a, b, 2 * b), strict=True)
            }

        # Ratios within document one are [2,2,2,1,1,1]. Their median is 1.5,
        # whereas the ratio of median wall latencies would be close to 1.
        rows = [[draw(2, 4)] * 3 + [draw(100, 100)] * 3, [draw(4, 12)] * 6]
        before = json.dumps(rows)
        summary = plan.summarize(rows)
        self.assertEqual(summary, plan.summarize(rows))
        self.assertEqual(before, json.dumps(rows))
        for clock in ("wall_ns", "process_ns"):
            contrasts = summary[clock]["paired"]
            self.assertEqual(
                contrasts["contiguous_vs_lexical"]["ratio"], {"estimate": 2.25, "ci95": [1.5, 3.0]}
            )
            self.assertEqual(contrasts["cued_vs_contiguous"]["ratio"]["ci95"], [2.0, 2.0])
        with self.assertRaises(ValueError):
            plan.summarize([rows[0], rows[1][1:]])
        with self.assertRaises(ValueError):
            plan.summarize([[draw(0, 4)] * 6, rows[1]])
