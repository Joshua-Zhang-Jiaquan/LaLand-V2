"""Arithmetic equivalence checks only. No tensors or training artifacts."""

import json
import struct
import unittest

from long_audit.shape import audit as earlier
from route_replay.cost import budget, nested_retention
from stream_cast.traffic import row
from stream_geometry.audit import INDEX, SEGMENTS, SHAPES, WIDTHS, audit, comparison


class Geometry(unittest.TestCase):
    def test_default_matches_independent_archive_accounting(self):
        for size in SHAPES:
            for width in WIDTHS:
                a = audit(width, size=size)
                b = earlier(width, size)
                f = a["forward"]
                r = a["shared_archive"]
                self.assertEqual(a["cuts"], b["cuts"])
                self.assertEqual(a["outer_checkpoint"], b["group_replay"])
                self.assertEqual(f["sorted_events"], b["lexical_sort_events"])
                self.assertEqual(f["posting_probes"], b["lexical_posting_probes"])
                self.assertEqual(f["native_token_comparisons"], b["lexical_token_comparisons"])
                self.assertEqual(f["posting_snapshot_bytes"], b["lexical_index_snapshot_bytes"])
                self.assertEqual(r["terminal_kv_bytes"], b["shared_kv_cache_bytes"])
                self.assertEqual(r["boundaries"]["forward"]["kv_bytes"], b["shared_boundary_kv_bytes"])
                self.assertEqual(r["merged_positions"], b["merge_positions"])
                self.assertEqual(r["dense_kv_backward_zero_proxy_bytes"], b["shared_kv_dense_zero_bytes"])

    def test_shape_controls_and_nested_posting_counts(self):
        for width in WIDTHS:
            for segment in SEGMENTS:
                cuts = width // segment
                for group in (1, 3, 8, 16, cuts, cuts + 1):
                    x = audit(width, segment, group)
                    scenarios = x["segment_visit_scenarios"]
                    for k, sweeps in (("bypass_outer", 2), ("full_outer", 3 if cuts > group else 2)):
                        values = scenarios[k]
                        self.assertEqual(values["segment_visits"], cuts * sweeps)
                        if segment in (2048, 4096):
                            baseline = budget(width, segment, sweeps)["native"]
                            self.assertEqual(values["raw_gather_bytes"], baseline["raw_gather_bytes"])
                            self.assertEqual(values["posting_snapshot_bytes"], baseline["posting_writes"])
                    extra = sum(max(0, min(group, cuts - start) - 1)
                                for start in range(0, cuts, group)) if group < cuts else 0
                    self.assertEqual(scenarios["omit_last_per_group"]["segment_visits"], 2 * cuts + extra)
                    peak = x["shared_archive"]["boundaries"]["with_group_rebuild"]
                    self.assertEqual(peak["posting_bytes"], nested_retention(width, segment, group))
                    self.assertEqual(x["forward"]["optional_gate_eligible_blocks"], (width - 4096) // 32)

    def test_projection_tiles_and_empty_segments(self):
        for size, (embed, _) in SHAPES.items():
            for tiles in (256, 512, 1024):
                record = audit(65536, tile=tiles, size=size)
                for arm, active in (("ordinary", [4096]*16), ("sparse_example", [0]*15 + [64])):
                    ref = row(active, embed, tiles)
                    got = record["projections"][arm]
                    self.assertEqual(got["forward_calls_including_empty"], ref["calls"])
                    self.assertEqual(got["nonempty_forward_tiles"], ref["nonempty"])
                    self.assertEqual(got["row_cache_bf16_bytes"], ref["retained_bytes"])
                    self.assertEqual(got["row_cache_forward_conversion_bytes_avoided"],
                                     ref["logical_conversion_bytes_saved"])
        multiple = audit(131072)["projections"]
        self.assertEqual(multiple["sparse_example"]["nonempty_tile_visit_scenarios"],
                         dict(bypass_outer=3, omit_last_per_group=3, full_outer=4))

    def test_65k_threshold_is_strict(self):
        base = audit()
        reduced = audit(group=8)
        larger = audit(segment=8192)
        self.assertFalse(base["outer_checkpoint"])
        self.assertTrue(reduced["outer_checkpoint"])
        self.assertEqual(reduced["forward"], base["forward"])
        self.assertEqual(larger["forward"]["posting_snapshot_bytes"], 8 * INDEX)
        self.assertEqual(larger["projections"]["ordinary"], base["projections"]["ordinary"])
        self.assertFalse(larger["generic_stream_envelope"])
        self.assertTrue(base["cycle_four_default_shape"])
        self.assertFalse(audit(group=8)["cycle_four_default_shape"])
        self.assertEqual(audit(131072)["segment_visit_scenarios"]["omit_last_per_group"]["segment_visits"], 94)

    def test_regrouping_can_change_a_nonnegative_fp32_sum(self):
        def add(a, b):
            return struct.unpack("f", struct.pack("f", a + b))[0]

        a, b, c, d = 2**24, 1, 1, 1
        self.assertNotEqual(add(add(add(a, b), c), d), add(add(a, b), add(c, d)))

    def test_limits_and_serialization(self):
        for kwargs in (dict(group=True), dict(group=0), dict(segment=0), dict(width=524289),
                       dict(tile=255), dict(size="wrong")):
            with self.assertRaises(ValueError):
                audit(**kwargs)
        result = comparison()
        self.assertEqual(len(result), 27)
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
