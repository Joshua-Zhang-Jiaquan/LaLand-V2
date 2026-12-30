"""Small synthetic geometry checks and the public source commitments."""

import ast
import json
import unittest

from region_bound import certificate as c


class CertificateTests(unittest.TestCase):
    def test_original_reader_and_gate(self):
        result = c.certificate()
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(result["languages"], ["english", "chinese"])
        self.assertEqual(result["trials_per_language"], 20)
        self.assertEqual(result["region_hits_required_per_language"], 14)
        self.assertEqual(result["first_training_gate_step"], 8834)
        self.assertEqual(result["screen_steps"], 512)
        self.assertEqual(result["latest_evidence_region"], 118)
        self.assertEqual(result["committed_pages"], 1022)
        screens = result["screens"]
        self.assertEqual(set(screens), {"s15-recent", "s16-linear", "s20-resident"})
        for row in screens.values():
            self.assertEqual(row["region_hits_upper_per_language"], 0)
        self.assertEqual(screens["s15-recent"]["candidate_page_bounds"], [1019, 1020])
        self.assertEqual(screens["s15-recent"]["possible_regions"], [127])
        self.assertIsNone(screens["s16-linear"]["candidate_page_bounds"])
        self.assertEqual(screens["s16-linear"]["possible_regions"], [])
        self.assertEqual(screens["s20-resident"]["candidate_page_bounds"], [1006, 1020])
        self.assertEqual(screens["s20-resident"]["possible_regions"], [125, 126, 127])
        self.assertEqual(
            result["controls_without_region_metric"], ["s34-dense", "s35-window", "s36-linear"]
        )
        self.assertEqual(result["routed_controls_outside_bound"], ["s37-sparse", "s38-hybrid"])

    def test_last_page_reserved_and_whole_region_matters(self):
        # With nine committed pages the automatic page is in region two.
        # Any hit in region zero is impossible until page three is available,
        # even though page zero itself still cannot be selected.
        self.assertEqual(c._bound(9, 4, 4, 0)["possible_regions"], [1])
        self.assertEqual(c._bound(9, 4, 4, 0)["region_hits_upper_per_language"], 0)
        self.assertIsNone(c._bound(9, 5, 4, 0)["region_hits_upper_per_language"])
        self.assertEqual(c._bound(9, 0, 4, 2)["region_hits_upper_per_language"], 0)
        for bad in ((9, 9, 4, 1), (9, -1, 4, 1), (9, True, 4, 1), (9, 1, 0, 1)):
            with self.assertRaises(ValueError):
                c._bound(*bad)

    def test_ranking_cannot_add_regions(self):
        for pages in (9, 23, 65):
            for width in range(pages):
                row = c._bound(pages, width, 8, 1)
                recent_first = [pages - lag for lag in range(2, width + 2)]
                possible = sorted({p // 8 for p in recent_first})
                self.assertEqual(row["possible_regions"], possible)
                for order in (
                    recent_first,
                    recent_first[::-1],
                    sorted(recent_first, key=lambda i: i % 3),
                ):
                    shortlist = order[:16] + [-1] * max(0, 16 - width)
                    regions = list(dict.fromkeys(i // 8 for i in shortlist if i >= 0))[:4]
                    self.assertTrue(set(regions) <= set(possible))
                    if row["region_hits_upper_per_language"] == 0:
                        self.assertTrue(all(i > 1 for i in regions))

    def test_eviction_and_global_exceptions(self):
        resident = dict(retrieval="exhaustive", correction="evicted")
        self.assertEqual(c._width(resident, 16), 15)
        self.assertEqual(c._width(dict(resident, resident_pages=64), 16), 63)
        self.assertEqual(c._bound(1022, 63, 8, 118)["region_hits_upper_per_language"], 0)
        for route in ("exhaustive", "indexed", "lexical"):
            with self.assertRaises(ValueError):
                c._width(dict(retrieval=route, correction="surviving"), 16)

    def test_source_change_or_executable_setting_rejected(self):
        files = {k: (c._ROOT / k).read_bytes() for k in c._FILES}
        files["icml2027/architecture/routing.py"] += b"\n"
        with self.assertRaises(ValueError):
            c._verify(files)
        del files["icml2027/training/train.py"]
        with self.assertRaises(ValueError):
            c._verify(files)
        with self.assertRaises(ValueError):
            c._constant(ast.parse("WIDTH = adjustable()"), "WIDTH")
