"""Arithmetic only, including the lower boundary at which no work can be removed."""

import unittest

from stream_geometry.audit import audit
from stream_outer.geometry import check


class Geometry(unittest.TestCase):
    def test_canonical(self):
        for width, visits, old, direct in (
            (131072, 64, 38, 346),
            (262144, 128, 146, 762),
            (524288, 256, 426, 1658),
        ):
            with self.subTest(width=width):
                check("200m", width, 4096, 16, 256)
                spec = audit(width)
                counts = spec["segment_visit_scenarios"]
                self.assertEqual(counts["bypass_outer"]["segment_visits"], visits)
                self.assertEqual(counts["full_outer"]["segment_visits"], visits * 3 // 2)
                for name, mib in (("forward", old), ("bypass_outer", direct)):
                    record = spec["shared_archive"]["boundaries"][name]
                    self.assertEqual(record["kv_bytes"] + record["posting_bytes"], mib << 20)

    def test_unsupported(self):
        self.assertFalse(audit(65536)["outer_checkpoint"])
        for case in (
            ("200m", 65536, 4096, 16, 256),
            ("200m", 131072, 4096, 32, 256),
            ("200m", 131072, 4096, 8, 256),
            ("200m", 131072, 8192, 16, 256),
            ("200m", 131072, 4096, 16, 512),
            ("1b", 131072, 4096, 16, 256),
            ("tiny", 256, 64, 4, 256),
            ("tiny", 256, 64, 2, 13.0),
        ):
            with self.subTest(case=case), self.assertRaises(ValueError):
                check(*case)
        check("tiny", 256, 64, 2, 256)
        check("tiny", 288, 64, 2, 13)
