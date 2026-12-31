import copy
import json
import unittest
from reader_cast.analysis.verify import ROOT, analyze


class CastReplay(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "evidence/primary.json").read_bytes())

    def test_signed_total(self):
        result = analyze(self.doc)
        self.assertAlmostEqual(result["cpu"]["total"][2], 2.346585742478135)
        self.assertAlmostEqual(result["cpu"]["next63"][2], 2.8814097374238368)

    def test_corruption(self):
        for path in (
            ("cast", "R", "steps", "vocabulary", "tied", 1),
            ("phase", "U", "totals", "denoiser", "cpu_ns"),
            ("measured", 1, 0, "cpu", 1),
            ("paired", "cpu", "total", "U_over_R", 1),
        ):
            d = copy.deepcopy(self.doc)
            o = d
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] += 1
            with self.assertRaises(ValueError):
                analyze(d)

    def test_parity(self):
        self.doc["measured"][0][0]["signature"] = "f" * 64
        with self.assertRaises(ValueError):
            analyze(self.doc)
