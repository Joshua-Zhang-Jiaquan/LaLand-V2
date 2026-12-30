"""Reconcile deterministic generated totals and the primary sensitivity contrast."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

from posting_check import occupancy, study


class Evidence(unittest.TestCase):
    def test_all_generated_cases_and_work(self):
        raw = (Path(__file__).resolve().parents[1] / "evidence.json").read_bytes()
        self.assertEqual(
            sha256(raw).hexdigest(),
            "ef3a0cbcf00994616dd64e882c5f1dcb3ce907028defbf8e813bbff12eed2442",
        )
        release = json.loads(raw)
        self.assertEqual(study.encode(release), raw)
        self.assertEqual(release["occupancy"], occupancy.report())
        self.assertEqual(release["source"]["implementation"], study.source()["implementation"])
        q = release["generated"]
        self.assertEqual(q, study.test_cases())
        t = q["totals"]
        self.assertEqual(
            (q["offsets"], t["cases"], t["exact"], t["bounded"], t["original"]),
            (36, 132, 89, 86, 41),
        )
        self.assertEqual(t["wrong_acceptances"], 0)
        self.assertEqual(t["overflow_valid_omitted"], 3)
        self.assertEqual(t["repetitions"], 43)
        self.assertEqual(t["rescued"], 45)
        for k, v in q["histogram"].items():
            self.assertEqual(sum(v.values()), t["cases"])
            self.assertEqual(max(map(int, v)), 11)
            if k in ("posting_rows", "raw_pages"):
                key, size = ("posting_bytes", 4) if k == "posting_rows" else ("raw_bytes", 64)
                self.assertEqual(sum(int(j) * n * size for j, n in v.items()), t[key])
