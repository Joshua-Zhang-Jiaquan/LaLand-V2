import json
from pathlib import Path
import unittest

from activation_risk import result


class TestRelease(unittest.TestCase):
    def test_reproduction(self):
        raw = (Path(result.__file__).with_name("sensitivity.json")).read_bytes()
        regenerated = json.dumps(result.review(), sort_keys=True, indent=2, allow_nan=False) + "\n"
        self.assertEqual(raw, regenerated.encode())

    def test_only_three_fixed_rules(self):
        r = result.review()
        self.assertEqual(set(r["results"]), {"earlier_affine", "paired_affine", "lookup"})
        self.assertEqual(r["comparator"], "protected_neural")
        self.assertFalse(r["eligible_for_nomination"])
        for row in r["results"].values():
            self.assertLessEqual(row["union_count_upper"], 256)
            self.assertEqual(row["simultaneous"]["rules"], 3)
            self.assertLessEqual(
                row["individual"]["event_rate_upper"], row["simultaneous"]["event_rate_upper"]
            )

    def test_lengths(self):
        row = dict(documents=256, tokens=65536, blocks=2048, affected_documents=1, active_blocks=8)
        with self.assertRaises(ValueError):
            result.extract(dict(lengths={"4096": row}))
        with self.assertRaises(ValueError):
            result.extract(dict(lengths={"4096": row, "16384": dict(row, documents=255)}))
        with self.assertRaises(ValueError):
            result.extract(dict(lengths={"4096": row, "16384": dict(row, active_blocks=9)}))
        self.assertEqual(
            result.extract(dict(lengths={"4096": row, "16384": row}))["union_count_upper"], 2
        )
