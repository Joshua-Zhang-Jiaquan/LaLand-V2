from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from direction_cases import CUT, TARGETS, digest, expected
from direction_cases import frames, table
from opening_direction import terms


def sample():
    rows, cohort = [], []
    rng = np.random.default_rng(161)
    for i in range(8):
        first = np.full(CUT, 0, dtype="<u4")
        donor = np.full_like(first, 1)
        label = rng.integers(0, 24, TARGETS, dtype=np.int64)
        short = label.astype("<u4").tobytes()
        source = (short, first.tobytes() + short, donor.tobytes() + short)
        routes = np.array([[[0, 1]] * 8, [[256, 257]] * 8, [[1024, 1025]] * 8]).tolist()
        absent = np.arange(24) > 1
        vectors = rng.normal(size=(3, TARGETS, 24)).astype(np.float32)
        values = terms(*vectors, label, absent)
        rows.append(frames.encode((values, absent[label], [256, 0]), source, routes, i))
        cohort.append((source, routes, None))
    return rows, cohort


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.cohort = sample()
        cls.result = dict(
            table.header(),
            receipt=digest(cls.rows),
            **frames.reduce(cls.rows, cls.cohort),
        )

    def test_private_witness(self):
        self.assertEqual(len(self.rows), 8)
        self.assertTrue(all(len(json.dumps(x)) < 65536 for x in self.rows))
        for i in range(8):
            row = self.rows[i]
            self.assertEqual(row["work"], expected(i < 2))
            self.assertLess(row["count"], 256)
            self.assertEqual(row["hits"], [256, 0])
            self.assertGreater(row["count"], 0)

    def test_reorder_and_missing(self):
        with self.assertRaises(ValueError):
            frames.reduce(self.rows[:7], self.cohort)
        with self.assertRaises(ValueError):
            frames.reduce(self.rows[::-1], self.cohort)

    def test_tamper(self):
        for name, value in (
            ("hits", [0, 256]),
            ("numbers", ""),
            ("work", {}),
            ("key", "wrong"),
            ("count", False),
        ):
            rows = deepcopy(self.rows)
            rows[4][name] = value
            with self.assertRaises(ValueError):
                frames.reduce(rows, self.cohort)

    def test_public(self):
        a = table.validate(self.result)
        self.assertEqual(a["work"]["committed"], 7979520)
        self.assertEqual(a["work"]["decodes"], 66)
        self.assertEqual(a["work"]["vocab_rows"], 6144)
        self.assertEqual(a["work"]["mutations"], 6)
        for k, r in enumerate(a["cases"]):
            self.assertEqual(r["absent"], sum(row["count"] for row in self.rows[k::2]))
            self.assertEqual(r["historical_rows"], [1024, 0])
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "out"
            raw = (json.dumps(a, sort_keys=True, indent=2) + "\n").encode()
            p.write_bytes(raw)
            pin = sha256(raw).hexdigest()
            self.assertIn("All targets", table.render(p, pin))
            p.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                table.render(p, pin)

    def test_public_fails(self):
        for key, value in (
            ("work", {}),
            ("min_kl", 1.0),
            ("step", 11778),
            ("split", "development"),
            ("worst_identity", 1e-4),
            ("eligible_for_selection", True),
            ("receipt", "x"),
        ):
            with self.assertRaises(ValueError):
                table.validate(dict(self.result, **{key: value}))
        z = deepcopy(self.result)
        z["cases"][1]["levels"][0][1][1] += 1.0
        with self.assertRaises(ValueError):
            table.validate(z)
        z = deepcopy(self.result)
        z["cases"][0]["absent"] = 0
        with self.assertRaises(ValueError):
            table.validate(z)

    def test_per_source_signs(self):
        records = [
            dict(absent=1, levels=[[[0.02], [0.03]], [[0.01], [0.04]]])
            for _ in range(2)
        ]
        self.assertTrue(table.passed(records, 0))
        self.assertFalse(table.passed(records, 1))
        records[1]["levels"][1][0][0] = 0.02
        self.assertFalse(table.passed(records, 0))
        self.assertIn("overshoot", table.reading([-0.1, 0.1, 0.2]))


if __name__ == "__main__":
    unittest.main()
