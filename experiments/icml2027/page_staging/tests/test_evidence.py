"""Reconstruct all accounting identities using only the published measurements."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

from resident_cache.review import read, SNAPSHOT


DATA = Path(__file__).parents[1] / "evidence.json"


class StageReceipt(unittest.TestCase):
    def setUp(self):
        self.raw = DATA.read_bytes()
        self.report = json.loads(self.raw)

    def test_grid(self):
        self.assertEqual(
            sha256(self.raw).hexdigest(),
            "d4e8a4eced7efd0c9b4b40c9f77b7bda5b45a68016b6114d36b802bbe6104adb",
        )
        self.assertIs(self.report["approved"], False)
        self.assertIs(self.report["synthetic"], True)
        self.assertEqual(self.report["device"], "cpu")
        self.assertEqual(read(), (18, 2352))
        self.assertEqual(self.report["reference"], sha256(SNAPSHOT.read_bytes()).hexdigest())
        ref = json.loads(SNAPSHOT.read_bytes())
        self.assertEqual(self.report["torch"], ref["torch"])
        expected = [
            (row, layers) for row in ref["rows"] if row["family"] != "dense" for layers in (1, 2)
        ]
        self.assertEqual(len(expected), 24)
        for (r, layers), obs in zip(expected, self.report["rows"], strict=True):
            for k in ("family", "span", "batch", "served", "trajectory"):
                self.assertEqual(obs[k], r[k])
            self.assertEqual(obs["external"], layers)
            self.assertEqual(obs["history_peak"], r["resident_peak"])

    def test_traffic(self):
        for r in self.report["rows"]:
            n, k, b = r["span"], r["external"], r["batch"]
            served = r["served"]
            m = r["meter"]
            reads = b * k * 2
            slot = 512
            self.assertEqual(m["history_write_bytes"], k * 64 * n * b)
            for source in ("new", "old"):
                self.assertEqual(m[source + "_bytes"], slot * m[source + "_slots"])
            self.assertEqual(
                m["new_slots"] + m["old_slots"] + m["padded_slots"], reads * 3 * n // 32
            )
            self.assertEqual(r["decode_old_bytes_without_reuse"], 32 * r["decode_old_bytes"])
            self.assertEqual(r["prompt_old_bytes"] + r["decode_old_bytes"], m["old_bytes"])
            self.assertEqual(
                r["prompt_old_bytes"] + r["decode_old_bytes_without_reuse"],
                r["old_bytes_without_reuse"],
            )
            tail = 256 if served else 0
            p = n - tail
            c = 4096 if n == 16384 else 1024
            cap = 0
            for start in range(0, p, 32):
                if start >= c:
                    cap += 2 + int(start % c == 0)
            cap += 3 * tail // 32
            self.assertEqual(r["old_slot_limit"], cap * reads)
            self.assertLessEqual(m["old_slots"], cap * reads)
            self.assertEqual(r["bank_peak"], reads * 3 * (slot + 8) if served else 0)
            self.assertEqual(r["combined_peak"], r["bank_peak"] + r["history_peak"])
            self.assertEqual(m.get("reused_bytes", 0), reads * 3 * 31 * slot * tail // 32)
            self.assertEqual(m.get("reused_valid_slots", 0) * slot, 31 * r["decode_old_bytes"])

    def test_frozen_contrast(self):
        for family in ("sparse", "hybrid"):
            (row,) = [
                x
                for x in self.report["rows"]
                if x["family"] == family
                and x["span"] == 16384
                and x["served"]
                and x["external"] == 2
            ]
            self.assertEqual(row["prompt_old_bytes"], 1089536)
            self.assertEqual(row["decode_old_bytes"], 49152)
            self.assertEqual(row["decode_old_bytes_without_reuse"], 1572864)
            self.assertEqual(row["bank_peak"], 6240)
