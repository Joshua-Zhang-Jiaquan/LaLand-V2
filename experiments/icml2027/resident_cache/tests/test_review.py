"""Validate the published synthetic receipt without loading model code."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from resident_cache.review import SNAPSHOT, read, review


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(SNAPSHOT.read_bytes())

    def test_complete(self):
        self.assertEqual(read(), (18, 2352))
        d, s, h = self.data["rows"][-5::2]  # 16K, batch 1, prompt plus generation
        self.assertEqual((d["native_peak"], d["resident_peak"]), (8351616, 2097152))
        self.assertEqual((s["native_peak"], s["resident_peak"]), (2129792, 2104960))
        self.assertEqual(h["timeline"], s["timeline"])
        self.assertNotEqual(h["trajectory"], s["trajectory"])

    def test_wrong_scope_or_coverage(self):
        for change in [
            dict(approved=True),
            dict(device="cuda"),
            dict(synthetic=1),
            dict(rows=self.data["rows"][:-1]),
            dict(rows=self.data["rows"][::-1]),
            dict(meta={}),
        ]:
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                review(dict(self.data, **change))

    def test_wrong_trace(self):
        for change in [
            dict(native_peak=393215),
            dict(resident_peak=262145),
            dict(timeline="f" * 64),
            dict(served=0),
            dict(calls=2.0),
            dict(trajectory="wrong"),
            dict(extra=1),
            dict(counts=dict(self.data["rows"][0]["counts"], forks=4)),
        ]:
            data = deepcopy(self.data)
            data["rows"][0].update(change)
            with self.subTest(fields=list(change)), self.assertRaises(ValueError):
                review(data)

    def test_replaced_trajectory(self):
        self.data["rows"][0]["trajectory"] = "0" * 64
        with TemporaryDirectory() as d:
            f = Path(d) / "changed.json"
            f.write_text(json.dumps(self.data, sort_keys=True, indent=2) + "\n")
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                read(f)
