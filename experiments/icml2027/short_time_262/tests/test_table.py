"""Use the real verifier with generated clocks and a synthetic published boundary."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from short_time_262 import HERE, boundaries
from short_time_262.table import render, seconds
from short_time_262.tests.test_replay import PINS, PUBLIC, fixture


def save(path, data):
    raw = json.dumps(data, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class Tables(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=HERE)))
        self.enterContext(patch.object(boundaries, "HERE", root))
        (root / "evidence").mkdir()
        boundary = save(root / "evidence/F2-11650.json", PUBLIC)
        self.pins = PINS[0], boundary, PINS[2]
        self.data = fixture()
        self.data["pins"]["boundary"] = boundary
        self.path = root / "generated.json"
        self.sha = save(self.path, self.data)

    def test_exact_times_order_signed_savings_and_scope(self):
        text = render(self.path, self.sha, *self.pins)
        self.assertEqual(seconds(1234567890.5), "1.2345678905")
        self.assertIn("**+21.43%** in process CPU time and **+20.69%** in elapsed time", text)
        self.assertIn("1 · SL | 0.000000040 | 0.000000030 | -33.33% | 0.000000085 | 0.000000065 | -30.77%", text)
        self.assertIn("3 · LS | 0.000000040 | 0.000000070 | +42.86%", text)
        self.assertIn("Total | 0.000000040 | 0.000000055 | 1.3750 | +21.43% [-33.33%, +66.67%]", text)
        self.assertNotIn("0.000009020", text)  # excluded warmup
        self.assertNotIn(str(self.path), text)
        for label in (self.sha, "40,000,000", "peak memory", "one generated", "language quality"):
            self.assertIn(label, text)

    def test_bad_digest_or_stale_summary_is_rejected(self):
        with self.assertRaises(ValueError):
            render(self.path, "0" * 64, *self.pins)
        self.data["report"]["cpu"]["short_savings_pct"]["total"]["median"] += 1
        with self.assertRaisesRegex(ValueError, "stale paired statistics"):
            render(self.path, save(self.path, self.data), *self.pins)
