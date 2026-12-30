"""Public readback and receipt consistency using generated numbers only."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from seed_results import export as e
from seed_results.tests.test_check import _fixture


def sample():
    telemetry = dict(
        samples_per_gpu=3,
        mean_util_pct=58.0,
        min_gpu_mean_util_pct=41.0,
        mean_board_gib=22.0,
        mean_memory_fraction=0.28,
        min_gpu_mean_memory_fraction=0.25,
        mean_power_w=300.0,
    )
    receipt = dict(e.RECEIPT, attempts=1, scheduler_gpu_hours=1.0, telemetry=telemetry)
    summary = _fixture(e.decode(e.REPORT))
    return dict(diagnostic=summary, receipt=receipt, complete_sha256=e.pin(e.seal(summary)))


class Audit(unittest.TestCase):
    def test_only_one_pin(self):
        tag = "c" * 64
        log = ('[rank0] {"complete_sha256": "' + tag + '"}\n').encode()
        self.assertEqual(e.announced(log), tag)
        for corrupt in (log + log, b"", log[:-6], log.upper()):
            with self.assertRaises(ValueError):
                e.announced(corrupt)

    def test_canonical(self):
        record = sample()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.json"
            path.write_bytes(e.raw(record))
            self.assertEqual(e.decode(path), record)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                e.decode(path)

    def test_replay(self):
        record = sample()
        seal = record["complete_sha256"]
        self.assertEqual(e.audit(record, seal)["paired_routes"], 672)
        for key in ("spec", "release", "commit", "id"):
            other = deepcopy(record)
            other["receipt"][key] = "mismatch"
            with self.assertRaises(ValueError):
                e.audit(other, seal)
        for key, value in (
            ("samples_per_gpu", 0),
            ("mean_util_pct", 101),
            ("mean_power_w", float("nan")),
        ):
            other = deepcopy(record)
            other["receipt"]["telemetry"][key] = value
            with self.assertRaises(ValueError):
                e.audit(other, seal)
        with self.assertRaises(ValueError):
            e.audit(record, "a" * 64)
        record["diagnostic"]["elapsed_seconds"] += 1
        with self.assertRaises(ValueError):
            e.audit(record, seal)
