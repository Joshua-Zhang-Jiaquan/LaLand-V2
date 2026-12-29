"""Read the aggregate receipts in a process with no model or private data."""

from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import statistics
import tempfile
import unittest

from route_replay import review as r


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ddp = json.loads((r.HERE / "ddp.json").read_bytes())
        cls.version = r.distributed(cls.ddp)
        cls.point = json.loads((r.HERE / "timings/rr-bench-a-16384.json").read_bytes())

    def test_consistency(self):
        report = r.verify()
        cells = report["cells"]
        self.assertEqual(len(cells), 26)
        self.assertEqual(sum(v["timings_per_run"] for v in report["summary"]), 104)
        for key, count in zip(report["summary"], (10, 10, 6), strict=True):
            for j, trial in enumerate(key["trials"]):
                measures = [
                    pair[j]["ratios"]
                    for pair in cells
                    if pair[j]["spec"][2:] == [key["segment"], key["sweeps"]]
                ]
                self.assertEqual(len(measures), count)
                self.assertEqual(
                    sum(t < 1 for group in measures for t in group), trial["improved_pairs"]
                )
                self.assertEqual(
                    statistics.median(statistics.median(g) for g in measures),
                    trial["median_of_cell_ratios"],
                )
        stream = StringIO()
        with redirect_stdout(stream):
            r.table(report)
        text = (r.HERE / "TIMINGS.md").read_text()
        self.assertTrue(text.endswith(stream.getvalue()))

    def test_timing_grid(self):
        for key, val in (
            ("hardware_qualified", True),
            ("device", "gpu"),
            ("length", 65536),
            ("threads", 2),
            ("orders", [["native", "saved"]] * 4),
            ("source", {}),
            ("cells", self.point["cells"][1:]),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                r.run(dict(self.point, **{key: val}), 16384, self.version)

    def test_cell_tampering(self):
        for subpath, value in (
            (("payload", "native", "retained_postings"), 0),
            (("payload", "saved", "posting_writes"), 0),
            (("observed", "entries"), 1),
            (("observed", "differences"), 1),
            (("observed", "checksum"), "f" * 64),
            (("timings_ns", 1, "native"), True),
            (("timings_ns", 2, "saved"), 0),
        ):
            trial = deepcopy(self.point)
            obj = trial["cells"][0]
            for part in subpath[:-1]:
                obj = obj[part]
            obj[subpath[-1]] = value
            with self.subTest(field=subpath), self.assertRaises(ValueError):
                r.run(trial, 16384, self.version)

    def test_distributed_receipt(self):
        for field, value in (
            ("model", self.ddp["checks"][0]["initial"]),
            ("objective", float("nan")),
            ("gradients", "bad"),
            ("route_totals", {"builds": 8}),
        ):
            fixture = deepcopy(self.ddp)
            fixture["checks"][0]["updates"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                r.distributed(fixture)

    def test_manifest_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "ddp.json").write_bytes((r.HERE / "ddp.json").read_bytes())
            (root / "timings.sha256").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "timing manifest"):
                r.verify(root)
