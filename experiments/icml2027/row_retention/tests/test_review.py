"""Reconcile the aggregate and reject altered dispatch or carry records."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from row_retention import review


class Integrity(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = review.read()

    def test_recorded_changes(self):
        actual = review.report(self.data)
        self.assertFalse(actual["hardware_qualified"])
        self.assertEqual((review.HERE / "comparison.json").read_bytes(), review.encode(actual))
        rows = actual["records"]
        self.assertEqual(len(rows), 24)
        for i, (n, decoder, schedule) in enumerate(review.GRID):
            observed = rows[i]
            self.assertEqual(observed["positions"], n * 4096)
            self.assertEqual(observed["decoder"], decoder)
            self.assertEqual(observed["schedule"], schedule)
            raw = self.data["rows"][i]
            self.assertEqual(observed["sampled_peak_gib"] * review.GIB, raw["sampled_peak_bytes"])
            self.assertEqual(observed["end_archive_bytes"], n * 4096 * (256 * 4 + 4) + 6 * 2**20)
            if schedule == "cast":
                self.assertEqual(observed["change_in_matrix_flops_vs_cast"], 0)
                self.assertEqual(observed["casts"], 1)
            if n == 1:
                self.assertEqual(observed["peak_bytes_vs_one"], 0)

    def test_boundaries(self):
        for key, value in (
            ("positions", 524288),
            ("decoder", "diffusion"),
            ("active_targets", 0),
            ("outer_checkpoint", 0),
            ("sampled_peak_bytes", 0),
            ("forward_peak_bytes", 1),
            ("storage_samples", 1.0),
            ("forward_peak_operator", ""),
            ("matrix_flops", -1),
            ("gradient_elements", 0),
            ("forward_tiles", 1),
            ("replay_tiles", 1),
            ("replay_casts", 1),
            ("gradient_bucket_and_moments_bytes", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(self.data)
                bad["rows"][-1][key] = value
                review.verify(bad)

    def test_carry_and_order(self):
        for key in (
            "kv_bytes",
            "raw_bytes",
            "index_bytes",
            "forward",
            "backward",
            "forward_chunks",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = deepcopy(self.data)
                value = bad["rows"][-2]["carry"][key]
                if type(value) is list:
                    value.reverse()
                else:
                    bad["rows"][-2]["carry"][key] -= 1
                review.verify(bad)
        bad = deepcopy(self.data)
        bad["rows"][-1], bad["rows"][-2] = bad["rows"][-2], bad["rows"][-1]
        with self.assertRaises(ValueError):
            review.verify(bad)

    def test_source_and_anchor(self):
        bad = deepcopy(self.data)
        bad["source"]["hardware_qualified"] = True
        with self.assertRaises(ValueError):
            review.verify(bad)
        bad = deepcopy(self.data)
        bad["rows"][0]["sampled_peak_bytes"] += 4
        with self.assertRaises(ValueError):
            review.verify(bad)

    def test_two_output_directories(self):
        with TemporaryDirectory() as root:
            a, b = (Path(root) / name for name in ("first", "second"))
            for folder in (a, b):
                folder.mkdir()
                for i, row in enumerate(self.data["rows"]):
                    item = dict(source=self.data["source"], result=row, setting=i)
                    (folder / f"{i}.json").write_bytes(review.encode(item))
            self.assertEqual(review.paired(a, b), self.data)
            with self.assertRaises(ValueError):
                review.paired(a, a)
            last = b / "23.json"
            entry = review.json.loads(last.read_bytes())
            entry["result"]["sampled_peak_bytes"] += 4
            last.write_bytes(review.encode(entry))
            with self.assertRaises(ValueError):
                review.paired(a, b)
            last.unlink()
            with self.assertRaises(ValueError):
                review.packet(b)
            last.hardlink_to(a / last.name)
            with self.assertRaises(ValueError):
                review.paired(a, b)
            last.unlink()
            last.symlink_to(a / last.name)
            with self.assertRaises(ValueError):
                review.packet(b)
