"""Counterexamples for the local distributed update record."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from stream_state import review as r


class ReviewTest(TestCase):
    def test_record(self):
        record = r.verify()
        self.assertEqual(
            (record["consecutive_updates"], record["restored_updates"]), (32, 28)
        )

    def test_changed_training(self):
        for path, value in [
            (("teacher",), "a" * 64),
            (("initial",), "a" * 64),
            (("synthetic",), False),
            (("modes", "both", "updates", 1), "b" * 64),
            (("modes", "cast", "reloads"), 1),
            (("statistics", 0, "state_loss"), 0.0),
            (("statistics", 0, "objective"), 3.1),
            (("statistics", 0, "answer_count"), 12),
            (("statistics", 1, "grad"), 0.8),
        ]:
            records = r.verify()["students"]
            row = records["D2"]
            for k in path[:-1]:
                row = row[k]
            row[path[-1]] = value
            with self.subTest(key=path), self.assertRaises(ValueError):
                r.inspect(records)

    def test_replay_bytes(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / n for n in ("a", "b")]
            records = r.verify()
            for q in paths:
                q.mkdir()
                for a, d in records["students"].items():
                    (q / f"{a}.json").write_text(json.dumps(d))
            self.assertEqual(r.assemble(*paths), records)
            with self.assertRaises(ValueError):
                r.assemble(paths[0], paths[0])
            with (paths[0] / "P1.json").open("a") as p:
                p.write(" ")
            with self.assertRaises(ValueError):
                r.assemble(*paths)
