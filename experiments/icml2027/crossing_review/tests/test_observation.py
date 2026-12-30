"""Generated prefixes with a real screen exit and optional active extension."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from crossing_review.live import paired, report
from crossing_review.observation import observe, sha
from crossing_review.projection import project

D = 1 / 256


def encode(rows):
    return b"".join((json.dumps(r) + "\n").encode() for r in rows)


def logs(end=512, *, writing=False, offgrid=None, paid=0.25):
    rows, events = [], []
    dt = 0.0
    for j in range(1, end + 1):
        dt += D
        rows.append(dict(step=j, tokens=524288 * j, stage=0, batch=32, width=16384, hours=dt))

        def event(action):
            events.append(dict(event=action, step=j, attempt="A" if j <= 512 else "B", hours=dt))

        event("update")
        if (j % 128 == 0 or j == offgrid) and not (writing and j == end):
            if j >= 512:
                dt += D / 2
            event("checkpoint")
        if j == 512:
            event("exit")
            summary = dict(
                name="fake",
                training_sha256=sha(encode(rows)),
                costs_sha256=sha(encode(events)),
                prep=paid,
                trainer_hours=rows[-1]["hours"],
                rate_estimates=dict(
                    start=dt + paid,
                    ordinary=D,
                    evaluation=2 * D,
                    save=3 * D,
                    final=8 * D,
                    preparation=paid,
                ),
            )
    return encode(rows), encode(events), summary


class Observation(unittest.TestCase):
    def test_historical_and_observed_write(self):
        buf = logs(640)
        sample = observe(*buf)
        self.assertEqual(sample["published"], [128, 256, 384, 512, 640])
        x = report(*buf, 3.0)["forecast"]
        self.assertFalse(x["evidence"])
        self.assertEqual(x["observed_write_hours"], sample["hours"][-1] + D / 2)
        self.assertEqual(x["initial_save_hours"], 0.0)
        self.assertEqual(x["next_update"]["total_hours"], sample["hours"][-1] + 1.5 * D + 0.25)
        with self.assertRaises(ValueError):
            project(buf[-1]["rate_estimates"], target=3.0, **dict(sample, checkpoint_hours=1.0))

    def test_after_grid_and_offgrid(self):
        x = report(*logs(640, writing=True), 2.75)["forecast"]
        self.assertTrue(x["pending"])
        self.assertEqual(x["status"], "pending_publication")
        self.assertIsNone(x["first_publication"])
        q = report(*logs(576, offgrid=576), 2.5)["forecast"]
        self.assertEqual(q["first_publication"]["step"], 576)
        self.assertEqual(q["status"], "observed_within_target")
        q = report(*logs(576), 2.5, known_pause=True)["forecast"]
        self.assertEqual(q["status"], "pending_publication")
        with self.assertRaises(ValueError):
            report(*logs(512), 2.5, known_pause=True)

    def test_screen_anchor_or_live_event_changed(self):
        train, cost, summary = logs(514)
        for left, right in [
            (train[:-1], cost),
            (train, cost[:-1]),
            (train + b"\n", cost),
            (train.replace(b"524288,", b"524289,", 1), cost),
            (train, cost.replace(b'"A"', b'"X"', 1)),
            (train, cost[: cost.rfind(b"\n", 0, -1) + 1]),
            (train, cost + cost.splitlines(keepends=True)[-1]),
        ]:
            with self.assertRaises(ValueError):
                observe(left, right, summary)
        for key in ("prep", "trainer_hours", "training_sha256", "costs_sha256"):
            with self.assertRaises(ValueError):
                observe(train, cost, {**summary, key: 0})

    def test_reader_and_path(self):
        a, b, _ = logs()
        with TemporaryDirectory() as t:
            root = Path(t).resolve()
            (root / "training.jsonl").write_bytes(a)
            (root / "cost.jsonl").write_bytes(b)
            self.assertEqual(paired(root), (a, b))
            (root / "cost.jsonl").unlink()
            (root / "cost.jsonl").symlink_to(root / "training.jsonl")
            with self.assertRaises(ValueError):
                paired(root)

    def test_prep_charged_once(self):
        x = report(*logs(paid=0.25), 2.5, restart=2 * D)["forecast"]
        y = report(*logs(paid=0), 2.5, restart=2 * D)["forecast"]
        self.assertEqual(x["next_update"]["total_hours"] - y["next_update"]["total_hours"], 0.25)
        self.assertEqual(x["next_update"]["trainer_hours"], 2 + 3.5 * D)
