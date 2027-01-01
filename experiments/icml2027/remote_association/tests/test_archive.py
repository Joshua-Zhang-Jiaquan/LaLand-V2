"""Private report codec, custody and factorial layout on generated data only."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from remote_association import __main__ as run


def payload(i):
    scores = np.full((2, 2, 256), i + 1, dtype=np.float32)
    return run.encode(i, scores, [run.RECEIPT] * 4 if i in (0, 10) else [])


class Audit(TestCase):
    def test_plan_and_implementation(self):
        self.assertEqual(run.sha(run.HERE / "DESIGN.md"), run.DESIGN)
        self.assertEqual(len(run.code()), 64)
        self.assertEqual(run.code(), run.code())

    def test_receipts(self):
        for i in (0, 1, 10, 19):
            rec = payload(i)
            self.assertEqual(run.decode(rec, i).shape, (2, 2, 256))
            for unknown in (
                dict(rec, loss=rec["loss"] + "AA"),
                dict(rec, pair=True),
                dict(rec, pair=i + 1),
                dict(rec, wrong=1),
                dict(rec, audits=[{"mass": True}]),
            ):
                with self.assertRaises(ValueError):
                    run.decode(unknown, i)
        rec = payload(0)
        rec["audits"][0] = dict(run.RECEIPT, mass=1)
        with self.assertRaises(ValueError):
            run.decode(rec, 0)
        with self.assertRaises(ValueError):
            run.encode(1, np.ones((2, 2, 256)), [])
        with self.assertRaises(ValueError):
            run.encode(1, np.full((2, 2, 256), np.nan, dtype=np.float32), [])

    @staticmethod
    def anchors():
        rows = np.broadcast_to(
            np.arange(18, dtype=np.float32)[None, :, None], (2, 18, 256)
        ).copy()
        rows[:, 17] = rows[:, 10]
        return [(rows, None, "a" * 64)] * 20

    def test_channel_assignment(self):
        saved = [
            np.broadcast_to(
                np.array([8, 18], dtype=np.float32)[None, :, None], (2, 2, 256)
            )
        ] * 20
        report = run.joint(self.anchors(), saved)
        self.assertEqual(
            {k: v["mean"] for k, v in report["effects"].items()},
            dict(
                intact_gain=1,
                interaction=3,
                short_minus_factorized=-7,
                factorized_exchange=10,
                native_exchange=7,
            ),
        )
        self.assertTrue(report["both_positive"])
        with self.assertRaises(ValueError):
            run.joint(self.anchors(), saved[:-1])
        anchors = self.anchors()
        anchors[2][0][0, 17, 0] = 0
        with self.assertRaises(ValueError):
            run.joint(anchors, saved)

    def test_completed_replay_and_forgery(self):
        with TemporaryDirectory() as td:
            base = Path(td).resolve()
            args = {k: base / k for k in ("root", "private", "pilot", "rows")}
            rows = args["rows"]
            rows.mkdir(mode=0o700)
            meta = {"m": "generated"}
            h = run.sha256()
            for name, record in zip(
                run.parent.FILES, [meta] + [payload(i) for i in range(20)], strict=True
            ):
                run.parent.custody.emit(rows / name, record)
                run.parent.custody.consume(h, rows / name)
            with (
                patch.object(run, "inputs", return_value=(meta, None, self.anchors())),
                patch.object(run, "append", side_effect=RuntimeError),
            ):
                out = run.run(**args, replay=True, resume=h.hexdigest())
                self.assertEqual(out["archive"], h.hexdigest())
                self.assertEqual(out["direct"], 8)
                with self.assertRaises(ValueError):
                    run.run(**args, replay=True, resume="f" * 64)
                with self.assertRaises(ValueError):
                    run.run(**dict(args, rows=args["private"]))
