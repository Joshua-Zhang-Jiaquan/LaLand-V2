from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from wide_clock import history


class History(unittest.TestCase):
    def test_retained_only(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "iterative-v4-f1-s42"
            out.mkdir()
            path = out / "training.jsonl"
            bounds = {}
            h = sha256()
            part = sha256()
            previous = 8834
            tokens = 0
            with path.open("wb") as stream:
                for n in range(1, 11009):
                    stage = 0 if n <= 8834 else (1 if n <= 10882 else 2)
                    w = (16384, 65536, 131072)[stage] if n != 8834 else 15936
                    batch = 32 if n <= 8833 else 16
                    tokens += batch * w
                    row = dict(
                        step=n,
                        stage=stage,
                        width=w,
                        batch=batch,
                        tokens=tokens,
                        hours=2 * n,
                        seconds=450,
                        throughput=batch * w / 450,
                        objective=4.0,
                        grad=1.0,
                    )
                    if n in (*history.BOUNDARIES, 11008):
                        row.update(dev=3, dev_metric="causal")
                    buf = json.dumps(row).encode() + b"\n"
                    stream.write(buf)
                    h.update(buf)
                    if n > 8834:
                        part.update(buf)
                    if n == 8834:
                        first = dict(
                            measured={
                                "F1": dict(
                                    positions=tokens,
                                    trainer_hours=2 * n,
                                    credited_hours=n,
                                    source=history.b.SOURCE,
                                    release=history.b.RELEASE,
                                )
                            }
                        )
                    if n == 9728:
                        stop = dict(
                            prefix=h.hexdigest(),
                            recorded_trainer_h=2 * n,
                            retained_optimizer_h=n,
                            checkpoint="a" * 64,
                        )
                    if n in history.BOUNDARIES:
                        bounds["F1", n] = dict(
                            step=n,
                            previous=previous,
                            updates_sha256=part.hexdigest(),
                            cumulative_trainer_gpu_hours=2 * n,
                            development_nll=3,
                            cumulative_optimizer_gpu_hours=n,
                            interval=dict(seconds=(n - previous) * 450),
                        )
                        previous = n
                        part = sha256()
                stream.write(b"unrelated unfinished suffix")

            def read(path, expected):
                return first if expected == history.FIRST else dict(reader={"F1": stop})

            with (
                patch.object(history.b, "read", read),
                patch.object(history, "_boundary", lambda out, arm, r: r["previous"] * 2),
            ):
                with closing(history.prefixes(out, "F1", bounds)) as rows:
                    n, row, clock = next(rows)
                self.assertEqual(n, 11008)
                self.assertEqual(
                    clock, dict(credited_hours=n, trainer_hours=2 * n, prefix_sha256=h.hexdigest())
                )
                history.stable(out, n, h.hexdigest())
                with (
                    patch.dict(stop, prefix="0" * 64),
                    self.assertRaisesRegex(ValueError, "interrupted"),
                ):
                    next(history.prefixes(out, "F1", bounds))
                with (
                    patch.dict(bounds["F1", 10882], updates_sha256="0" * 64),
                    self.assertRaisesRegex(ValueError, "stage segment"),
                ):
                    next(history.prefixes(out, "F1", bounds))
                with path.open("r+b") as f:
                    f.write(b"!")
                with self.assertRaisesRegex(ValueError, "prefix changed"):
                    history.stable(out, n, h.hexdigest())
                with self.assertRaises(ValueError):
                    next(history.prefixes(out, "F1", bounds))

    def test_reject_truncated_repeated_or_forked_updates(self):
        row = dict(
            step=1,
            stage=0,
            width=16384,
            batch=32,
            tokens=524288,
            hours=1,
            seconds=1,
            throughput=524288,
            objective=0,
            grad=0,
        )
        line = json.dumps(row).encode() + b"\n"
        for n, buf, h in (
            (1, line[:-1], 0),
            (2, line, 1),
            (1, line, 1),
            (1, line.replace(b"{", b'{"step":1,'), 0),
        ):
            with self.assertRaises(ValueError):
                history._update(n, buf, h)
