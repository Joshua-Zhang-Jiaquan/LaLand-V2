"""Check endpoint custody without a trained model or private histories."""

import contextlib
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from short_endpoint import __main__ as runner


class Records(TestCase):
    def test_chain_and_audit_identity(self):
        a = np.arange(512, dtype=np.float32).reshape(2, 256) / 9
        for i in range(20):
            r = runner.encode(a, i)
            self.assertEqual(r["audits"], 2 if i in (0, 10) else 0)
            np.testing.assert_equal(runner.decode(r, i), a)
            for key, value in (
                ("pair", True),
                ("pair", i + 1),
                ("local", r["local"][:-4]),
                ("audits", 1),
            ):
                with self.assertRaises(ValueError):
                    runner.decode(dict(r, **{key: value}), i)
        for bad in (-1.0, np.nan, np.inf):
            a[0, 0] = bad
            with self.assertRaises(ValueError):
                runner.encode(a, 0)

    def test_replay_and_interrupt(self):
        panel = list(range(40))
        previous = np.full((40, 2, 256), 3.0)
        previous[:, 0] = 9.0
        anchors = np.ones((40, 2), np.float64)
        meta = dict(
            arm="F2", step=11778, checkpoint="a" * 64, seed=42, positions=10**10
        )
        identity = dict(meta, cycle=4)
        trace = []
        stop = [True]

        def forward(net, i, *, audit):
            if i == 5 and stop[0]:
                stop[0] = False
                raise RuntimeError("test stop")
            trace.append((i, audit))
            return np.full(256, i + 1, np.float32)

        def aggregate(rows, bases, refs):
            self.assertEqual(rows, panel)
            np.testing.assert_equal(bases[:, 1], 3.0)
            np.testing.assert_equal(bases[:, 0, 0], np.arange(1, 41))
            np.testing.assert_equal(refs, anchors)
            return {"tested": True}

        with (
            TemporaryDirectory() as folder,
            patch.object(
                runner, "inputs", return_value=(meta, panel, previous, anchors)
            ),
            patch.object(
                runner.parent,
                "load",
                return_value=(SimpleNamespace(training=False), identity),
            ) as loader,
            patch.object(runner.local, "measure", side_effect=forward),
            patch.object(runner, "analyze", side_effect=aggregate),
            contextlib.redirect_stderr(StringIO()) as out,
        ):
            d = Path(folder).resolve()
            args = dict(
                root=d / "root",
                pilot=d / "pilot",
                private=d / "earlier",
                rows=d / "new",
            )
            with self.assertRaisesRegex(RuntimeError, "test stop"):
                runner.run(**args)
            pin = out.getvalue().strip().split("receipt=")[-1]
            self.assertEqual(len(pin), 64)
            for opts in (dict(resume="b" * 64), dict(resume=pin, replay=True), dict()):
                with self.assertRaises((ValueError, RuntimeError)):
                    runner.run(**args, **opts)
            first = runner.run(**args, resume=pin)
            self.assertEqual(first["targets"], 10240)
            last = first["archive"]
            self.assertEqual(last, out.getvalue().strip().split("receipt=")[-1])
            self.assertEqual(
                trace,
                [(i, i in (0, 1, 20, 21)) for i in [0, 1, 2, 3, 4, *range(4, 40)]],
            )
            self.assertEqual(loader.call_count, 2)
            again = runner.run(**args, resume=last, replay=True)
            self.assertEqual(first, again)
            self.assertEqual(loader.call_count, 2)
            with self.assertRaises(ValueError):
                runner.run(**dict(args, rows=args["private"]), resume=last, replay=True)
            p = args["rows"] / "pair-19.json"
            p.write_bytes(p.read_bytes() + b" ")
            with self.assertRaises((ValueError, RuntimeError)):
                runner.run(**args, resume=last, replay=True)

    def test_code_and_registration(self):
        self.assertEqual(runner.sha(runner.HERE / "DESIGN.md"), runner.DESIGN)
        self.assertEqual(len(runner.code()), 64)
