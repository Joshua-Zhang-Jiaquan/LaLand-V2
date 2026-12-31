"""Test the private record chain independently of model weights or real histories."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import short_reader_262 as s
from short_reader_262 import __main__ as main


class Capture(TestCase):
    def test_score_identity_and_audits(self):
        x = np.arange(1024, dtype=np.float32).reshape(2, 2, 256) / 128
        for i in range(20):
            y = main.encode(i, x)
            self.assertEqual(y["mutations"], 4 if i in (0, 10) else 0)
            np.testing.assert_array_equal(main.decode(y, i), x)
            for k, bad in (("mutations", 3), ("loss", y["loss"][:-8]), ("pair", i + 1)):
                with self.assertRaises(ValueError):
                    main.decode(dict(y, **{k: bad}), i)
        with self.assertRaises(ValueError):
            main.encode(0, x.astype(np.float64))

    def test_resume_and_replay(self):
        ids = [np.array([i], dtype=np.uint32) for i in range(40)]
        anchors = np.full((40, 2), 2.0)
        meta = {"reader": "b" * 64, "version": "fake", "select": False}
        seen = []
        flag = [True]

        def predict(net, x, *, audit):
            i = int(x[0])
            if i == 7 and flag[0]:
                flag[0] = False
                raise RuntimeError("interrupted")
            self.assertEqual(audit, i in (0, 1, 20, 21))
            seen.append(i)
            return np.full((2, 256), i + 1, dtype=np.float32)

        def sparse(x, y, base):
            self.assertEqual(int(x[0]) ^ 1, int(y[0]))
            np.testing.assert_array_equal(base, np.full((2, 256), int(x[0]) + 1))
            return np.repeat(base[:, None, :], 5, axis=1).astype(
                np.float64
            ), dict.fromkeys(s.COUNTS, 0)

        with (
            TemporaryDirectory() as temp,
            patch.object(main, "validate", return_value=(meta, ids, anchors, {})),
            patch.object(
                main.old, "load", return_value=(SimpleNamespace(training=False), {})
            ) as loader,
            patch.object(main.neural, "measure", side_effect=predict),
            patch.object(main.index, "one", side_effect=sparse),
            redirect_stderr(StringIO()) as stderr,
        ):
            d = Path(temp).resolve()
            args = (d / "root", d / "pilot", "x", "y", d / "private")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                main.run(*args)
            receipt = stderr.getvalue().split("receipt=")[-1].strip()
            self.assertEqual(len(receipt), 64)
            self.assertEqual(seen, list(range(7)))
            with self.assertRaises(ValueError):
                main.run(*args, receipt="0" * 64)
            with self.assertRaises(ValueError):
                main.run(*args, receipt=receipt, replay=True)
            out = main.run(*args, receipt=receipt)
            self.assertEqual(seen[7:], list(range(6, 40)))
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(main.run(*args, receipt=out["archive"], replay=True), out)
            self.assertEqual(loader.call_count, 2)
            self.assertFalse(out["results"]["criteria"]["all_five"])
            p = args[-1] / "pair-02.json"
            p.write_bytes(p.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                main.run(*args, receipt=out["archive"], replay=True)
