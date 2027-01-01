"""Synthetic inventory and paired loss checks. No actual development files."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from copy_path import analysis as a
from copy_path import run
from short_reader_262 import report, COUNTS


class Study(TestCase):
    def test_native_pairing_and_joint_thresholds(self):
        raw = np.full((40, 2, 5, 256), 4.0, np.float64)
        raw[:, 0, 1] = 3.999
        raw[:, 0, 3] = 4.001
        old = report(raw, [dict.fromkeys(COUNTS, 0)] * 40, np.full((40, 2), 4.0))

        def result(i):
            scores = np.full((8, 256), 4.0, np.float64)
            scores[0] = raw[i, 0, 1]
            scores[1] = raw[i, 0, 3]
            scores[7] = 3.998
            scores[4] = 3.998
            return (
                scores,
                dict.fromkeys(a.ACTIVITY, 0),
                0.0,
                dict.fromkeys(a.NAMES[2:], 0.0),
            )

        items = [result(i) for i in range(40)]
        r = a.aggregate(items, dict(results=old))
        self.assertEqual(
            r["criteria"],
            dict(
                positive_lower=[k for k in a.CONTROLS if k != "scalar"],
                existing=True,
                position=False,
                distance=True,
                all_seven=False,
            ),
        )
        for k in ("all", "first", "later"):
            c = r["results"][k]["contrasts"]
            self.assertEqual(c["near"]["better"], 20)
            self.assertAlmostEqual(c["near"]["trimmed"], 0.001)
            self.assertEqual(c["scalar"]["tied"], 20)
        items[3][0][0, 17] = 0
        with self.assertRaises(ValueError):
            a.aggregate(items, dict(results=old))

    def test_one_live_history_and_all_controls(self):
        rng = np.random.default_rng(99)
        x = rng.integers(0, 10000, size=262144, dtype=np.uint32)
        y = rng.integers(0, 10000, size=262144, dtype=np.uint32)
        start = len(x) - 256
        x[start - 4 : start + 4] = x[11000:11008]
        x[start + 16 : start + 26] = x[-2300:-2290]
        levels, counts, error, excess = a.score(x, y, np.full(256, 5.0), 11650)
        self.assertLess(error, 2e-10)
        self.assertLessEqual(max(excess.values()), a.LOG_TWO + 1e-11)
        self.assertEqual(levels.shape, (8, 256))
        self.assertGreaterEqual(counts["correct_remote_inherited"], 3)
        self.assertLess(levels[-1, 1], levels[6, 1])
        self.assertLess(levels[-1, 1], levels[3, 1])
        with self.assertRaises(ValueError):
            a.score(x[:-1], y, np.full(256, 5.0), 11650)

    def test_parent_receipts_and_order(self):
        for k, n, key, flag in (
            (11650, 2, "loss", "mutations"),
            (11778, 1, "local", "audits"),
        ):
            with TemporaryDirectory() as f:
                folder = Path(f).resolve()
                meta = dict(step=k)
                h = sha256()

                def write(name, record):
                    raw = json.dumps(record, sort_keys=True).encode()
                    (folder / name).write_bytes(raw)
                    h.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())

                write("bind.json", meta)
                for j in range(20):
                    x = np.full((2, n, 256), 10.0, dtype="<f4")
                    x[:, 0] = j
                    write(
                        f"pair-{j:02d}.json",
                        dict(
                            pair=j,
                            **{
                                key: b64encode(x.tobytes()).decode(),
                                flag: 2 * n if j in (0, 10) else 0,
                            },
                        ),
                    )
                archive = dict(meta, archive=h.hexdigest())
                arr = run.archive(folder, archive)
                np.testing.assert_equal(arr[:, 25], np.arange(20).repeat(2))
                with self.assertRaises(ValueError):
                    run.archive(folder, dict(archive, archive="0" * 64))
                (folder / "pair-19.json").unlink()
                with self.assertRaises(ValueError):
                    run.archive(folder, archive)
