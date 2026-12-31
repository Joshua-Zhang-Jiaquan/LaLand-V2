"""Generated receipts and synthetic credited rows. No model or runtime dependencies."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from state_trace import SAMPLE_VALUES, verify

LOSSES = dict(denoise=3.5, answers=1.8, router=0.0, state_loss=0.5, grad=0.35, objective=3.42)
STOPS = (120, 8834, 8954, 10882, 11002, 11394, 11514, 11650, 11770, 11778)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def row(i):
    # Independent positions via remaining 1 Gi and 2 Gi position stages.
    if i < 8834:
        return dict(step=i, stage=0, width=16384, batch=32, tokens=i * 524288, **LOSSES)
    if i == 8834:
        return dict(step=i, stage=0, width=15936, batch=16, tokens=10**10 - 5 * 2**30, **LOSSES)
    for j, end in enumerate((10882, 11394, 11650, 11778)):
        if i <= end:
            width = 65536 << j
            tokens = 10**10 - (3 - j) * 2**30 - (end - i) * width * 16
            return dict(step=i, stage=j + 1, width=width, batch=16, tokens=tokens, **LOSSES)
    raise ValueError("fixture beyond curriculum")


def sample():
    return dict(values=11523, max_abs=0.0, exact=True, loss_differences=dict.fromkeys(LOSSES, 0.0))


class Trace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        self.log = self.out / "training.jsonl"

    def build(self, start=120, stop=8834, end=8834):
        self.start = start
        self.path = self.out / f"restart-{start}.json"
        cursor = dict(step=start, file=f"step-{start:06d}.pt", sha256="c" * 64)
        self.args = dict(start=start, stop=stop, end=end, cursor_pin=digest(cursor))
        self.rows = [row(k) for k in range(start + 1, min(start + 2, end) + 1)]
        self.write_log()
        seen = [entry["step"] for entry in self.rows]
        repeated = stop == start + 1
        if repeated:
            seen.append(stop)

        def positions(i):
            return row(i)["tokens"] - row(i - 1)["tokens"]

        self.record = dict(
            checkpoint=cursor,
            world=8,
            bucket_cap_mb=64,
            discarded_positions=positions(start + 1) + positions(stop if repeated else start + 2),
            credited_positions=sum(positions(entry["step"]) for entry in self.rows),
            updates=[dict(step=i, checks=[sample() for _ in range(8)]) for i in seen],
        )
        self.dump()

    def dump(self):
        self.path.write_text(json.dumps(self.record, indent=2) + "\n")

    def write_log(self):
        self.log.write_text("{}\n" * self.start + "".join(json.dumps(r) + "\n" for r in self.rows))

    def verify(self, **changes):
        return verify(self.out, **{**self.args, **changes})

    def test_registered_inventory(self):
        # Independent trainable sizes for the 640-wide, 20+8 layer student.
        d, h, w, p = 640, 128, 160, 64
        base = [248320 * 256, 256 * d, 32 * d, d, d, 2 * h * d, d * d, d * d, d]
        layers = [
            n
            for f in [2048] * 20 + [1856] * 8
            for n in (d, d, d * (d + 2 * h), d * d, 2 * f * d, f * d, d)
        ]
        local = [d, 4 * h * d, h * d]
        condition = [d * w, h * w, w * d, w, w * h, h * w, 32 * w, h * h, w * 3]
        cell = [w, w * w, 3 * w * w, w * w, w, 4 * w * w, 2 * w * w, 2 * w]
        copy = [d * p, h * p, 32 * p, 32 * p, 32 * 32, d, 1, 32, 33 * d, 33, d, 1]
        sizes = base + layers + local + condition + cell + copy
        self.assertEqual(sum(sizes), 200_527_043)
        self.assertEqual(sum(3 * min(n, 16) + 1 for n in sizes), SAMPLE_VALUES)

    def test_all_widths_alignment_and_short_pause(self):
        for start, stop in zip(STOPS, STOPS[1:]):
            for left, end in (
                (start, stop),
                (start, start + 1),
                (start + 1, start + 2),
                (stop - 2, stop - 1),
                (stop - 2, stop),
                (stop - 1, stop),
            ):
                with self.subTest(start=left, stop=stop, end=end):
                    self.build(left, stop, end)
                    self.assertEqual(self.verify(), digest(self.record))

    def test_nonzero_is_not_exact(self):
        self.build()
        before = self.verify()
        checks = self.record["updates"][1]["checks"]
        checks[0].update(exact=False, max_abs=1.2e-7)
        checks[7]["exact"] = False
        checks[7]["loss_differences"]["denoise"] = 0.004
        self.dump()
        self.assertNotEqual(self.verify(), before)
        self.assertEqual(self.verify(), digest(self.record))

    def test_unrelated_cursor_or_interval(self):
        self.build()
        for changes in (
            dict(cursor_pin="b" * 64),
            dict(start=0),
            dict(start=119),
            dict(start=True),
            dict(stop=8834.0),
            dict(stop=10882),
            dict(end=120),
            dict(end=121),
            dict(end=8835),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verify(**changes)
        for field, value in (("file", "other.pt"), ("step", 120.0), ("sha256", "x" * 64)):
            self.build()
            cursor = self.record["checkpoint"]
            cursor[field] = value
            self.dump()
            with self.assertRaises(ValueError):
                self.verify(cursor_pin=digest(cursor))

    def test_accounting_and_order(self):
        for start, end, key, value in (
            (8832, 8834, "discarded_positions", 2 * 524288),
            (8832, 8833, "discarded_positions", 524288),
            (8832, 8833, "credited_positions", 779264),
            (8833, 8834, "discarded_positions", 254976),
            (8833, 8834, "credited_positions", 509952),
            (120, 8834, "credited_positions", row(8834)["tokens"] - row(120)["tokens"]),
            (120, 8834, "world", 8.0),
            (120, 8834, "bucket_cap_mb", 32),
            (120, 8834, "extra", None),
        ):
            self.build(start, 8834, end)
            self.record[key] = value
            self.dump()
            with self.subTest(start=start, end=end, key=key), self.assertRaises(ValueError):
                self.verify()
        for start in (120, 8833):
            self.build(start)
            self.record["updates"].pop()
            self.dump()
            with self.assertRaises(ValueError):
                self.verify()
        self.build()
        self.record["updates"].reverse()
        self.dump()
        with self.assertRaises(ValueError):
            self.verify()

    def test_invalid_rank_diagnostics(self):
        for bad in (
            dict(values=True),
            dict(values=11522),
            dict(max_abs=-1),
            dict(max_abs=float("inf")),
            dict(max_abs=2**128, exact=False),
            dict(exact=False),
            dict(exact=1),
            dict(loss_differences={}),
            dict(unknown=1),
            dict(max_abs=1e-8),
            dict(max_abs=True, exact=False),
        ):
            self.build()
            self.record["updates"][-1]["checks"][-1].update(bad)
            self.dump()
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.verify()
        for field, value in (
            ("denoise", 0.008),
            ("router", 1e-9),
            ("state_loss", float("nan")),
            ("grad", -1),
            ("objective", False),
            ("answers", 1.0),
        ):
            self.build()
            entry = self.record["updates"][1]["checks"][6]
            entry["loss_differences"][field] = value
            entry["exact"] = False
            self.dump()
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify()
        self.build()
        self.record["updates"][0]["checks"].pop()
        self.dump()
        with self.assertRaises(ValueError):
            self.verify()

    def test_invalid_log_geometry_and_files(self):
        for key, value in (
            ("tokens", 0),
            ("step", 121),
            ("stage", True),
            ("batch", 16),
            ("grad", float("inf")),
            ("width", 15936),
        ):
            self.build()
            self.rows[-1][key] = value
            self.write_log()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
        self.build()
        self.rows.pop()
        self.write_log()
        with self.assertRaises(ValueError):
            self.verify()
        self.build()
        self.path.write_text('{"world":8,' + self.path.read_text()[1:])
        with self.assertRaises(ValueError):
            self.verify()
        for key in ("log", "path"):
            self.build()
            path = getattr(self, key)
            backup = path.with_suffix(".old")
            path.rename(backup)
            path.symlink_to(backup)
            with self.assertRaises(ValueError):
                self.verify()
            path.unlink()
            backup.rename(path)
