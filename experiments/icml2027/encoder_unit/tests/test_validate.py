"""Generated schema tests. No runtime import or hardware access."""

from copy import deepcopy
import itertools
import json
import unittest

from encoder_unit.validate import (
    CPU, DATA, FLAGS, GPU, PATHS, RANKS, SETUP, TEACHER, VERSION, counters, orders,
    policy, shape, summary, validate, validate_group,
)


def sample(rank, mode=GPU):
    gpu = mode == GPU
    teacher, a, b, x, y = [f"{i:064x}" for i in range(1, 6)]
    teacher = TEACHER if gpu else teacher
    identity = dict(source=DATA if gpu else "tiny-42", teacher=teacher, rows=[a, b], targets=[x, y])
    paths = PATHS if gpu else PATHS[:3]
    initial = {k: [x, y, x] for k in paths}
    checks = dict.fromkeys(FLAGS, True) | dict(initial=initial, final=deepcopy(initial))
    mem = dict(peak_allocated_bytes=3 << 30, peak_reserved_bytes=5 << 30,
               live_allocated_bytes=2 << 30, live_reserved_bytes=4 << 30)
    setup = {k: dict(mem, wall_ms=4.0) for k in SETUP} if gpu else None
    windows = []
    if gpu:
        for i, order in enumerate(orders(rank)):
            values = {
                k: dict(mem, calls=2, exact=2, wall_ms=20.0 + 2 * i + j, event_ms=19.0 + 2 * i + j)
                for j, k in enumerate(order)
            }
            windows.append(dict(order=order, rows=[i % 2, 1 - i % 2], paths=values))
    return dict(
        version=VERSION, rank=rank, mode=mode, seed=42, precision="frozen_fp32_uncached_bf16",
        policy=dict(cuda=policy(), bf16_reduction=True) if gpu else None,
        capacity=(80 << 30) if gpu else None,
        shape=shape(mode), identity=identity, checks=checks, setup=setup,
        windows=windows, counts=counters(mode), summary=summary(windows) if gpu else None,
    )


class TestValidate(unittest.TestCase):
    def test_williams(self):
        for rank in RANKS:
            square = orders(rank)
            self.assertEqual({(a, b) for seq in square for a, b in zip(seq, seq[1:])},
                             set(itertools.permutations(PATHS, 2)))
            self.assertTrue(all(set(col) == set(PATHS) for col in zip(*square)))
        for r in range(4):
            self.assertEqual({orders(rank)[r][0] for rank in RANKS}, set(PATHS))

    def test_recompute_times_counts_and_json(self):
        batch = json.loads(json.dumps([sample(r) for r in RANKS], allow_nan=False))
        self.assertIs(validate_group(batch), batch)
        r = batch[0]
        self.assertEqual(r["counts"]["captured"], dict(
            rows=14, first=14, continuations=434, replays=434,
        ))
        self.assertEqual(r["counts"]["staged"]["replays"], 0)
        # Native is in positions 0, 2, 3, 1 and sees four two-row totals.
        observed = r["summary"]["native"]["wall_ms_per_row"]
        self.assertEqual(observed["mean"], (20 + 24 + 27 + 27) / 8)
        self.assertEqual(observed["median"], (24 + 27) / 4)
        self.assertEqual(observed["native_over_path"], 1.0)
        self.assertEqual(r["summary"]["staged"]["event_ms_per_row"]["native_over_path"], 1.0)

    def test_cpu_segregation(self):
        r = sample(0, CPU)
        self.assertIs(validate(r, 0), r)
        self.assertEqual(r["counts"], {"staged": dict(rows=6, first=6, continuations=12, replays=0)})
        with self.assertRaises(ValueError):
            validate_group([sample(k, CPU) for k in RANKS])
        r["setup"] = {}
        with self.assertRaises(ValueError):
            validate(r, 0)

    def test_rank_binding(self):
        for rank in (-2, 1, 8, False, 0.0, 2):
            with self.assertRaises(ValueError):
                validate(sample(0), rank)
        for ranks in ((0, 2), (2, 0, 4, 6), (0, 2, 4, 4)):
            with self.assertRaises(ValueError):
                validate_group([sample(rank) for rank in ranks])

    def test_cross_device_drift(self):
        for kind in ("ids", "target", "capacity", "precision"):
            batch = [sample(k) for k in RANKS]
            changed = batch[-1]
            alt = "a" * 64
            if kind == "ids":
                changed["identity"]["rows"][1] = alt
            elif kind == "capacity":
                changed["capacity"] -= 1024
            elif kind == "precision":
                changed["policy"]["bf16_reduction"] = False
            else:
                changed["identity"]["targets"][1] = alt
                for phase in ("initial", "final"):
                    for arm in PATHS:
                        changed["checks"][phase][arm][1] = alt
            validate(changed, 6)
            with self.assertRaises(ValueError):
                validate_group(batch)

    def test_malformed_receipts(self):
        def mutation(at, value):
            r = sample(4)
            obj = r
            for key in at[:-1]:
                obj = obj[key]
            obj[at[-1]] = value
            with self.subTest(path=at, value=value), self.assertRaises(ValueError):
                validate(r, 4)

        for path, value in (
            (("extra",), 1),
            (("seed",), 42.0),
            (("capacity",), 74 << 30),
            (("policy", "cuda", "tf32"), True),
            (("shape", "parameters"), 199635841),
            (("identity", "teacher"), "x" * 64),
            (("identity", "teacher"), "a" * 64),
            (("identity", "source"), "0" * 64),
            (("identity", "rows", 0), sample(0)["identity"]["rows"][1]),
            (("checks", "initial", "native", 0), "f" * 64),
            (("checks", "final", "staged", 2), "a" * 64),
            (("checks", "rng_unchanged"), 1),
            (("counts", "captured", "replays"), 0),
            (("counts", "staged", "continuations"), 435),
            (("setup", "close", "wall_ms"), 0.0),
            (("setup", "fixture", "live_reserved_bytes"), 1),
            (("setup", "captured", "peak_reserved_bytes"), 76 << 30),
            (("windows", 1, "order"), orders(0)[1]),
            (("windows", 0, "rows", 1), True),
            (("summary", "native", "wall_ms_per_row", "mean"), 12.5),
        ):
            mutation(path, value)
        for key, value in (
            ("peak_allocated_bytes", 100), ("live_allocated_bytes", 1 << 30),
            ("peak_reserved_bytes", 80 << 30), ("event_ms", float("nan")),
            ("wall_ms", float("inf")), ("wall_ms", -4.0), ("event_ms", 1),
            ("exact", 1), ("calls", 2.0),
        ):
            mutation(("windows", 2, "paths", "cast", key), value)
