"""Generated receipt mutations. This file uses only the standard library."""

import json
from unittest import TestCase

from vocab_unit.validate import PAIRS, WARMUP, combine, protocol, verify


def sample(cpu=True):
    first = dict(forward_ns=11000, backward_ns=26000, wall_ns=37000)
    second = dict(forward_ns=12000, backward_ns=23000, wall_ns=35000)
    rows = dict(native=first, scratch=second, faster=1, tied=0, slower=0)
    reverse = dict(native=second, scratch=first, faster=0, tied=0, slower=1)
    groups = dict(native=combine([rows] * 8), scratch=combine([reverse] * 8))
    memory = None
    if not cpu:
        gb = 1 << 30
        memory = dict(
            allocated=8 * gb, active=9 * gb, reserved=10 * gb, current=7 * gb,
            used=8 * gb, capacity=80 * gb, board=11 * gb,
        )
    return dict(
        protocol=protocol("cpu" if cpu else "h100"),
        checks=dict(
            signed_targets=[0, 64, 256], checkpoint_targets=[0, 64, 256], adam_steps=2,
            restored_after=1, repeated_segment=True, exact_pairs=PAIRS + WARMUP,
            finite=True, owned=True, unchanged=True, scratch_clear=True,
        ),
        orders=groups,
        all=combine(list(groups.values())),
        memory=memory,
    )


class Summary(TestCase):
    def test_json_and_dimensions(self):
        for cpu in (True, False):
            value = json.loads(json.dumps(sample(cpu)))
            self.assertIs(verify(value), value)
        self.assertEqual(sample(False)["protocol"]["segment"]["scratch_bytes"], 508047360)

    def test_fail_closed(self):
        for field, value in (
            ("protocol.approved", True),
            ("protocol.design", "x"),
            ("protocol.segment.tile", 512),
            ("protocol.segment.derivatives", 15),
            ("protocol.dimensions.vocab", 248320),
            ("checks.signed_targets", [0, 256]),
            ("checks.restored_after", True),
            ("checks.exact_pairs", 16),
            ("checks.scratch_clear", False),
            ("orders.native.scratch.wall_ns", float("nan")),
            ("orders.native.faster", 9),
            ("orders.scratch.native_over_scratch", 1.0),
            ("all.native.forward_ns", 1),
            ("memory.board", 0),
            ("memory.current", 11 << 30),
            ("memory.used", 7 << 30),
            ("memory.capacity", 11 << 30),
            ("memory.allocated", 10 << 30),
            ("extra", "case-level"),
        ):
            row = sample(False)
            *path, key = field.split(".")
            obj = row
            for k in path:
                obj = obj[k]
            obj[key] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(row)

    def test_order_and_wall_checks(self):
        x = sample()
        x["orders"]["native"]["scratch"]["forward_ns"] += 1
        x["all"]["scratch"]["forward_ns"] += 1
        with self.assertRaises(ValueError):
            verify(x)
        x = sample(False)
        x["orders"]["native"].update(faster=0, slower=8)
        x["all"].update(faster=0, slower=16)
        with self.assertRaises(ValueError):
            verify(x)
