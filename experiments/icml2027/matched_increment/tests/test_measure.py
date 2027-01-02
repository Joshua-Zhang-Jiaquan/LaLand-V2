import hashlib
import unittest
from unittest.mock import patch

from matched_increment.measure import measure


def witness(k, output):
    return hashlib.sha256(f"{k},{output}".encode()).hexdigest()


class Clock(unittest.TestCase):
    def test_order_warmup_and_clock(self):
        for index, order in ((0, "CX"), (1, "XC"), (4, "XC"), (5, "CX"), (63, "CX")):
            seen = []
            funcs = {k: lambda key=k: seen.append(key) for k in "CX"}
            ticks = [1000, 2000, 4000, 7000]
            with (patch("matched_increment.measure.monotonic_ns", side_effect=ticks),
                  patch("matched_increment.measure.process_time_ns", side_effect=ticks),
                  patch("matched_increment.measure.thread_time_ns", side_effect=ticks)):
                row, pins = measure(index, funcs, witness)
            self.assertEqual(seen, list(2 * order))
            self.assertEqual(row["order"], list(order))
            self.assertEqual(pins, {k: witness(k, None) for k in order})
            for key in ("process", "thread", "wall"):
                self.assertAlmostEqual(row[order[0]][key], 1.e-6)
                self.assertAlmostEqual(row[order[1]][key], 3.e-6)

    def test_changed_forecast(self):
        x = iter((3, 4))
        with self.assertRaisesRegex(ValueError, "forecast changed"):
            measure(2, {"C": lambda: 2, "X": lambda: next(x)}, witness)

    def test_zero_clock(self):
        with patch("matched_increment.measure.thread_time_ns", return_value=1):
            with self.assertRaisesRegex(ValueError, "clock failed"):
                measure(0, {"C": int, "X": str}, witness)

    def test_no_witness(self):
        for value in ("", "z" * 64, True):
            with self.assertRaisesRegex(ValueError, "missing"):
                measure(42, {"C": int, "X": str}, lambda *_: value)
