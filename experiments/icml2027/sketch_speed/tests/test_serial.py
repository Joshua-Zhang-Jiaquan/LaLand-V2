"""One generated mixed-range 16K request, in addition to the generated warm-up."""

import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import sketch_clock
from sketch_clock import rows
from sketch_clock.tests.generated import fixture
import sketch_projection
import sketch_speed as speed
from sketch_speed._proof import projection_check


class Generated(TestCase):
    def test_all_eight_cells(self):
        serial, forecast, propose = sketch_clock.measure, rows.forecast, rows._propose
        speed.warm()
        speed.warm()
        args = fixture()[:-1]
        words, states, trace, fitted, weights = args
        states[:8] = 0
        states[20:32, 0] = np.uint16(1)  # out-of-range exponents use original einsum
        expected = speed.identity(*args)
        doc = speed.measure(7, *args, expected=expected)
        self.assertEqual(speed.identity(*args), expected)
        self.assertEqual(doc["document"], 7)
        self.assertEqual(len(doc["series"]), 8)
        self.assertEqual(speed.order(7), [(r["arm"], r["mode"]) for r in doc["series"]])
        self.assertGreater(doc["projection"]["eligible_prompt_rows"], 0)
        self.assertLessEqual(doc["projection"]["eligible_prompt_rows"], 16128-20)
        self.assertEqual(len({r["first_pass"] for r in doc["series"]}), 1)
        for m in ("S", "R"):
            cells = [r for r in doc["series"] if r["mode"] == m]
            self.assertEqual(len({r["outcome"] for r in cells}), 1)
            self.assertTrue(all(r["audit"]["max_abs_nll"] <= 1.e-12 for r in cells))
            self.assertTrue(all(r["calls"]["commit"] == 256 for r in cells))
        self.assertIs(sketch_clock.measure, serial)
        self.assertIs(rows.forecast, forecast)
        self.assertIs(rows._propose, propose)
        self.assertNotIn("torch", sys.modules)

        with patch.object(speed, "_series", side_effect=AssertionError("unexpected timing")):
            for a in (states, trace["entropy"], trace["dictionary"], weights["S"]):
                x = a.flat[0]
                a.flat[0] = x+1
                with self.assertRaisesRegex(ValueError, "primary"):
                    speed.measure(7, *args, expected=expected)
                a.flat[0] = x
            trace["fingerprint"] = "0"*64
            with self.assertRaisesRegex(ValueError, "misaligned"):
                speed.identity(*args)

        class Changed:
            def apply(self, part, count):
                codes, real = fitted.apply(part, count)
                codes[0] ^= np.uint64(1)
                return codes, real

        with self.assertRaisesRegex(ValueError, "projection bytes"):
            projection_check(states, fitted, Changed(), sketch_projection)
