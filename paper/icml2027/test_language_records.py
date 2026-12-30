import unittest

import language_records as lr


class Language(unittest.TestCase):
    def test_render(self):
        self.assertIn("tab:ordinary-share", lr.verify())
        data = lr.read()
        short, long = lr.sample(data)
        self.assertGreater(short[-1], short[2])
        self.assertEqual(long[-1], long[2])
        single, three = lr.bound(data)
        self.assertTrue(0.001 < single < three)

    def test_scope(self):
        data = lr.read()
        data[lr.TEXT]["family"] = "generation"
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_status(self):
        data = lr.read()
        data[lr.SIGNATURE]["results"]["coverage"]["4096"]["lookup"]["accepted"] = 2
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_limit(self):
        data = lr.read()
        data[lr.RISK]["results"]["lookup"]["individual"]["event_rate_upper"] = 0.02
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_denominator(self):
        data = lr.read()
        data[lr.TEXT]["results"]["4096"]["tokens"] = 512
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_upper(self):
        data = lr.read()
        doc = data[lr.SIGNATURE]["results"]["effects"]["lookup"]["lengths"]["4096"]
        doc["effects"]["full_nll"]["overall"]["upper"]["mean"] += 0.1
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_inactive(self):
        data = lr.read()
        data[lr.TEXT]["results"]["16384"]["inactive"]["cells"]["lexical_neural"][
            "estimate"
        ] += 0.001
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_abstention(self):
        data = lr.read()
        row = data[lr.SIGNATURE]["results"]["effects"]["lookup"]["lengths"]["4096"]
        row["miss_penalty"] = 4 * lr.math.log(2) / 65536
        with self.assertRaises(ValueError):
            lr.output(data)

    def test_risk_family(self):
        data = lr.read()
        data[lr.RISK]["results"]["lookup"]["simultaneous"]["rules"] = 1
        with self.assertRaises(ValueError):
            lr.output(data)
