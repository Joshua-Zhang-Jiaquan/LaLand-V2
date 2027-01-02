import json
from pathlib import Path
import unittest

from device_intervals.measure import devices, clocks
from device_intervals.table import render

ROOT = Path(__file__).resolve().parents[1]


def rows(start):
    return [dict(step=start+i, start=float(3*i), seconds=2.,
                 allocated_gib=69., reserved_gib=71.) for i in range(5)]


class TestWindows(unittest.TestCase):
    def test_strict_threshold(self):
        d = {i: [(x, 99., 93., 100.) for x in range(0, 300, 5)] for i in range(8)}
        d[6] = [(x, 80., 90., 100.) for x in range(0, 300, 5)]
        r = devices(d, 0, 300)
        self.assertTrue(r["complete"])
        self.assertEqual(r["failed_80"], [6])
        self.assertEqual(r["failed_90"], [6])
        d[6] = d[6][3:]
        self.assertFalse(devices(d, 0, 300)["complete"])
        del d[6]
        with self.assertRaises(ValueError):
            devices(d, 0, 300)

    def test_cadence_and_elapsed_rate(self):
        a = clocks(rows(255), 524288)
        self.assertEqual(a["intervals"]["decision"]["count"], 1)
        self.assertEqual(a["seconds_between"], 4.)
        self.assertAlmostEqual(a["elapsed_rate"], 5*524288/14)
        self.assertEqual(a["update_rate"], 524288/2)
        self.assertEqual(clocks(rows(47), 393216)["intervals"]["print"]["count"], 1)
        self.assertEqual(clocks(rows(47), 524288)["intervals"]["print"]["count"], 0)

    def test_missing_clock(self):
        x = rows(256)
        x.pop(2)
        with self.assertRaises(ValueError):
            clocks(x, 393216)
        x = rows(256)
        x[2]["seconds"] = 5.
        with self.assertRaises(ValueError):
            clocks(x, 393216)

    def test_public(self):
        w = json.loads((ROOT / "result.json").read_bytes())
        self.assertEqual(render(w), (ROOT / "TABLES.md").read_text())
        w[1]["jobs"]["qr7-h2"]["device"]["meets_80"] = True
        with self.assertRaises(ValueError):
            render(w)


if __name__ == "__main__":
    unittest.main()
