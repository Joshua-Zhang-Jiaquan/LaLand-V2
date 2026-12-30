from copy import deepcopy
import unittest
from wide_scan import checks as c


def fixture():
    rows = []
    for pages, cut, gated, route in c.cohort():
        arms = {}
        for j, m in enumerate(c.ARMS):
            arms[m] = dict(
                state_l2=0.0,
                gradient_l2=[0.0] * (4 if gated else 2),
                retained_bytes=32,
                live_views=2,
                nonpositive_when_present=0,
                nonzero_when_empty=0,
                pairs_ns=[[1 + j, 100 - i] for i in range(8)],
                median_ns=97.5 + j,
            )
        rows.append(dict(pages=pages, cut=cut, gated=gated, route=route, dim=64, arms=arms))
    return dict(
        clock="process_time_ns",
        device="cpu",
        torch="fixture",
        threads=1,
        chunk=16,
        tile=32,
        synthetic=True,
        hardware_qualified=False,
        order=[list(c.rotation(i)) for i in range(8)],
        cases=rows,
    )


class Checks(unittest.TestCase):
    def test_rotation_and_ratios(self):
        report = fixture()
        for row in zip(*report["order"], strict=True):
            for arm in c.ARMS:
                self.assertEqual(row.count(arm), 2)
        s = c.inspect(report)
        self.assertEqual(s["native"]["median_ns_over_batch"]["lower"], 24)
        self.assertEqual(s["state"]["median_ns_over_batch"]["median"], 99.5 / 98.5)
        self.assertEqual(s["pages"]["retained_bytes_over_native"]["median"], 1)

    def test_invalid_inventory(self):
        for key, value in (
            ("order", []),
            ("threads", 2),
            ("cases", []),
            ("hardware_qualified", True),
        ):
            with self.assertRaises(ValueError):
                c.inspect({**fixture(), key: value})
        data = fixture()
        data["cases"][0]["route"] = "recent"
        with self.assertRaises(ValueError):
            c.inspect(data)
        data = fixture()
        del data["cases"][1]["arms"]["native"]
        with self.assertRaises(ValueError):
            c.inspect(data)

    def test_invalid_arm(self):
        for key, value in (
            ("state_l2", float("nan")),
            ("gradient_l2", [-1.0, 0.0]),
            ("gradient_l2", [0.0]),
            ("live_views", False),
            ("retained_bytes", -1),
            ("pairs_ns", [[12, 10]] * 8),
            ("median_ns", 3),
            ("nonzero_when_empty", -1),
        ):
            record = fixture()
            record["cases"][0]["arms"]["state"][key] = value
            with self.assertRaises(ValueError):
                c.inspect(record)

    def test_retain_failed_observations(self):
        a = fixture()
        b = deepcopy(a)
        b["cases"][0]["arms"]["pages"]["state_l2"] = 4e-5
        b["cases"][1]["arms"]["pages"]["nonpositive_when_present"] = 2
        self.assertEqual(c.inspect(b)["pages"]["parity_failures"], 2)
        with self.assertRaises(ValueError):
            c.compare_pair(a, b)
        c.compare_pair(b, b)

    def test_detect_storage_change_allow_time_variation(self):
        a = fixture()
        b = deepcopy(a)
        item = b["cases"][0]["arms"]["state"]
        item["pairs_ns"][0][0] += 1
        c.compare_pair(a, b)
        item["retained_bytes"] += 1
        with self.assertRaises(ValueError):
            c.compare_pair(a, b)
