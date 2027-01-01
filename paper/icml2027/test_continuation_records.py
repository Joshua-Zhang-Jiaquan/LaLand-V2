"""Public archive checks and independent mutations of the aggregate components."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import continuation_records as c
from verify import inventory


class Continuation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.load()

    def test_pins_and_render(self):
        self.assertEqual(len(c.SOURCES), 4)
        for key in c.SOURCES.copy():
            with patch.dict(c.SOURCES, {key: "0" * 64}), self.assertRaises(ValueError):
                c.load()
        data = deepcopy(self.data)
        data[c.SHORT]["code"] = "1" * 64
        with self.assertRaises(ValueError):
            c.render(data)
        body = c.render()
        self.assertEqual(inventory(body), (1, 10))
        self.assertEqual(body.count(r"\label{tab:continuation}"), 1)
        for phrase in (
            r"Full / 262K native & \(+0.17353\) & \([0.0846,\!0.2624]\) & 20",
            r"Full / local & \(+0.01396\) & \([-0.0749,\!0.1029]\) & 3",
            r"Track / scalar & \(+0.00011\) & \([-0.0290,\!0.0292]\)",
            r"Project / line & \(-0.00003\)", r"\(-0.01022\)",
            "0.02569", "0.13387", "0.00844", "35 of 40", "it on 11", "count to 0",
        ):
            self.assertIn(phrase, body)
        with patch.object(c, "TEX") as tex:
            tex.read_text.return_value = body
            c.verify()
            tex.read_text.return_value = body.replace("0.00844", "0.00843")
            with self.assertRaises(ValueError):
                c.verify()

    def test_cross_policy_identities(self):
        short, carry, floor, projection = c.review(self.data)
        gain = short["contrasts"]["local"]["mean"]
        keyed = carry["contrasts"]
        self.assertAlmostEqual(keyed["near"]["mean"] - keyed["full"]["mean"], gain)
        self.assertAlmostEqual(
            gain + floor["contrasts"]["full"]["mean"], floor["contrasts"]["buffer"]["mean"]
        )
        self.assertAlmostEqual(
            projection["contrasts"]["buffer"]["mean"] - projection["contrasts"]["proposal"]["mean"],
            floor["contrasts"]["buffer"]["mean"],
        )
        for section, family in ((floor, c.MIX), (projection, c.PROJECTION)):
            self.assertTrue(all(
                ("band95" in effect or "band" in effect) == (key in family)
                for key, effect in section["contrasts"].items()
            ))
        self.assertEqual(short["contrasts"]["local"]["negative"], 17)
        self.assertEqual(keyed["scalar"]["tied"], 6)
        self.assertGreater(keyed["full"]["ci95"][0], 0)
        self.assertLess(keyed["full"]["band95"][0], 0)
        self.assertLess(projection["contrasts"]["buffer"]["without_largest"], 0)

    def reject(self, *changes):
        # Test the arithmetic independently of authentication of the original files.
        for path, replacement in changes:
            with self.subTest(path=path):
                data = deepcopy(self.data)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    c.review(data)

    def test_parent_chain_and_control_labels(self):
        local = (c.SHORT, "results", "outcomes", "all", "contrasts", "local")
        other = self.data[c.SHORT]["results"]["outcomes"]["all"]["contrasts"]["distance"]
        self.reject(
            ((c.COPY, "parent"), c.SOURCES[c.FLOOR]),
            ((c.PROJECT, "ordered"), "f" * 64),
            ((c.FLOOR, "step"), 11394),
            ((c.SHORT, "select"), True),
            ((c.SHORT, "results", "bootstrap", "groups"), ["chinese", "english"]),
            (local, other),
            ((*local, "positive"), True),
            ((*local, "median"), 0.001),
            ((*local, "without_largest"), 0.001),
            ((*local, "ci95", 0), 1.0),
            ((*local, "band95", 0), -0.01),
            ((c.SHORT, "results", "criteria", "all_five"), True),
            ((c.COPY, "results", "first", "levels", "near", "ci95", 1), 6.0),
            ((c.COPY, "results", "later", "contrasts", "scalar", "excluded"), 1),
            ((c.COPY, "criteria", "position"), True),
            ((c.COPY, "max_prefix", "keyed"), 1.0),
        )

    def test_contiguous_bound_and_joint_families(self):
        m = (c.FLOOR, "results", "short")
        p = (c.PROJECT, "results")
        self.reject(
            ((*m, "risk", "uncapped", "intact", "intervals_above_cap"), 0),
            ((*m, "risk", "full", "intact", "intervals_above_cap"), 1),
            ((*m, "risk", "proposal", "intact", "max_interval"), 0.18),
            ((*m, "levels", "buffer", "exchanged", "ci95", 0), 4.13),
            ((*m, "observed", "takes_full"), 10240),
            ((*m, "criteria", "useful_beyond_131k"), True),
            ((*m, "contrasts", "uncapped", "band95"), [-1.0, 1.0]),
            ((*p, "simultaneous_radius"), 0.0),
            ((*p, "levels", "projected", "intact", "above"), 1),
            ((*p, "levels", "projected", "intact", "constraints"), 0),
            ((*p, "levels", "line", "intact", "constraints"), 395),
            ((*p, "levels", "uncapped", "intact", "above"), 10),
            ((*p, "contrasts", "buffer", "removed"), 2),
            ((*p, "criteria", "joint"), True),
        )


if __name__ == "__main__":
    unittest.main()
