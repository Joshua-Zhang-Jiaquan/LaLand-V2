"""Synthetic mutations of public source aggregates and exact contrast checks."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import distant_records as paper
from verify import inventory


class DistantRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = paper.load()

    def test_render_and_inventory(self):
        text = paper.render(self.data)
        self.assertEqual(inventory(text), (1, 12))
        self.assertIn("266,240 positions", text)
        self.assertIn("262,145 to 265,984 tokens before the first target", text)
        self.assertIn(r"F2 early & A & 3.53033 & 3.52782 & 3.53017 & \(-2.510\) & \(-0.166\)", text)
        self.assertIn(r"F2 & A & 3.53915 & 3.53661 & 3.53733 & \(-2.533\) & \(-1.813\)", text)
        self.assertIn(r" & B & 4.32517 & 4.32407 & 4.32593 & \(-1.097\) & \(+0.761\)", text)
        self.assertIn(r"Copy off & A & 3.65954 & 3.65853 & 3.65960 & \(-1.004\) & \(+0.061\)", text)
        self.assertIn(r"\(-0.133\) on A and", text)
        self.assertIn(r"\(+1.602\) on B", text)
        with patch.object(paper, "TEX") as tex:
            tex.read_text.return_value = text
            paper.verify()
            tex.read_text.return_value = text.replace("266,240", "262,144")
            with self.assertRaises(ValueError):
                paper.verify()

    def test_pins(self):
        with patch.object(paper, "DESIGN", "0" * 64), self.assertRaises(ValueError):
            paper.load()
        for pins in (paper.SOURCES, paper.BOUNDARIES):
            self.assertEqual(len(pins), 4)
            for k in pins.copy():
                with self.subTest(k=k), patch.dict(pins, {k: "0" * 64}):
                    with self.assertRaises(ValueError):
                        paper.load()
        changed = deepcopy(self.data)
        changed[paper.STUDY[paper.EARLY]]["eligibility"][0]["receipt"] = "a" * 64
        with self.assertRaises(ValueError):
            paper.render(changed)

    def test_geometry_and_eligibility(self):
        geometry = paper.geometry(self.data[paper.ROSTER], self.data[paper.AUDIT])
        self.assertEqual(geometry, (266240, 3840, 262145, 265984))
        self.assertEqual(geometry[3] - geometry[2] + 1, geometry[1])
        for file, path, value in (
            (paper.ROSTER, ("windows", "offsets", 2), 4),
            (paper.ROSTER, ("condition_failures", "earlier_overlap"), True),
            (paper.ROSTER, ("cross_domain",), 1),
            (paper.AUDIT, ("split",), "development"),
            (paper.AUDIT, ("min_distance",), 262144),
            (paper.AUDIT, ("target_count",), 256),
        ):
            with self.subTest(path=path):
                data = deepcopy(self.data)
                self.change(data[file], path, value)
                with self.assertRaises(ValueError):
                    paper.geometry(data[paper.ROSTER], data[paper.AUDIT])
        primary = paper.STUDY[paper.PRIMARY]
        for file, path, value in (
            (primary, ("primary",), False),
            (primary, ("observations", "eligible_for_selection"), True),
            (primary, ("observations", "targets_per_parent"), 2048),
            (primary, ("eligibility", 1, "checkpoint"), "a" * 64),
            (primary, ("eligibility", 0, "work", "decodes"), 78),
            ("boundary_snapshot/evidence/F2-11650.json", ("reported_gate",), False),
        ):
            with self.subTest(path=path):
                data = deepcopy(self.data)
                self.change(data[file], path, value)
                with self.assertRaises(ValueError):
                    paper.evidence(data, paper.PRIMARY, *geometry[:3])

    @staticmethod
    def change(data, path, value):
        for key in path[:-1]:
            data = data[key]
        data[path[-1]] = value

    def test_signed_interactions(self):
        primary = self.data[paper.STUDY[paper.PRIMARY]]["observations"]
        rows, flags = paper.rebuild(primary)
        self.assertFalse(flags["on"]["F2"]["both_on_each"])
        self.assertFalse(flags["off"]["F2"]["both_on_each"])
        self.assertEqual(flags["on"]["F2_vs_first"]["both_positive"], {"A": False, "B": True})
        self.assertTrue(flags["off"]["F2_vs_first"]["both_on_each"])
        # An equal-weight average can pass despite one negative source contrast.
        q = rows["on"]["F2_vs_first"]
        self.assertGreater(min(q[k]["mean"] for k in paper.EFFECTS), 0)
        self.assertFalse(flags["on"]["F2_vs_first"]["both_on_each"])
        self.assertAlmostEqual(q["full"]["mean"], 0.000705169888, places=12)
        self.assertAlmostEqual(q["exchange"]["mean"], 0.000734969623, places=12)
        # A zero contrast is a tie, so it fails the strict decision.
        tied = deepcopy(rows["off"]["F2_vs_first"])
        tied["exchange"]["B"] = 0.0
        self.assertFalse(paper.signs(tied, True)["both_on_each"])

    def test_rebuild_rejects_inconsistent_public_components(self):
        obs = self.data[paper.STUDY[paper.PRIMARY]]["observations"]
        for path, value in (
            (("scores", "on", "F2", "length", "A"), 0.002533),
            (("scores", "on", "F1", "full", "A"), float("nan")),
            (("scores", "on", "F2_first", "short", "B"), True),
            (("scores", "off", "F2", "exchanged", "mean"), 0.0),
            (("scores", "off", "F2_vs_first", "exchange", "B"), -0.001337),
            (("scores", "on", "F2_vs_F1", "full", "B"), 0.0),
            (("signs", "on", "F2", "both_on_each"), True),
            (("signs", "on", "F2", "exchange", "B"), True),
            (("signs", "off", "F2_vs_first", "both_on_each"), False),
        ):
            with self.subTest(path=path):
                data = deepcopy(obs)
                self.change(data, path, value)
                with self.assertRaises(ValueError):
                    paper.rebuild(data)


if __name__ == "__main__":
    unittest.main()
