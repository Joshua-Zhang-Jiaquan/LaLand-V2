from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from stable_device import checks, project
from stable_device.entry import canonical
from stable_device.tests.test_evidence import example


class Aggregate(TestCase):
    @classmethod
    def setUpClass(cls):
        _, source = example()
        cls.s = checks.validate(source)
        cls.data = project.project(source, sha256(canonical(source) + b"\n").hexdigest())

    def test_complete(self):
        text = project.table(self.data, self.s)
        self.assertEqual(text.count("8/8"), 5)
        self.assertEqual(text.count("1/1"), 20)
        self.assertEqual(len(self.data["operators"]), 16)
        self.assertEqual(sum(len(x) for x in self.data["comparisons"].values()), 25)
        self.assertNotIn("tensor_id", str(self.data))
        with self.assertRaises(ValueError):
            project.project({}, "1" * 64)

    def test_missing_or_different(self):
        d = deepcopy(self.data)
        d["operators"]["pages_unique deterministic"]["repeated"]["backward"]["exact"] = 0
        with self.assertRaises(ValueError):
            project.verify(d, self.s)
        for key, val in (("max_fraction", 1.5), ("error_l2", -1), ("exact", False),
                         ("different", 4), ("inventories", 7), ("elements", 0)):
            item = deepcopy(self.data)
            item["comparisons"]["c1_vs_n1"]["local"][key] = val
            with self.assertRaises(ValueError):
                project.verify(item, self.s)
        with self.assertRaises(ValueError):
            project.verify(self.data, dict(self.s, max_worker_seconds=77.0))
